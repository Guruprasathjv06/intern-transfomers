"""Local CPU Hugging Face Transformers engine (Mode 2 & shared WordPiece tokenizer)."""

from __future__ import annotations

from collections import OrderedDict
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
import transformers.utils.import_utils as _tf_import_utils

# Guard against environments where the optional `kernels` extension is installed
# but blocked from loading (not required for CPU eager attention).
try:
    import kernels as _kernels_check  # noqa: F401
except Exception:  # noqa: BLE001
    _tf_import_utils.is_kernels_available = lambda *args, **kwargs: False

from explorer.config import CONFIG


class ModelLoadError(RuntimeError):
    """Raised when the local or Hugging Face model weights cannot be loaded."""


class ModelInputError(ValueError):
    """Raised when the user sentence is empty or invalid."""


class ModelLengthError(ModelInputError):
    """Raised when tokenized text exceeds the model limit and user hasn't chosen chunk/truncate."""

    def __init__(self, message: str, tokenization: dict[str, Any]) -> None:
        super().__init__(message)
        self.tokenization = tokenization


@dataclass
class CachedModelBundle:
    model_name: str
    tokenizer: Any
    model: Any
    device: str


_CACHE_LOCK = threading.Lock()
_TOKENIZER_CACHE: dict[str, Any] = {}
_MODEL_CACHE: dict[str, CachedModelBundle] = {}
_ANALYSIS_CACHE: OrderedDict[str, list[Any]] = OrderedDict()
_MAX_ANALYSIS_CACHE = 4


def _make_long_demo_paragraph() -> str:
    sentences = [
        "Transformers changed natural language processing by replacing sequential recurrence with parallel self-attention across every token in a sequence.",
        "Instead of passing a single hidden state forward one word at a time, each layer computes query, key, and value projections simultaneously for the entire context window.",
        "When a sentence mentions an ambiguous pronoun or a distant subject, specialized attention heads can connect related words directly regardless of how many tokens separate them.",
        "In DistilBERT, six stacked transformer layers each host twelve independent attention heads over seven hundred sixty-eight hidden dimensions.",
        "Lower layers often focus on local syntax, adjacent subword pieces, and punctuation cues, while upper layers integrate broader semantic context across clauses.",
        "Because positional embeddings are added at the input, the model knows word order even though self-attention itself is permutation-equivariant.",
        "However, standard self-attention compares every token with every other token, which means memory and compute grow quadratically with sequence length.",
        "That is why encoder models like DistilBERT enforce a strict maximum position limit of five hundred twelve tokens including special markers such as CLS and SEP.",
        "When an input document exceeds five hundred twelve tokens, truncating silently would drop important later context without alerting the reader.",
        "A safer educational strategy is to inspect the full token count first and optionally split long text into overlapping chunks with explicit boundaries.",
        "Overlapping tokens between consecutive chunks preserve local continuity near each boundary, although attention weights themselves never cross from one chunk into another.",
        "By inspecting both individual query rows and paginated attention windows, learners can examine long passages clearly while keeping CPU inference fast and completely local.",
    ]
    # Repeat cleanly so the built-in long example reliably exceeds 512 WordPiece tokens (~540-590 tokens).
    return " ".join(sentences * 2)


EXAMPLE_SENTENCES: list[dict[str, str]] = [
    {
        "id": "pronoun-cat",
        "label": "Pronoun Reference",
        "text": "The cat did not cross the street because it was too tired.",
        "note": "Explore how later layers connect 'it' back to 'cat'.",
    },
    {
        "id": "mask-capital",
        "label": "Masked Word ([MASK])",
        "text": "The capital of France is [MASK] and millions visit it each year.",
        "note": "Contains one [MASK] token so you can inspect top-5 predictions alongside attention.",
    },
    {
        "id": "mask-weather",
        "label": "Masked Context ([MASK])",
        "text": "She opened her umbrella because the [MASK] started falling heavily.",
        "note": "Notice how [MASK] attends to context clues like 'umbrella' and 'falling'.",
    },
    {
        "id": "subword-tokens",
        "label": "Subword Tokenization",
        "text": "Transformers unforgettably revolutionize natural language processing.",
        "note": "Long or rare words split into '##' WordPiece subword pieces.",
    },
    {
        "id": "long-chunks",
        "label": "Long Passage (>512 tokens)",
        "text": _make_long_demo_paragraph(),
        "note": "Demonstrates max-length warning and overlapping chunk processing (>512 tokens).",
    },
]


def get_model_status(model_name: str = CONFIG.default_model_name) -> dict[str, Any]:
    """Report whether the model/tokenizer are currently loaded in memory."""
    with _CACHE_LOCK:
        bundle = _MODEL_CACHE.get(model_name)
        tok = _TOKENIZER_CACHE.get(model_name)
    return {
        "model_name": model_name,
        "device": CONFIG.device,
        "loaded_in_memory": bundle is not None,
        "tokenizer_loaded": tok is not None or bundle is not None,
    }


def _load_tokenizer_only(model_name: str) -> Any:
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:  # noqa: BLE001
        return AutoTokenizer.from_pretrained(model_name, local_files_only=False)


def load_tokenizer(model_name: str = CONFIG.default_model_name) -> Any:
    """Load and cache just the local Hugging Face tokenizer."""
    with _CACHE_LOCK:
        cached_tok = _TOKENIZER_CACHE.get(model_name)
        if cached_tok is not None:
            return cached_tok
        cached_bundle = _MODEL_CACHE.get(model_name)
        if cached_bundle is not None:
            _TOKENIZER_CACHE[model_name] = cached_bundle.tokenizer
            return cached_bundle.tokenizer

        try:
            tok = _load_tokenizer_only(model_name)
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"Could not load tokenizer for '{model_name}'. "
                "Internet access is required on the first run to download the public tokenizer files "
                f"from Hugging Face. Details: {exc}"
            ) from exc

        _TOKENIZER_CACHE[model_name] = tok
        return tok


def _load_hf_components(model_name: str, local_only: bool) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
    try:
        model = AutoModelForMaskedLM.from_pretrained(
            model_name,
            local_files_only=local_only,
            attn_implementation="eager",
            use_kernels=False,
        )
    except TypeError:
        try:
            model = AutoModelForMaskedLM.from_pretrained(
                model_name,
                local_files_only=local_only,
                attn_implementation="eager",
            )
        except TypeError:
            model = AutoModelForMaskedLM.from_pretrained(
                model_name,
                local_files_only=local_only,
            )
    return tokenizer, model


def load_model_bundle(model_name: str = CONFIG.default_model_name) -> CachedModelBundle:
    """Load and cache the tokenizer + masked LM locally on CPU."""
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(model_name)
        if cached is not None:
            return cached

        try:
            try:
                tokenizer, model = _load_hf_components(model_name, local_only=True)
            except Exception:  # noqa: BLE001
                tokenizer, model = _load_hf_components(model_name, local_only=False)

            model.to(CONFIG.device)
            model.eval()
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"Could not load '{model_name}' locally on {CONFIG.device}. "
                "Internet access is required on the first run to download the public model weights "
                "from Hugging Face into your local cache (~260 MB). "
                f"Details: {exc}"
            ) from exc

        bundle = CachedModelBundle(
            model_name=model_name,
            tokenizer=tokenizer,
            model=model,
            device=CONFIG.device,
        )
        _TOKENIZER_CACHE[model_name] = tokenizer
        _MODEL_CACHE[model_name] = bundle
        return bundle


def _classify_token(token_str: str, special_tokens: set[str], mask_token: str | None) -> str:
    if mask_token and token_str == mask_token:
        return "mask"
    if token_str in special_tokens:
        return "special"
    if token_str.startswith("##"):
        return "subword"
    return "word"


def _resolve_model_max_length(tokenizer: Any) -> int:
    raw_max = int(getattr(tokenizer, "model_max_length", 512) or 512)
    if raw_max <= 0 or raw_max > 100_000:
        return 512
    return raw_max


def detect_sentence_spans(text: str) -> list[dict[str, Any]]:
    """Identify sentence boundaries in the original text for display readability only."""
    spans: list[dict[str, Any]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        end = match.start()
        segment = text[start:end].strip()
        if segment:
            # Trim leading/trailing whitespace within [start, end]
            lead = len(text[start:end]) - len(text[start:end].lstrip())
            trail = len(text[start:end]) - len(text[start:end].rstrip())
            spans.append(
                {
                    "sentence_index": len(spans) + 1,
                    "char_start": start + lead,
                    "char_end": end - trail,
                    "text": segment,
                }
            )
        start = match.end()

    tail = text[start:].strip()
    if tail:
        lead = len(text[start:]) - len(text[start:].lstrip())
        trail = len(text[start:]) - len(text[start:].rstrip())
        spans.append(
            {
                "sentence_index": len(spans) + 1,
                "char_start": start + lead,
                "char_end": len(text) - trail,
                "text": tail,
            }
        )
    if not spans and text.strip():
        spans.append({"sentence_index": 1, "char_start": 0, "char_end": len(text), "text": text})
    return spans


def _assign_sentence_index(char_start: int, char_end: int, sentences: list[dict[str, Any]]) -> int | None:
    if char_end <= char_start:
        return None
    midpoint = (char_start + char_end) // 2
    for sent in sentences:
        if sent["char_start"] <= midpoint <= sent["char_end"]:
            return int(sent["sentence_index"])
    for sent in sentences:
        if char_start <= sent["char_end"] and char_end >= sent["char_start"]:
            return int(sent["sentence_index"])
    return None


def _encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        encoded = tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=False,
        )
        input_ids = [int(x) for x in encoded["input_ids"]]
        offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
        return input_ids, offsets
    except TypeError:
        encoded = tokenizer(text, return_tensors="pt", truncation=False)
        raw_ids = encoded["input_ids"]
        input_ids = [int(x) for x in raw_ids[0].tolist()]
        offsets = [(0, 0) for _ in input_ids]
        return input_ids, offsets


def _build_chunk_plans(
    tokens: list[dict[str, Any]],
    model_max_length: int,
    overlap: int,
) -> list[dict[str, Any]]:
    """Plan overlapping chunks over content tokens (reserving 2 slots for [CLS] and [SEP])."""
    content = tokens[1:-1] if len(tokens) >= 2 else list(tokens)
    max_content = max(4, model_max_length - 2)
    safe_overlap = max(0, min(overlap, max_content // 2))
    stride = max(1, max_content - safe_overlap)

    plans: list[dict[str, Any]] = []
    start = 0
    while start < len(content):
        end = min(len(content), start + max_content)
        slice_toks = content[start:end]
        non_empty_starts = [t["char_start"] for t in slice_toks if t["char_end"] > t["char_start"]]
        non_empty_ends = [t["char_end"] for t in slice_toks if t["char_end"] > t["char_start"]]
        char_start = min(non_empty_starts) if non_empty_starts else 0
        char_end = max(non_empty_ends) if non_empty_ends else 0
        overlap_prev = safe_overlap if start > 0 else 0
        plans.append(
            {
                "chunk_index": len(plans),
                "content_start": start,
                "content_end": end,
                "total_chunk_tokens": len(slice_toks) + 2,
                "overlap_tokens": overlap_prev,
                "char_start": char_start,
                "char_end": char_end,
                "preview": " ".join(t["token"] for t in slice_toks[:10]) + (" ..." if len(slice_toks) > 10 else ""),
            }
        )
        if end >= len(content):
            break
        start += stride
    return plans


def tokenize_text(
    text: str,
    model_name: str = CONFIG.default_model_name,
    chunk_overlap: int = CONFIG.default_chunk_overlap,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Tokenize full sentence or paragraph using the model's actual local WordPiece tokenizer."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ModelInputError("Please enter a sentence or paragraph to tokenize.")

    if len(cleaned) > CONFIG.max_input_chars:
        raise ModelInputError(
            f"Input is too long ({len(cleaned)} characters; max safety ceiling is {CONFIG.max_input_chars} characters)."
        )

    active_tok = tokenizer or load_tokenizer(model_name)
    model_max_length = _resolve_model_max_length(active_tok)
    input_ids, offsets = _encode_with_offsets(active_tok, cleaned)

    raw_tokens: list[str] = active_tok.convert_ids_to_tokens(input_ids)
    special_set = set(getattr(active_tok, "all_special_tokens", []) or [])
    mask_token = getattr(active_tok, "mask_token", "[MASK]")
    sentences = detect_sentence_spans(cleaned)

    token_items: list[dict[str, Any]] = []
    for idx, (tok, tok_id, (c_start, c_end)) in enumerate(zip(raw_tokens, input_ids, offsets)):
        kind = _classify_token(tok, special_set, mask_token)
        sent_idx = _assign_sentence_index(c_start, c_end, sentences) if c_end > c_start else None
        token_items.append(
            {
                "index": idx,
                "token": tok,
                "axis_label": f"{idx}: {tok}",
                "token_id": int(tok_id),
                "kind": kind,
                "char_start": int(c_start),
                "char_end": int(c_end),
                "sentence_index": sent_idx,
            }
        )

    total_tokens = len(token_items)
    exceeds_limit = total_tokens > model_max_length
    recommended_chunks = (
        _build_chunk_plans(token_items, model_max_length, chunk_overlap) if exceeds_limit else []
    )

    return {
        "model_name": model_name,
        "input_text": cleaned,
        "model_max_length": model_max_length,
        "total_tokens": total_tokens,
        "content_tokens": max(0, total_tokens - 2),
        "exceeds_limit": exceeds_limit,
        "sentences": sentences,
        "tokens": token_items,
        "recommended_chunks": recommended_chunks,
        "chunk_overlap": max(0, min(int(chunk_overlap), (model_max_length - 2) // 2)),
    }


def _store_analysis_tensors(chunk_tensors: list[Any]) -> str:
    analysis_id = uuid.uuid4().hex[:12]
    with _CACHE_LOCK:
        _ANALYSIS_CACHE[analysis_id] = chunk_tensors
        while len(_ANALYSIS_CACHE) > _MAX_ANALYSIS_CACHE:
            _ANALYSIS_CACHE.popitem(last=False)
    return analysis_id


def get_attention_slice(
    analysis_id: str,
    chunk_index: int,
    layer: int,
    head: int,
    query_index: int,
    row_start: int = 0,
    row_limit: int = 32,
    col_start: int = 0,
    col_limit: int = 32,
) -> dict[str, Any]:
    """Fetch a single query row and paginated heatmap window from in-memory tensors."""
    with _CACHE_LOCK:
        chunks = _ANALYSIS_CACHE.get(analysis_id)
    if chunks is None:
        raise ModelInputError("Session attention cache expired. Please click Analyze again.")
    if chunk_index < 0 or chunk_index >= len(chunks):
        raise ModelInputError(f"Chunk index {chunk_index} is out of range.")

    chunk_entry = chunks[chunk_index]
    attentions = chunk_entry["attentions"]  # tuple[layer] -> tensor (num_heads, seq_len, seq_len)
    tokens = chunk_entry["tokens"]
    num_layers = len(attentions)
    num_heads = int(attentions[0].shape[0])
    seq_len = int(attentions[0].shape[1])

    if layer < 0 or layer >= num_layers:
        raise ModelInputError(f"Layer index {layer} is out of range.")
    if head < 0 or head >= num_heads:
        raise ModelInputError(f"Head index {head} is out of range.")
    if query_index < 0 or query_index >= seq_len:
        raise ModelInputError(f"Query token index {query_index} is out of range.")

    mat = attentions[layer][head]  # (seq_len, seq_len)
    query_weights = [round(float(x), 6) for x in mat[query_index].tolist()]

    r_start = max(0, min(row_start, max(0, seq_len - 1)))
    r_end = min(seq_len, r_start + max(1, row_limit))
    c_start = max(0, min(col_start, max(0, seq_len - 1)))
    c_end = min(seq_len, c_start + max(1, col_limit))

    submatrix = [
        [round(float(val), 6) for val in row]
        for row in mat[r_start:r_end, c_start:c_end].tolist()
    ]
    return {
        "analysis_id": analysis_id,
        "chunk_index": chunk_index,
        "layer": layer,
        "head": head,
        "query_index": query_index,
        "seq_len": seq_len,
        "query_weights": query_weights,
        "row_start": r_start,
        "row_end": r_end,
        "col_start": c_start,
        "col_end": c_end,
        "row_labels": [t["axis_label"] for t in tokens[r_start:r_end]],
        "col_labels": [t["axis_label"] for t in tokens[c_start:c_end]],
        "matrix_window": submatrix,
    }


def _build_mask_prediction(
    logits_row: torch.Tensor,
    mask_positions: list[int],
    tokenizer: Any,
) -> dict[str, Any]:
    if len(mask_positions) == 1:
        probs = torch.softmax(logits_row, dim=-1)
        top_probs, top_ids = torch.topk(probs, k=CONFIG.top_k_mask_predictions)
        predictions = []
        for rank, (prob_t, id_t) in enumerate(zip(top_probs.tolist(), top_ids.tolist()), start=1):
            pred_token = tokenizer.convert_ids_to_tokens(int(id_t))
            decoded_word = tokenizer.decode([int(id_t)]).strip() or pred_token
            predictions.append(
                {
                    "rank": rank,
                    "token": pred_token,
                    "display_word": decoded_word,
                    "probability": round(float(prob_t), 6),
                    "percent": round(float(prob_t) * 100.0, 2),
                }
            )
        return {
            "status": "available",
            "mask_index": mask_positions[0],
            "predictions": predictions,
            "explanation": (
                "This is a masked-word prediction example: DistilBERT was trained to fill in "
                "missing [MASK] tokens using surrounding left and right context."
            ),
        }
    if len(mask_positions) > 1:
        return {
            "status": "multiple_masks",
            "mask_count": len(mask_positions),
            "predictions": [],
            "explanation": (
                f"Found {len(mask_positions)} [MASK] tokens in this view. Top-5 word prediction is shown only "
                "when the analyzed sequence/chunk contains exactly one [MASK] token."
            ),
        }
    return {
        "status": "no_mask",
        "mask_count": 0,
        "predictions": [],
        "explanation": (
            "Tip: Include a single [MASK] token (case-sensitive) anywhere in your text "
            "to see the model's top 5 predicted replacements."
        ),
    }


def _run_chunk_inference(
    model: Any,
    tokenizer: Any,
    device: str,
    chunk_ids: list[int],
    chunk_tokens: list[dict[str, Any]],
    chunk_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    input_tensor = torch.tensor([chunk_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_tensor, device=device)

    with torch.inference_mode():
        outputs = model(input_ids=input_tensor, attention_mask=attn_mask, output_attentions=True)

    attentions = getattr(outputs, "attentions", None)
    if not attentions:
        raise ModelLoadError("The model did not return attention weights. Ensure eager attention output is enabled.")

    # Store (num_heads, seq_len, seq_len) per layer on CPU RAM
    cpu_layers = tuple(layer_t[0].detach().cpu() for layer_t in attentions)
    seq_len = len(chunk_tokens)
    num_layers = len(cpu_layers)
    num_heads = int(cpu_layers[0].shape[0])

    mask_positions = [t["index"] for t in chunk_tokens if t["kind"] == "mask"]
    if len(mask_positions) == 1:
        mask_prediction = _build_mask_prediction(outputs.logits[0, mask_positions[0]], mask_positions, tokenizer)
    else:
        mask_prediction = _build_mask_prediction(outputs.logits[0, 0], mask_positions, tokenizer)

    attentions_inline = seq_len <= CONFIG.inline_matrix_token_limit
    inline_tensor: list[list[list[list[float]]]] | None = None
    if attentions_inline:
        inline_tensor = [
            [[[round(float(val), 6) for val in row] for row in head_mat] for head_mat in layer_t.tolist()]
            for layer_t in cpu_layers
        ]

    # Always include initial Layer 0 / Head 0 matrix (or 32x32 top-left window) for instant first paint
    win_size = min(seq_len, 32)
    initial_matrix_window = [
        [round(float(val), 6) for val in row]
        for row in cpu_layers[0][0][:win_size, :win_size].tolist()
    ]
    default_focus_idx = mask_positions[0] if mask_positions else min(1, seq_len - 1)
    initial_focus_weights = [round(float(x), 6) for x in cpu_layers[0][0][default_focus_idx].tolist()]

    chunk_payload = {
        **chunk_meta,
        "token_count": seq_len,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "tokens": chunk_tokens,
        "attentions_inline": attentions_inline,
        "attentions": inline_tensor,
        "initial_matrix_window": initial_matrix_window,
        "initial_focus_index": default_focus_idx,
        "initial_focus_weights": initial_focus_weights,
        "mask_prediction": mask_prediction,
    }
    cache_entry = {"attentions": cpu_layers, "tokens": chunk_tokens}
    return chunk_payload, cache_entry


def analyze_sentence(
    text: str,
    model_name: str = CONFIG.default_model_name,
    long_mode: str = "error",
    chunk_overlap: int = CONFIG.default_chunk_overlap,
    bundle: CachedModelBundle | None = None,
) -> dict[str, Any]:
    """Tokenize, respect model max length (or run overlapping chunks / explicit truncate), and extract attentions."""
    active_bundle = bundle or load_model_bundle(model_name)
    tokenizer = active_bundle.tokenizer
    model = active_bundle.model

    tok_info = tokenize_text(
        text,
        model_name=active_bundle.model_name,
        chunk_overlap=chunk_overlap,
        tokenizer=tokenizer,
    )
    all_tokens = tok_info["tokens"]
    model_max_length = tok_info["model_max_length"]
    exceeds_limit = tok_info["exceeds_limit"]

    if exceeds_limit and long_mode == "error":
        raise ModelLengthError(
            f"Your text tokenized to {tok_info['total_tokens']} tokens, which exceeds "
            f"{active_bundle.model_name}'s {model_max_length}-token limit. "
            "No tokens were dropped. Choose 'Process Overlapping Chunks' to analyze the full text "
            "in chunks, or explicitly choose 'Truncate to 512 Tokens'.",
            tokenization=tok_info,
        )

    cls_id = int(getattr(tokenizer, "cls_token_id", all_tokens[0]["token_id"]) or all_tokens[0]["token_id"])
    sep_id = int(getattr(tokenizer, "sep_token_id", all_tokens[-1]["token_id"]) or all_tokens[-1]["token_id"])
    cls_tok_str = str(getattr(tokenizer, "cls_token", "[CLS]") or "[CLS]")
    sep_tok_str = str(getattr(tokenizer, "sep_token", "[SEP]") or "[SEP]")

    chunk_payloads: list[dict[str, Any]] = []
    cache_entries: list[dict[str, Any]] = []
    truncation_warning: str | None = None
    chunk_note: str | None = None

    if not exceeds_limit:
        chunk_ids = [t["token_id"] for t in all_tokens]
        non_empty_starts = [t["char_start"] for t in all_tokens if t["char_end"] > t["char_start"]]
        non_empty_ends = [t["char_end"] for t in all_tokens if t["char_end"] > t["char_start"]]
        meta = {
            "chunk_index": 0,
            "content_start": 0,
            "content_end": tok_info["content_tokens"],
            "char_start": min(non_empty_starts) if non_empty_starts else 0,
            "char_end": max(non_empty_ends) if non_empty_ends else len(tok_info["input_text"]),
            "overlap_tokens": 0,
        }
        payload, cache_entry = _run_chunk_inference(
            model, tokenizer, active_bundle.device, chunk_ids, all_tokens, meta
        )
        chunk_payloads.append(payload)
        cache_entries.append(cache_entry)
    elif long_mode == "truncate":
        max_content = model_max_length - 2
        kept_content = all_tokens[1:-1][:max_content]
        dropped_count = tok_info["content_tokens"] - len(kept_content)
        truncated_tokens = [
            {**all_tokens[0], "index": 0, "axis_label": f"0: {cls_tok_str}"},
            *[
                {**t, "index": idx + 1, "axis_label": f"{idx + 1}: {t['token']}"}
                for idx, t in enumerate(kept_content)
            ],
            {**all_tokens[-1], "index": len(kept_content) + 1, "axis_label": f"{len(kept_content) + 1}: {sep_tok_str}"},
        ]
        chunk_ids = [t["token_id"] for t in truncated_tokens]
        non_empty_starts = [t["char_start"] for t in kept_content if t["char_end"] > t["char_start"]]
        non_empty_ends = [t["char_end"] for t in kept_content if t["char_end"] > t["char_start"]]
        meta = {
            "chunk_index": 0,
            "content_start": 0,
            "content_end": len(kept_content),
            "char_start": min(non_empty_starts) if non_empty_starts else 0,
            "char_end": max(non_empty_ends) if non_empty_ends else 0,
            "overlap_tokens": 0,
        }
        payload, cache_entry = _run_chunk_inference(
            model, tokenizer, active_bundle.device, chunk_ids, truncated_tokens, meta
        )
        chunk_payloads.append(payload)
        cache_entries.append(cache_entry)
        truncation_warning = (
            f"Explicit truncation enabled: kept the first {len(truncated_tokens)} tokens "
            f"(out of {tok_info['total_tokens']}) and omitted {dropped_count} trailing content tokens."
        )
    elif long_mode == "chunks":
        content_all = all_tokens[1:-1] if len(all_tokens) >= 2 else list(all_tokens)
        plans = tok_info["recommended_chunks"]
        for plan in plans:
            slice_content = content_all[plan["content_start"] : plan["content_end"]]
            chunk_tokens = [
                {
                    "index": 0,
                    "token": cls_tok_str,
                    "axis_label": f"0: {cls_tok_str}",
                    "token_id": cls_id,
                    "kind": "special",
                    "char_start": 0,
                    "char_end": 0,
                    "sentence_index": None,
                },
                *[
                    {
                        **t,
                        "global_index": t["index"],
                        "index": i + 1,
                        "axis_label": f"{i + 1}: {t['token']}",
                    }
                    for i, t in enumerate(slice_content)
                ],
                {
                    "index": len(slice_content) + 1,
                    "token": sep_tok_str,
                    "axis_label": f"{len(slice_content) + 1}: {sep_tok_str}",
                    "token_id": sep_id,
                    "kind": "special",
                    "char_start": 0,
                    "char_end": 0,
                    "sentence_index": None,
                },
            ]
            chunk_ids = [t["token_id"] for t in chunk_tokens]
            meta = {
                "chunk_index": plan["chunk_index"],
                "content_start": plan["content_start"],
                "content_end": plan["content_end"],
                "char_start": plan["char_start"],
                "char_end": plan["char_end"],
                "overlap_tokens": plan["overlap_tokens"],
            }
            payload, cache_entry = _run_chunk_inference(
                model, tokenizer, active_bundle.device, chunk_ids, chunk_tokens, meta
            )
            chunk_payloads.append(payload)
            cache_entries.append(cache_entry)

        chunk_note = (
            f"Processed {tok_info['total_tokens']} tokens as {len(chunk_payloads)} overlapping chunks "
            f"(overlap = {tok_info['chunk_overlap']} tokens). Attention is computed separately inside "
            "each chunk and does NOT cross chunk boundaries."
        )
    else:
        raise ModelInputError(f"Unsupported long_mode '{long_mode}'. Use 'error', 'chunks', or 'truncate'.")

    analysis_id = _store_analysis_tensors(cache_entries)
    first = chunk_payloads[0]
    hidden_size = int(getattr(model.config, "dim", getattr(model.config, "hidden_size", 768)))

    return {
        "analysis_id": analysis_id,
        "model_name": active_bundle.model_name,
        "device": active_bundle.device,
        "input_text": tok_info["input_text"],
        "model_max_length": model_max_length,
        "total_input_tokens": tok_info["total_tokens"],
        "exceeds_limit": exceeds_limit,
        "long_mode": long_mode,
        "truncation_warning": truncation_warning,
        "chunk_note": chunk_note,
        "sentences": tok_info["sentences"],
        "chunks": chunk_payloads,
        # Top-level convenience mirrors of chunk 0 for single-sequence consumers & tests
        "token_count": first["token_count"],
        "num_layers": first["num_layers"],
        "num_heads": first["num_heads"],
        "hidden_size": hidden_size,
        "tokens": first["tokens"],
        "attentions": first["attentions"],
        "mask_prediction": first["mask_prediction"],
        "caution_note": (
            "Attention maps display the model's attention weights across tokens and heads. "
            "They are helpful for inspecting token relationships, but they are NOT a complete "
            "explanation of why the model made a prediction."
        ),
    }

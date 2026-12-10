"""Tests for Inside the Transformer: An Interactive Attention Explorer."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient

from app import app
from explorer.config import CONFIG
from explorer.model_service import (
    CachedModelBundle,
    ModelInputError,
    ModelLengthError,
    analyze_sentence,
    detect_sentence_spans,
    get_attention_slice,
    tokenize_text,
)
from explorer.sandbox import SandboxValidationError, run_sandbox_attention


def test_sandbox_deterministic_and_row_sums() -> None:
    res1 = run_sandbox_attention(["cat", "sat", "mat"], sharpness=1.0)
    res2 = run_sandbox_attention("cat sat mat", sharpness=1.0)
    assert res1["step4_attention_weights"] == res2["step4_attention_weights"]
    assert res1["step5_output_vectors"] == res2["step5_output_vectors"]
    assert res1["dimensions"]["sqrt_d_k"] == round(math.sqrt(3), 4)

    for row in res1["step4_attention_weights"]:
        assert pytest.approx(sum(row), abs=1e-3) == 1.0

    raw = np.array(res1["step3_scores"]["raw_dot_products"])
    scaled = np.array(res1["step3_scores"]["scaled_scores"])
    assert np.allclose(scaled, raw / math.sqrt(3), atol=1e-3)


def test_sandbox_sharpness_changes_concentration() -> None:
    soft = run_sandbox_attention(["cat", "sat", "mat"], sharpness=0.4)
    std = run_sandbox_attention(["cat", "sat", "mat"], sharpness=1.0)
    sharp = run_sandbox_attention(["cat", "sat", "mat"], sharpness=2.5)

    soft_max = max(soft["step4_attention_weights"][1])
    std_max = max(std["step4_attention_weights"][1])
    sharp_max = max(sharp["step4_attention_weights"][1])
    assert soft_max < std_max < sharp_max


def test_sandbox_four_tokens_and_duplicate_tokens() -> None:
    res = run_sandbox_attention(["cat", "cat", "sat", "mat"], sharpness=1.0)
    assert len(res["tokens"]) == 4
    assert res["labels"] == ["1: cat", "2: cat", "3: sat", "4: mat"]
    assert len(res["step5_output_vectors"]) == 4


def test_sandbox_validation_rejects_bad_token_counts() -> None:
    with pytest.raises(SandboxValidationError):
        run_sandbox_attention(["cat", "sat"])
    with pytest.raises(SandboxValidationError):
        run_sandbox_attention(["a", "b", "c", "d", "e"])


def test_sentence_spans_and_empty_validation() -> None:
    spans = detect_sentence_spans("First sentence. Second sentence! Third?")
    assert len(spans) == 3
    assert spans[0]["sentence_index"] == 1
    assert spans[1]["text"] == "Second sentence!"

    with pytest.raises(ModelInputError):
        analyze_sentence("   ")
    with pytest.raises(ModelInputError):
        analyze_sentence("x" * (CONFIG.max_input_chars + 1))


def _make_fake_bundle(tokens: list[str], model_max_length: int = 512) -> CachedModelBundle:
    vocab = {tok: idx for idx, tok in enumerate(tokens)}

    class FakeTokenizer:
        all_special_tokens = ["[CLS]", "[SEP]", "[MASK]"]
        mask_token = "[MASK]"
        cls_token = "[CLS]"
        sep_token = "[SEP]"
        cls_token_id = 0
        sep_token_id = len(tokens) - 1

        def __init__(self) -> None:
            self.model_max_length = model_max_length

        def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = False, **kwargs):
            if kwargs.get("return_offsets_mapping"):
                return {
                    "input_ids": list(range(len(tokens))),
                    "offset_mapping": [(0, 0) for _ in tokens],
                }
            ids = [vocab.get(tok, 1) for tok in tokens]
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }

        def convert_ids_to_tokens(self, ids):
            if isinstance(ids, int):
                return tokens[ids] if 0 <= ids < len(tokens) else "[UNK]"
            return [tokens[i] if 0 <= i < len(tokens) else "[UNK]" for i in ids]

        def decode(self, ids):
            return self.convert_ids_to_tokens(ids[0])

    class FakeModel:
        config = SimpleNamespace(dim=768)

        def eval(self):
            return self

        def __call__(self, **kwargs):
            seq_len = kwargs["input_ids"].shape[1]
            raw = torch.arange(seq_len * seq_len, dtype=torch.float32).reshape(seq_len, seq_len)
            row_probs = torch.softmax(raw, dim=-1).unsqueeze(0).unsqueeze(0).repeat(1, 2, 1, 1)
            logits = torch.zeros((1, seq_len, max(10, len(tokens))), dtype=torch.float32)
            logits[0, :, 2] = 5.0
            return SimpleNamespace(attentions=(row_probs, row_probs), logits=logits)

    return CachedModelBundle(
        model_name="fake-distilbert",
        tokenizer=FakeTokenizer(),
        model=FakeModel(),
        device="cpu",
    )


def test_analyze_sentence_with_single_mask_bundle() -> None:
    bundle = _make_fake_bundle(["[CLS]", "the", "paris", "[MASK]", "[SEP]"])
    result = analyze_sentence("the paris [MASK]", bundle=bundle)
    assert result["num_layers"] == 2
    assert result["num_heads"] == 2
    assert result["mask_prediction"]["status"] == "available"
    assert len(result["mask_prediction"]["predictions"]) == CONFIG.top_k_mask_predictions
    assert result["tokens"][3]["kind"] == "mask"


def test_long_input_warning_and_overlapping_chunks() -> None:
    # 12 content tokens + [CLS]/[SEP] = 14 tokens against model_max_length=8
    long_toks = ["[CLS]"] + [f"w{i}" for i in range(12)] + ["[SEP]"]
    bundle = _make_fake_bundle(long_toks, model_max_length=8)

    tok_preview = tokenize_text("some long text", tokenizer=bundle.tokenizer, chunk_overlap=2)
    assert tok_preview["exceeds_limit"] is True
    assert len(tok_preview["recommended_chunks"]) == 3

    # Default mode must never silently truncate
    with pytest.raises(ModelLengthError) as exc_info:
        analyze_sentence("some long text", long_mode="error", bundle=bundle)
    assert exc_info.value.tokenization["total_tokens"] == 14

    # Overlapping chunks mode runs all chunks independently
    chunked = analyze_sentence("some long text", long_mode="chunks", chunk_overlap=2, bundle=bundle)
    assert len(chunked["chunks"]) == 3
    assert chunked["chunks"][1]["overlap_tokens"] == 2
    assert "does NOT cross chunk boundaries" in chunked["chunk_note"]

    # Slice API fetches chunk attention row & window cleanly
    sl = get_attention_slice(chunked["analysis_id"], chunk_index=1, layer=0, head=1, query_index=2)
    assert len(sl["query_weights"]) == chunked["chunks"][1]["token_count"]

    # Explicit truncate mode reports exact warning
    truncated = analyze_sentence("some long text", long_mode="truncate", bundle=bundle)
    assert truncated["token_count"] == 8
    assert "Explicit truncation enabled" in truncated["truncation_warning"]


def test_api_routes_tokenize_and_vendor_plotly() -> None:
    client = TestClient(app)
    home = client.get("/")
    assert home.status_code == 200
    assert "Inside the Transformer" in home.text

    plotly_js = client.get("/vendor/plotly.min.js")
    assert plotly_js.status_code == 200
    assert len(plotly_js.content) > 100_000

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    tok = client.post("/api/tokenize", json={"text": "Transformers unforgettably revolutionize NLP. Next sentence!"})
    assert tok.status_code == 200
    tok_json = tok.json()
    assert tok_json["model_max_length"] == 512
    assert len(tok_json["sentences"]) == 2
    assert any(t["kind"] == "subword" for t in tok_json["tokens"])
    assert any(t["char_end"] > t["char_start"] for t in tok_json["tokens"])

    sb = client.post("/api/sandbox", json={"tokens": ["cat", "sat", "mat"], "sharpness": 1.5})
    assert sb.status_code == 200
    assert len(sb.json()["step4_attention_weights"]) == 3

    bad_sb = client.post("/api/sandbox", json={"tokens": ["only", "two"]})
    assert bad_sb.status_code == 400

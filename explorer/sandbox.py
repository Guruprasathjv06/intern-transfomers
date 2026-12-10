"""Deterministic Self-Attention Sandbox math engine (Mode 1).

Uses tiny, fixed toy vectors and projection matrices so learners can trace
every step of scaled dot-product self-attention with reproducible numbers.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from explorer.charts import build_attention_heatmap_figure
from explorer.config import CONFIG


class SandboxValidationError(ValueError):
    """Raised when sandbox token or parameter inputs are invalid."""


EMBEDDING_DIMS = ["Entity / Noun", "Action / Verb", "Place / Object", "Modifier / Context"]
HEAD_DIMS = ["h1", "h2", "h3"]

# Hand-crafted 4D toy vectors for common example words so math is intuitive.
TOY_LEXICON: dict[str, list[float]] = {
    "cat": [1.0, 0.1, 0.2, 0.2],
    "sat": [0.1, 1.0, 0.4, 0.1],
    "mat": [0.7, 0.1, 1.0, -0.2],
    "dog": [1.0, 0.2, 0.1, 0.2],
    "the": [0.3, 0.0, 0.2, 0.9],
    "on": [0.1, 0.3, 0.8, 0.5],
    "rug": [0.6, 0.1, 1.0, -0.1],
    "quietly": [0.0, 0.6, 0.1, 0.9],
    "she": [0.9, 0.1, 0.0, 0.6],
    "he": [0.9, 0.1, 0.0, 0.5],
    "it": [0.8, 0.1, 0.2, 0.7],
    "saw": [0.1, 1.0, 0.2, 0.2],
    "him": [0.8, 0.1, 0.1, 0.6],
    "her": [0.8, 0.1, 0.1, 0.6],
    "river": [0.7, 0.1, 0.9, 0.3],
    "bank": [0.8, 0.0, 0.8, -0.3],
    "flood": [0.4, 0.8, 0.6, 0.5],
    "money": [0.8, 0.1, 0.2, -0.8],
    "king": [1.0, 0.2, 0.1, 0.8],
    "queen": [1.0, 0.2, 0.1, 0.9],
}

# Fixed 4x3 projection matrices (d_model = 4, d_k = d_v = 3).
W_Q = np.array(
    [
        [1.1, 0.2, -0.4],
        [-0.2, 1.2, 0.5],
        [0.4, -0.3, 1.1],
        [0.1, 0.6, 0.2],
    ],
    dtype=np.float64,
)

W_K = np.array(
    [
        [1.0, -0.1, 0.5],
        [0.3, 1.1, -0.2],
        [-0.2, 0.5, 1.2],
        [0.2, 0.4, 0.1],
    ],
    dtype=np.float64,
)

W_V = np.array(
    [
        [1.0, 0.0, 0.2],
        [0.1, 1.0, -0.1],
        [0.0, 0.3, 1.0],
        [-0.2, 0.4, 0.3],
    ],
    dtype=np.float64,
)

SANDBOX_PRESETS: list[dict[str, Any]] = [
    {"id": "cat-sat-mat", "label": "cat sat mat", "tokens": ["cat", "sat", "mat"]},
    {"id": "the-cat-sat-quietly", "label": "the cat sat quietly", "tokens": ["the", "cat", "sat", "quietly"]},
    {"id": "she-saw-him", "label": "she saw him", "tokens": ["she", "saw", "him"]},
    {"id": "river-bank-flood", "label": "river bank flood", "tokens": ["river", "bank", "flood"]},
]


def _deterministic_vector(token: str) -> tuple[list[float], str]:
    """Return a reproducible 4D toy vector for any short token."""
    normalized = token.strip().lower()
    if normalized in TOY_LEXICON:
        return list(TOY_LEXICON[normalized]), "lexicon"

    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
    values = []
    for idx in range(4):
        raw_byte = digest[idx]
        # Map 0..255 deterministically into [-0.9, 0.9] in clean 0.1 increments
        step = round((raw_byte / 255.0) * 1.8 - 0.9, 1)
        values.append(float(step))
    return values, "hashed"


def _round_matrix(arr: np.ndarray, decimals: int = 4) -> list[list[float]]:
    return [[round(float(val), decimals) for val in row] for row in arr]


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def parse_sandbox_tokens(raw_tokens: list[str] | str) -> list[str]:
    """Validate and normalize 3 or 4 short sandbox tokens."""
    if isinstance(raw_tokens, str):
        tokens = [part.strip() for part in raw_tokens.replace(",", " ").split() if part.strip()]
    elif isinstance(raw_tokens, list):
        tokens = [str(part).strip() for part in raw_tokens if str(part).strip()]
    else:
        raise SandboxValidationError("Tokens must be provided as a list or space-separated string.")

    if len(tokens) < CONFIG.sandbox_min_tokens or len(tokens) > CONFIG.sandbox_max_tokens:
        raise SandboxValidationError(
            f"Please enter {CONFIG.sandbox_min_tokens} or {CONFIG.sandbox_max_tokens} short tokens "
            f"(received {len(tokens)})."
        )

    for tok in tokens:
        if len(tok) > 24:
            raise SandboxValidationError(
                f"Token '{tok[:18]}...' is too long for the sandbox. Keep tokens under 24 characters."
            )
    return tokens


def run_sandbox_attention(raw_tokens: list[str] | str, sharpness: float = 1.0) -> dict[str, Any]:
    """Compute all 5 steps of scaled dot-product self-attention for the Sandbox."""
    tokens = parse_sandbox_tokens(raw_tokens)

    try:
        sharpness_val = float(sharpness)
    except (TypeError, ValueError) as exc:
        raise SandboxValidationError("Attention sharpness must be a numeric value.") from exc

    if not math.isfinite(sharpness_val):
        raise SandboxValidationError("Attention sharpness must be finite.")
    sharpness_val = max(CONFIG.sandbox_min_sharpness, min(CONFIG.sandbox_max_sharpness, sharpness_val))

    # Disambiguate axis labels with 1-based position if a user repeats a token.
    labels = [f"{idx + 1}: {tok}" for idx, tok in enumerate(tokens)]

    token_vectors: list[list[float]] = []
    vector_sources: list[str] = []
    for tok in tokens:
        vec, source = _deterministic_vector(tok)
        token_vectors.append(vec)
        vector_sources.append(source)

    X = np.array(token_vectors, dtype=np.float64)  # (N, 4)
    Q = X @ W_Q  # (N, 3)
    K = X @ W_K  # (N, 3)
    V = X @ W_V  # (N, 3)

    d_k = K.shape[1]
    scale_factor = math.sqrt(d_k)

    raw_scores = Q @ K.T  # (N, N)
    scaled_scores = raw_scores / scale_factor
    sharp_logits = scaled_scores * sharpness_val
    attention_weights = _softmax_rows(sharp_logits)
    output_vectors = attention_weights @ V  # (N, 3)

    # Detailed step-5 breakdown: for each query token i, show a_ij * V_j contributions
    weighted_contributions: list[dict[str, Any]] = []
    for i, q_label in enumerate(labels):
        parts = []
        for j, k_label in enumerate(labels):
            weight = float(attention_weights[i, j])
            contrib = weight * V[j]
            parts.append(
                {
                    "key_label": k_label,
                    "weight": round(weight, 4),
                    "value_vector": [round(float(v), 4) for v in V[j]],
                    "weighted_vector": [round(float(c), 4) for c in contrib],
                }
            )
        weighted_contributions.append(
            {
                "query_label": q_label,
                "contributions": parts,
                "summed_output": [round(float(val), 4) for val in output_vectors[i]],
            }
        )

    heatmap_figure = build_attention_heatmap_figure(
        labels=labels,
        weights=_round_matrix(attention_weights, 4),
        title=f"Step 4: Sandbox Attention Weights (Sharpness = {sharpness_val:.2f}x)",
        colorscale="Teal",
        height=350,
    )

    return {
        "disclaimer": (
            "Educational Toy Example: These vectors, projection matrices, and sharpness controls "
            "demonstrate the self-attention equations step by step. They are NOT weights from the "
            "pretrained DistilBERT model."
        ),
        "tokens": tokens,
        "labels": labels,
        "vector_sources": vector_sources,
        "dimensions": {
            "d_model": int(X.shape[1]),
            "d_k": int(d_k),
            "sqrt_d_k": round(scale_factor, 4),
            "sharpness": round(sharpness_val, 2),
        },
        "embedding_dims": EMBEDDING_DIMS,
        "head_dims": HEAD_DIMS,
        "projection_matrices": {
            "W_Q": _round_matrix(W_Q, 2),
            "W_K": _round_matrix(W_K, 2),
            "W_V": _round_matrix(W_V, 2),
        },
        "step1_token_vectors": _round_matrix(X, 2),
        "step2_qkv": {
            "Q": _round_matrix(Q, 4),
            "K": _round_matrix(K, 4),
            "V": _round_matrix(V, 4),
        },
        "step3_scores": {
            "raw_dot_products": _round_matrix(raw_scores, 4),
            "scaled_scores": _round_matrix(scaled_scores, 4),
            "sharpness_logits": _round_matrix(sharp_logits, 4),
        },
        "step4_attention_weights": _round_matrix(attention_weights, 4),
        "step4_heatmap_figure": heatmap_figure,
        "step5_output_vectors": _round_matrix(output_vectors, 4),
        "step5_breakdown": weighted_contributions,
    }

"""Application configuration and constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


def _default_host() -> str:
    if "HOST" in os.environ:
        return os.environ["HOST"]
    # Cloud hosts (Render, Railway, Docker) inject PORT and expect 0.0.0.0 binding.
    return "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"


def _default_port() -> int:
    try:
        return int(os.environ.get("PORT", "8000"))
    except ValueError:
        return 8000


@dataclass(frozen=True)
class AppConfig:
    app_title: str = "Inside the Transformer: An Interactive Attention Explorer"
    host: str = _default_host()
    port: int = _default_port()
    default_model_name: str = "distilbert/distilbert-base-uncased"
    device: str = "cpu"
    max_input_chars: int = 20000
    default_chunk_overlap: int = 64
    inline_matrix_token_limit: int = 40
    top_k_mask_predictions: int = 5
    sandbox_min_tokens: int = 3
    sandbox_max_tokens: int = 4
    sandbox_min_sharpness: float = 0.25
    sandbox_max_sharpness: float = 3.0


CONFIG = AppConfig()

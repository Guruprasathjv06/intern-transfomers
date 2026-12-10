"""Local Starlette + Uvicorn server for Inside the Transformer: An Interactive Attention Explorer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from explorer.charts import build_attention_heatmap_figure, build_token_focus_bar_figure
from explorer.config import CONFIG, STATIC_DIR
from explorer.model_service import (
    EXAMPLE_SENTENCES,
    ModelInputError,
    ModelLengthError,
    ModelLoadError,
    analyze_sentence,
    get_attention_slice,
    get_model_status,
    tokenize_text,
)
from explorer.sandbox import (
    SANDBOX_PRESETS,
    SandboxValidationError,
    run_sandbox_attention,
)

PLOTLY_JS_PATH = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"


async def index(request: Request) -> Response:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Missing static/index.html</h1>", status_code=500)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def favicon(request: Request) -> Response:
    return Response(status_code=204)


async def plotly_vendor_js(request: Request) -> Response:
    if not PLOTLY_JS_PATH.exists():
        return Response("Plotly bundle not found.", status_code=404)
    return FileResponse(
        path=str(PLOTLY_JS_PATH),
        media_type="application/javascript",
        headers={"Cache-Control": "public, max-age=86400"},
    )


async def health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "app_title": CONFIG.app_title,
            "model": get_model_status(CONFIG.default_model_name),
            "limits": {
                "max_input_chars": CONFIG.max_input_chars,
                "default_chunk_overlap": CONFIG.default_chunk_overlap,
                "inline_matrix_token_limit": CONFIG.inline_matrix_token_limit,
                "sandbox_min_tokens": CONFIG.sandbox_min_tokens,
                "sandbox_max_tokens": CONFIG.sandbox_max_tokens,
                "sandbox_min_sharpness": CONFIG.sandbox_min_sharpness,
                "sandbox_max_sharpness": CONFIG.sandbox_max_sharpness,
            },
            "sandbox_presets": SANDBOX_PRESETS,
            "model_examples": EXAMPLE_SENTENCES,
        }
    )


async def tokenize_endpoint(request: Request) -> JSONResponse:
    try:
        raw_body = await request.body()
        payload: dict[str, Any] = await request.json() if raw_body else {}
        if not isinstance(payload, dict):
            raise ModelInputError("Request body must be a JSON object.")
        text = str(payload.get("text", ""))
        chunk_overlap = int(payload.get("chunk_overlap", CONFIG.default_chunk_overlap))
        result = tokenize_text(
            text,
            model_name=CONFIG.default_model_name,
            chunk_overlap=chunk_overlap,
        )
        return JSONResponse(result)
    except ModelInputError as exc:
        return JSONResponse({"error": str(exc), "error_type": "validation"}, status_code=400)
    except ModelLoadError as exc:
        return JSONResponse({"error": str(exc), "error_type": "model_load"}, status_code=503)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"error": f"Unexpected tokenization error: {exc}", "error_type": "server"},
            status_code=500,
        )


async def sandbox_compute(request: Request) -> JSONResponse:
    try:
        raw_body = await request.body()
        payload: dict[str, Any] = await request.json() if raw_body else {}
        if not isinstance(payload, dict):
            raise SandboxValidationError("Request body must be a JSON object.")
        tokens = payload.get("tokens", ["cat", "sat", "mat"])
        sharpness = payload.get("sharpness", 1.0)
        result = run_sandbox_attention(tokens, sharpness=sharpness)
        return JSONResponse(result)
    except SandboxValidationError as exc:
        return JSONResponse({"error": str(exc), "error_type": "validation"}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"error": f"Unexpected sandbox calculation error: {exc}", "error_type": "server"},
            status_code=500,
        )


async def model_analyze(request: Request) -> JSONResponse:
    try:
        raw_body = await request.body()
        payload: dict[str, Any] = await request.json() if raw_body else {}
        if not isinstance(payload, dict):
            raise ModelInputError("Request body must be a JSON object.")
        text = str(payload.get("text", ""))
        long_mode = str(payload.get("long_mode", "error"))
        chunk_overlap = int(payload.get("chunk_overlap", CONFIG.default_chunk_overlap))

        result = analyze_sentence(
            text,
            model_name=CONFIG.default_model_name,
            long_mode=long_mode,
            chunk_overlap=chunk_overlap,
        )

        first_chunk = result["chunks"][0]
        axis_labels = [item["axis_label"] for item in first_chunk["tokens"]]
        win_matrix = first_chunk["initial_matrix_window"]
        win_labels_r = axis_labels[: len(win_matrix)]
        win_labels_c = axis_labels[: len(win_matrix[0])] if win_matrix else []
        focus_idx = first_chunk["initial_focus_index"]

        result["initial_heatmap_figure"] = build_attention_heatmap_figure(
            labels=axis_labels,
            weights=win_matrix,
            x_labels=win_labels_c,
            y_labels=win_labels_r,
            title="Layer 1 · Head 1 Attention Heatmap",
            colorscale="cyan",
            height=460,
        )
        result["initial_focus_figure"] = build_token_focus_bar_figure(
            source_label=axis_labels[focus_idx],
            target_labels=axis_labels,
            weights=first_chunk["initial_focus_weights"],
        )
        return JSONResponse(result)
    except ModelLengthError as exc:
        return JSONResponse(
            {
                "error": str(exc),
                "error_type": "exceeds_max_length",
                "tokenization": exc.tokenization,
            },
            status_code=400,
        )
    except ModelInputError as exc:
        return JSONResponse({"error": str(exc), "error_type": "validation"}, status_code=400)
    except ModelLoadError as exc:
        return JSONResponse({"error": str(exc), "error_type": "model_load"}, status_code=503)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"error": f"Unexpected model inference error: {exc}", "error_type": "server"},
            status_code=500,
        )


async def model_slice(request: Request) -> JSONResponse:
    try:
        raw_body = await request.body()
        payload: dict[str, Any] = await request.json() if raw_body else {}
        if not isinstance(payload, dict):
            raise ModelInputError("Request body must be a JSON object.")

        result = get_attention_slice(
            analysis_id=str(payload.get("analysis_id", "")),
            chunk_index=int(payload.get("chunk_index", 0)),
            layer=int(payload.get("layer", 0)),
            head=int(payload.get("head", 0)),
            query_index=int(payload.get("query_index", 0)),
            row_start=int(payload.get("row_start", 0)),
            row_limit=int(payload.get("row_limit", 32)),
            col_start=int(payload.get("col_start", 0)),
            col_limit=int(payload.get("col_limit", 32)),
        )
        return JSONResponse(result)
    except ModelInputError as exc:
        return JSONResponse({"error": str(exc), "error_type": "validation"}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"error": f"Unexpected slice lookup error: {exc}", "error_type": "server"},
            status_code=500,
        )


STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = Starlette(
    debug=False,
    routes=[
        Route("/", endpoint=index, methods=["GET"]),
        Route("/favicon.ico", endpoint=favicon, methods=["GET"]),
        Route("/vendor/plotly.min.js", endpoint=plotly_vendor_js, methods=["GET"]),
        Route("/api/health", endpoint=health, methods=["GET"]),
        Route("/api/tokenize", endpoint=tokenize_endpoint, methods=["POST"]),
        Route("/api/sandbox", endpoint=sandbox_compute, methods=["POST"]),
        Route("/api/model/analyze", endpoint=model_analyze, methods=["POST"]),
        Route("/api/model/slice", endpoint=model_slice, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ],
)


if __name__ == "__main__":
    uvicorn.run("app:app", host=CONFIG.host, port=CONFIG.port, reload=False)

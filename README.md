# Inside the Transformer: An Interactive Attention Explorer

An educational, locally runnable web application that teaches how transformer self-attention works—first step by step on a tiny deterministic example, and then inside a real pretrained transformer (`distilbert/distilbert-base-uncased`) running locally on CPU.

> **Web UI Note:** Built with a lightweight **Starlette + Uvicorn** backend and an interactive **HTML/CSS/JS + Plotly** frontend (with `plotly.min.js` served locally from the installed Python `plotly` package—no CDN or Streamlit required).

## Features

### Mode 1: Self-Attention Sandbox (Toy Math Lab)
- Enter **3 or 4 short tokens** (for example `cat sat mat` or `the cat sat quietly`), pick a built-in preset, **or** open the integrated sentence/paragraph WordPiece tokenizer to inspect subwords/IDs and load a 3–4 token slice directly into the Sandbox.
- Deterministic 4D toy vectors and fixed 4×3 projection matrices (`W_Q`, `W_K`, `W_V`) ensure identical inputs always produce identical numbers.
- Click any token pill in Step 1 to highlight that token across `X`, `Q`, `K`, `V`, scores, heatmap, and weighted output tables.
- Inspect every step of scaled dot-product self-attention:
  1. **Token Vectors (`X`)**
  2. **Query (`Q`), Key (`K`), and Value (`V`) Vectors** (plus expandable projection matrices)
  3. **Query-Key Scores & Scaling** (`QK^T` and `QK^T / sqrt(d_k)`)
  4. **Softmax Attention Weights Heatmap** (interactive Midnight Aurora Plotly heatmap)
  5. **Resulting Weighted Value Vectors (`A · V`)** with per-token weighted contribution breakdowns
- Adjust the **Attention Sharpness** slider (`0.25x` to `3.00x`) to see how temperature/sharpness reshapes the softmax distribution live.
- Clearly labeled as an educational math sandbox—not weights from the pretrained model.

### Mode 2: Real Model Explorer (`distilbert/distilbert-base-uncased`)
- Enter a **full sentence or multi-sentence paragraph** in the multiline box, or pick one of the built-in examples (including the **Long Passage (>512 tokens)** demo).
- **WordPiece Tokenization & Synchronized Text View:** Tokenizes locally with `distilbert/distilbert-base-uncased` (showing special tokens, `##` subwords, and token IDs). Selecting any token highlights its exact span in the source text while displaying readable `S1`, `S2`, ... sentence boundary badges without changing tokenization.
- **Step-Through Token Reveal (Learning View):** Play or step through tokens one by one in sequence order—explicitly labeled as separate from model computation, since DistilBERT processes the full sequence in parallel.
- **Long-Input Handling (>512 tokens):** Respects the tokenizer's actual `model_max_length` (512 tokens). Never truncates silently; warns first and lets you either process **overlapping chunks** (showing exact chunk start/end spans and explaining that attention does not cross chunk boundaries) or explicitly truncate to the first 512 tokens.
- **Paginated Lists & Matrix Windows:** Keeps long token lists and large attention matrices fast and readable via token pagination, a single-query attention bar chart + scrollable table, and `32×32` heatmap window navigation.
- Runs `distilbert/distilbert-base-uncased` locally on CPU in evaluation mode (`model.eval()`) with `torch.inference_mode()` and `output_attentions=True`.
- **Interactive Architecture Diagram:** `Text → WordPiece Tokens → Embeddings → Transformer Layers (Layer 1–6) → Output Logits`, highlighting the currently selected layer.
- **Masked-Word Prediction:** When the analyzed sequence/chunk contains **exactly one `[MASK]` token**, displays the top 5 predicted replacements and probabilities.
- **Privacy & Epistemic Caveat:** User text stays in ephemeral local RAM during the session; attention maps are clearly framed as visualizations of attention weights, not complete explanations of model decisions.

## Windows Setup and Run Instructions

1. **Open PowerShell in the project folder:**

   ```powershell
   cd "C:\Users\GURU PRASATH JV\OneDrive\Desktop\Transfomers"
   ```

2. **(Recommended) Create and activate a virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

   *(Note: If you want CPU-only PyTorch wheels on Windows, you can install PyTorch from `https://download.pytorch.org/whl/cpu` before or alongside `requirements.txt`.)*

4. **Launch the application:**

   ```powershell
   python app.py
   ```

5. **Open in your browser:**

   Visit `http://127.0.0.1:8000`.

### First-Run Model Download

- Internet access is needed **only the first time** you analyze a sentence in **Mode 2**, when Hugging Face Transformers downloads the public `distilbert/distilbert-base-uncased` tokenizer and weights (~260 MB) into your local Hugging Face cache (`~/.cache/huggingface/`).
- No API key or paid inference service is required, and user-entered text never leaves your local machine.
- If the download fails (e.g., offline network or proxy issue), the interface displays a clear recovery message while **Mode 1 (Self-Attention Sandbox)** continues working offline.

## Project Files

```text
.
├── app.py                   # Starlette + Uvicorn web server and JSON API
├── explorer/
│   ├── __init__.py
│   ├── config.py            # Model name, CPU device, and input/sandbox limits
│   ├── sandbox.py           # Deterministic 5-step self-attention sandbox math
│   ├── model_service.py     # Cached local DistilBERT inference & [MASK] prediction
│   └── charts.py            # Plotly figure builders (heatmaps & token focus bar)
├── static/
│   ├── index.html           # Two-tab educational web interface
│   ├── styles.css           # Clean presentation layout and token styling
│   └── app.js               # Interactive Plotly updates, presets, and states
├── tests/
│   └── test_explorer.py     # Unit & API tests (sandbox math, limits, routes)
├── requirements.txt         # Pinned compatible package versions
├── README.md
├── PROJECT_REPORT.md
└── PRESENTATION_NOTES.md
```

## Running Tests

```powershell
python -m pytest -v
```

## Cloud Deployment (Render or Railway)

The repository includes [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), and [`render.yaml`](render.yaml) configured for CPU-only PyTorch (`distilbert/distilbert-base-uncased` pre-cached at build time) and dynamic `$PORT` binding (`0.0.0.0:${PORT:-8000}`).

- **Render (Blueprint / Docker):** Connect `https://github.com/Guruprasathjv06/intern-transfomers` as a **Blueprint** or **Web Service (Docker)** with health check `/api/health`. Note that PyTorch + DistilBERT requires at least ~1 GB RAM (Render's 512 MB Free plan will run Mode 1 Sandbox, while Mode 2 DistilBERT requires a >=1–2 GB plan such as Render Starter/Standard).
- **Railway:** Create a **New Project → Deploy from GitHub repo**, select `Guruprasathjv06/intern-transfomers`, and Railway will build directly from `Dockerfile` and expose `$PORT`.

# Project Report: Inside the Transformer — An Interactive Attention Explorer

## 1. Project Overview

**Inside the Transformer: An Interactive Attention Explorer** is a locally runnable educational web application designed to bridge the gap between textbook equations and real pretrained neural language models. Many learners encounter self-attention either as abstract matrix equations or as opaque heatmaps from large models without seeing how the two connect. This project pairs both perspectives in one clean interface:

1. **Mode 1 — Self-Attention Sandbox:** Walks step by step through scaled dot-product self-attention using small, deterministic 4-dimensional toy vectors and fixed 4×3 projection matrices.
2. **Mode 2 — Real Model Explorer:** Runs a real pretrained transformer (`distilbert/distilbert-base-uncased`) locally on CPU and visualizes its actual 6-layer, 12-head attention tensors alongside optional `[MASK]` word predictions.

## 2. Core Transformer Concepts Demonstrated

### Tokenization
Transformers do not read raw strings character-by-character or word-by-word in isolation; they split text into **tokens** drawn from a fixed vocabulary. DistilBERT uses WordPiece tokenization:
- Common words map to whole-word tokens (e.g., `cat`).
- Rare or complex words split into subword pieces prefixed by `##` (e.g., `un` + `##forget` + `##tably`).
- Special tokens `[CLS]` (sequence start) and `[SEP]` (sequence end) frame every input, and `[MASK]` marks a hidden word for masked language modeling.

### Query, Key, and Value Projections
In self-attention, each token embedding vector $x_i$ is projected into three distinct vectors via learned weight matrices $W_Q, W_K, W_V$:
- **Query ($Q_i$):** Encodes what context token $i$ is searching for.
- **Key ($K_j$):** Encodes what information token $j$ offers to other tokens.
- **Value ($V_j$):** Holds the content transmitted from token $j$ when it receives attention weight.

### Scaled Dot-Product Attention & Softmax Sharpness
Attention weights are computed as:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\alpha \cdot \frac{QK^\top}{\sqrt{d_k}}\right) V$$

- Dividing by $\sqrt{d_k}$ keeps dot-product magnitudes from growing too large as head dimension $d_k$ increases, preventing softmax saturation.
- In Mode 1, $\alpha$ (the **Attention Sharpness** slider, defaulting to $1.00$) illustrates how scaling logits concentrates weight onto the top-matching key ($\alpha > 1$) or flattens attention across all tokens ($\alpha < 1$).

### Multi-Head Architecture in DistilBERT
Whereas Mode 1 computes a single 3-dimensional head on 4D toy vectors, `distilbert/distilbert-base-uncased` uses 6 stacked transformer layers, each containing **12 parallel attention heads** over 768-dimensional hidden states ($d_k = 64$ per head). Different heads specialize in different patterns—such as attending to adjacent tokens, syntactic subjects, or long-range pronoun antecedents.

## 3. How the Visualization Works

- **Backend (`app.py`, `explorer/`):** Built with Starlette and Uvicorn.
  - `explorer/sandbox.py` runs deterministic NumPy matrix math for Steps 1–5 and validates 3–4 short tokens.
  - `explorer/model_service.py` caches the Hugging Face tokenizer and `AutoModelForMaskedLM` in memory, sets `model.eval()`, disables gradients via `torch.inference_mode()`, and passes `attn_implementation="eager"` with `output_attentions=True` so real attention tensors are returned reliably on CPU.
  - `explorer/charts.py` builds Plotly figure specifications, while `app.py` serves `plotly.min.js` directly from the installed `plotly` Python package so charts render interactively even offline.
- **Frontend (`static/`):**
  - Displays a two-tab layout with plain-language concept cards, interactive Plotly heatmaps (rows = token giving attention / Query, columns = token receiving attention / Key), an interactive pipeline diagram highlighting the active layer, clickable token pills synced with a sorted horizontal bar chart, and a `[MASK]` top-5 prediction panel.

## 4. Limitations and Responsible Interpretation

1. **Attention Is Not a Complete Explanation:** Attention heatmaps show how weights are distributed across value vectors in a specific layer and head, but feed-forward MLPs, residual skip connections, layer normalization, and interactions across all 72 heads also shape the final prediction.
2. **Input Limit & Long-Passage Chunking:** Mode 2 respects `distilbert/distilbert-base-uncased`'s actual `512`-token `model_max_length`. Inputs beyond 512 tokens trigger an explicit warning rather than silent truncation, allowing the user to process overlapping chunks (with visible boundaries and the reminder that attention does not cross chunk boundaries) or explicitly truncate. Large heatmaps paginate cleanly in `32×32` windows while single-query token attention inspects the full chunk.
3. **Single-Mask Prediction Scope:** Top-5 masked-word probabilities are displayed only when the input contains exactly one `[MASK]` token.
4. **English Uncased Vocabulary:** `distilbert/distilbert-base-uncased` lowercases text and is trained on English corpora; non-English text or domain jargon will fragment into many `##` subwords.

## 5. Possible Future Improvements

- **Attention Rollout / Head Aggregation:** Add an option to view mean attention across all 12 heads in a layer or cumulative attention flow across layers.
- **Side-by-Side Head Comparison:** Compare two heads (e.g., Head 3 vs. Head 9) simultaneously for pronoun resolution or syntactic dependencies.
- **Model Selector:** Allow switching between `distilbert/distilbert-base-uncased`, `bert-base-uncased`, or `roberta-base` in a local dropdown.
- **Exportable Snapshots:** Allow downloading the attention matrix as CSV or saving the Plotly heatmap as PNG for reports and slides.

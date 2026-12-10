# Presentation Notes: Demoing Inside the Transformer

Use this short guide when walking your internship supervisor through **Inside the Transformer: An Interactive Attention Explorer**.

---

## Plain-Language Elevator Pitch (30 Seconds)

> "I built a local educational web app that makes transformer self-attention concrete. In **Mode 1**, we trace the exact attention math on 3 or 4 words using tiny, reproducible vectors so you can see where every number comes from. In **Mode 2**, we run a real pretrained DistilBERT model locally on CPU—no API keys, no data leaving the laptop—and inspect its 6 layers and 12 attention heads on real sentences, including `[MASK]` word prediction."

---

## 5-Minute Live Demo Sequence

### Part 1: Quick Context (30 sec)
- Open `http://127.0.0.1:8000` and point out the two tabs (**Self-Attention Sandbox** and **Real Model Explorer**) plus the **Quick Plain-Language Guide** at the top.
- Highlight that everything runs locally on CPU and user text never leaves the machine.

### Part 2: Mode 1 — Self-Attention Sandbox (2 min)
1. Start with the default preset **`cat sat mat`** (already loaded).
2. Explicitly note the green banner: *"These are toy 4D vectors and fixed matrices to teach the math—not pretrained weights."*
3. Walk down Steps 1–5:
   - **Step 1 (`X`):** Each word has 4 readable numbers (Entity, Action, Place, Modifier).
   - **Step 2 (`Q, K, V`):** Explain the search analogy: *Query* = what the word is asking for, *Key* = what the word advertises, *Value* = what content it passes along.
   - **Step 3 (`QK^T / sqrt(d_k)`):** Show raw dot products vs. scaled scores (`÷ 1.7321`).
   - **Step 4 (Heatmap):** Point out rows = *giving attention*, columns = *receiving attention*, and each row sums to `1.00`.
   - **Step 5 (`A · V`):** Show how `sat` blends weighted Value vectors from `cat`, `sat`, and `mat` into a new context-aware vector.
4. Drag the **Attention Sharpness** slider from `1.00x` up to `2.50x` and down to `0.40x` to show how softmax concentrates or flattens attention live.

### Part 3: Mode 2 — Real Model Explorer (2 min)
1. Switch to **Mode 2: Real Model Explorer**.
2. Click the **`Pronoun Reference`** example (`The cat did not cross the street because it was too tired.`) and click **Analyze** (note that the model loads once and caches in memory).
3. Show the **Tokenized Sequence** (`[CLS]` and `[SEP]` markers) and the **Transformer Pipeline** diagram at the top.
4. Scrub through **Layers 1 to 6** and **Heads 1 to 12**; click the token **`it`** in the token strip to focus the horizontal bar chart on where `it` directs its attention.
5. Click **`Masked Word ([MASK])`** (`The capital of France is [MASK] and millions visit it each year.`) and click **Analyze**:
   - Point out the **Top 5 `[MASK]` predictions** (`paris`, etc.) and explain that DistilBERT was pretrained on masked-word prediction.
6. End with the **amber caution banner**: *"Attention maps show where the model places attention weights—they are a great diagnostic tool, not a complete explanation of why the model made a prediction."*

---

## Likely Supervisor Questions & Crisp Answers

- **Why `distilbert-base-uncased`?**
  It's a compact, public 6-layer BERT-family model (~66M parameters) that runs comfortably on a laptop CPU while still showing rich multi-head attention and `[MASK]` predictions.
- **Does any sentence go to the cloud?**
  No. Internet is only needed on the first run to download the public weights into the local Hugging Face cache. Inference runs 100% locally in `eval()` mode with gradients disabled.
- **How do you handle long paragraphs past DistilBERT's limit?**
  Mode 2 reads the tokenizer's actual `model_max_length` (512 tokens). Instead of silently dropping text, it warns the user and offers overlapping chunk processing (showing exact chunk start/end spans and reminding the learner that attention never crosses chunk boundaries) alongside paginated token strips and `32×32` heatmap windows.

"use strict";

const DAYLIGHT_SKY_SCALE = [
  [0.0, "#F8FAFC"],
  [0.35, "#E0F2FE"],
  [0.7, "#7DD3FC"],
  [1.0, "#38BDF8"],
];

const TOKEN_PAGE_SIZE = 60;
const MATRIX_WINDOW_SIZE = 32;
const FOCUS_TABLE_PAGE_SIZE = 25;

const state = {
  limits: {
    max_input_chars: 20000,
    default_chunk_overlap: 64,
    inline_matrix_token_limit: 40,
  },
  // Mode 1 state
  sandboxTimer: null,
  sandboxData: null,
  sandboxSelectedToken: 0,
  sandboxBridgeTokenization: null,
  sandboxBridgeSelectedToken: null,

  // Mode 2 state
  tokenizationData: null,
  modelData: null,
  activeChunkIndex: 0,
  selectedLayer: 0,
  selectedHead: 0,
  selectedToken: 0,
  tokenPage: 0,
  focusTablePage: 0,
  lastFocusPairs: [],
  matrixRowStart: 0,
  matrixColStart: 0,
  renderSeq: 0,

  // Step-through learning view state (separate from model computation)
  stepCount: 0,
  stepTimer: null,
};

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function showElement(el, visible) {
  if (el) el.classList.toggle("is-hidden", !visible);
}

function buildMatrixTable(rowLabels, colLabels, matrix, digits = 2, rowHeader = "Token", highlightedRow = -1) {
  const headCells = colLabels.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const bodyRows = matrix
    .map((row, rIdx) => {
      const cells = row
        .map((val) => `<td class="num">${Number(val).toFixed(digits)}</td>`)
        .join("");
      const cls = rIdx === highlightedRow ? ' class="is-row-highlighted"' : "";
      return `<tr${cls}><th>${escapeHtml(rowLabels[rIdx])}</th>${cells}</tr>`;
    })
    .join("");

  return `
    <table class="data-table">
      <thead>
        <tr><th>${escapeHtml(rowHeader)}</th>${headCells}</tr>
      </thead>
      <tbody>${bodyRows}</tbody>
    </table>
  `;
}

/**
 * Render source text with visible sentence-boundary markers (S1, S2...) and optional
 * active token / chunk range highlighting without altering how the tokenizer reads text.
 */
function renderHighlightedTextHtml(text, sentences, activeToken, chunkRange = null) {
  if (!text) return "";
  const sentStarts = new Map();
  (sentences || []).forEach((s) => {
    sentStarts.set(s.char_start, s.sentence_index);
  });

  const hlStart = activeToken && activeToken.char_end > activeToken.char_start ? activeToken.char_start : -1;
  const hlEnd = activeToken && activeToken.char_end > activeToken.char_start ? activeToken.char_end : -1;
  const chStart = chunkRange && chunkRange.char_end > chunkRange.char_start ? chunkRange.char_start : -1;
  const chEnd = chunkRange && chunkRange.char_end > chunkRange.char_start ? chunkRange.char_end : -1;

  const cuts = new Set([0, text.length]);
  sentStarts.forEach((_, pos) => {
    if (pos >= 0 && pos <= text.length) cuts.add(pos);
  });
  if (hlStart >= 0) {
    cuts.add(Math.max(0, hlStart));
    cuts.add(Math.min(text.length, hlEnd));
  }
  if (chStart >= 0) {
    cuts.add(Math.max(0, chStart));
    cuts.add(Math.min(text.length, chEnd));
  }

  const sorted = Array.from(cuts).sort((a, b) => a - b);
  let html = "";
  for (let i = 0; i < sorted.length - 1; i++) {
    const a = sorted[i];
    const b = sorted[i + 1];
    if (sentStarts.has(a)) {
      html += `<span class="sent-tag" title="Sentence ${sentStarts.get(a)}">S${sentStarts.get(a)}</span>`;
    }
    const seg = escapeHtml(text.slice(a, b));
    const isToken = hlStart >= 0 && a >= hlStart && b <= hlEnd;
    const isChunk = chStart >= 0 && a >= chStart && b <= chEnd;

    if (isToken) {
      html += `<mark class="tok-hl-active">${seg}</mark>`;
    } else if (isChunk) {
      html += `<span class="tok-hl-chunk">${seg}</span>`;
    } else {
      html += seg;
    }
  }
  return html;
}

/* ==================== TAB SWITCHING ==================== */
function initTabs() {
  const buttons = document.querySelectorAll(".seg-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      panels.forEach((p) => {
        p.classList.toggle("is-active", p.id === `panel-${target}`);
      });

      if (target === "sandbox") {
        const el = document.getElementById("sandbox-heatmap");
        if (el && el.data) Plotly.Plots.resize(el);
      } else if (target === "model") {
        const hm = document.getElementById("model-heatmap");
        const bar = document.getElementById("model-focus-chart");
        if (hm && hm.data) Plotly.Plots.resize(hm);
        if (bar && bar.data) Plotly.Plots.resize(bar);
      }
    });
  });
}

/* ==================== MODE 1: SANDBOX ==================== */
function formatSharpnessLabel(val) {
  const num = Number(val);
  if (Math.abs(num - 1.0) < 0.01) return "1.00x (Standard)";
  if (num < 1.0) return `${num.toFixed(2)}x (Softer)`;
  return `${num.toFixed(2)}x (Sharper)`;
}

async function runSandbox() {
  const tokensInput = document.getElementById("sandbox-tokens-input").value;
  const sharpness = Number(document.getElementById("sharpness-slider").value);
  const errEl = document.getElementById("sandbox-error");
  const loadingEl = document.getElementById("sandbox-loading");
  const resultsEl = document.getElementById("sandbox-results");

  showElement(errEl, false);
  showElement(loadingEl, true);

  try {
    const resp = await fetch("/api/sandbox", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tokens: tokensInput, sharpness }),
    });
    const data = await resp.json();
    showElement(loadingEl, false);

    if (!resp.ok) {
      errEl.textContent = data.error || "Unable to compute sandbox attention.";
      showElement(errEl, true);
      showElement(resultsEl, false);
      return;
    }

    state.sandboxData = data;
    if (state.sandboxSelectedToken >= data.labels.length) {
      state.sandboxSelectedToken = 0;
    }
    showElement(resultsEl, true);
    renderSandboxResults();
  } catch (err) {
    showElement(loadingEl, false);
    errEl.textContent = `Network or server error: ${err.message}`;
    showElement(errEl, true);
  }
}

function renderSandboxResults() {
  const data = state.sandboxData;
  if (!data) return;

  const labels = data.labels;
  const headDims = data.head_dims;
  const hlRow = state.sandboxSelectedToken;

  // Synchronized clickable token pills for Mode 1
  const pillBox = document.getElementById("sandbox-token-pills");
  pillBox.innerHTML = labels
    .map((lbl, idx) => {
      const sel = idx === hlRow ? "is-selected" : "";
      const src = data.vector_sources[idx];
      return `
        <button type="button" class="token-pill token-pill--word ${sel}" data-sb-idx="${idx}">
          <span>${escapeHtml(lbl)}</span>
          <span class="token-id-tag">${escapeHtml(src)}</span>
        </button>
      `;
    })
    .join("");
  pillBox.querySelectorAll(".token-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sandboxSelectedToken = Number(btn.dataset.sbIdx);
      renderSandboxResults();
    });
  });

  // Step 1
  document.getElementById("step1-table").innerHTML = buildMatrixTable(
    labels,
    data.embedding_dims,
    data.step1_token_vectors,
    2,
    "Token (Position)",
    hlRow
  );

  // Step 2
  document.getElementById("step2-qkv").innerHTML = `
    <div class="mini-card">
      <h4>Queries (<code>Q = XW_Q</code>)</h4>
      <div class="table-wrap">${buildMatrixTable(labels, headDims, data.step2_qkv.Q, 3, "Token", hlRow)}</div>
    </div>
    <div class="mini-card">
      <h4>Keys (<code>K = XW_K</code>)</h4>
      <div class="table-wrap">${buildMatrixTable(labels, headDims, data.step2_qkv.K, 3, "Token", hlRow)}</div>
    </div>
    <div class="mini-card">
      <h4>Values (<code>V = XW_V</code>)</h4>
      <div class="table-wrap">${buildMatrixTable(labels, headDims, data.step2_qkv.V, 3, "Token", hlRow)}</div>
    </div>
  `;

  const embRows = data.embedding_dims;
  document.getElementById("step2-matrices").innerHTML = `
    <div class="mini-card">
      <h4><code>W_Q</code> (4&times;3)</h4>
      <div class="table-wrap">${buildMatrixTable(embRows, headDims, data.projection_matrices.W_Q, 2, "Dim")}</div>
    </div>
    <div class="mini-card">
      <h4><code>W_K</code> (4&times;3)</h4>
      <div class="table-wrap">${buildMatrixTable(embRows, headDims, data.projection_matrices.W_K, 2, "Dim")}</div>
    </div>
    <div class="mini-card">
      <h4><code>W_V</code> (4&times;3)</h4>
      <div class="table-wrap">${buildMatrixTable(embRows, headDims, data.projection_matrices.W_V, 2, "Dim")}</div>
    </div>
  `;

  // Step 3
  const dims = data.dimensions;
  document.getElementById("step3-formula-note").innerHTML =
    `Dot products (<code>QK^T</code>) are divided by <code>&radic;${dims.d_k} = ${dims.sqrt_d_k}</code>, ` +
    `then multiplied by sharpness <code>${dims.sharpness.toFixed(2)}x</code> before softmax.`;

  document.getElementById("step3-scores").innerHTML = `
    <div class="mini-card">
      <h4>1. Raw Dot Products (<code>QK^T</code>)</h4>
      <div class="table-wrap">${buildMatrixTable(labels, labels, data.step3_scores.raw_dot_products, 3, "Q \\ K", hlRow)}</div>
    </div>
    <div class="mini-card">
      <h4>2. Scaled Scores (<code>QK^T / ${dims.sqrt_d_k}</code>)</h4>
      <div class="table-wrap">${buildMatrixTable(labels, labels, data.step3_scores.scaled_scores, 3, "Q \\ K", hlRow)}</div>
    </div>
    <div class="mini-card">
      <h4>3. Softmax Input (<code>&times; ${dims.sharpness.toFixed(2)}</code>)</h4>
      <div class="table-wrap">${buildMatrixTable(labels, labels, data.step3_scores.sharpness_logits, 3, "Q \\ K", hlRow)}</div>
    </div>
  `;

  // Step 4
  const fig = data.step4_heatmap_figure;
  Plotly.react("sandbox-heatmap", fig.data, fig.layout, { responsive: true, displayModeBar: false });
  document.getElementById("step4-matrix").innerHTML = buildMatrixTable(
    labels,
    labels,
    data.step4_attention_weights,
    4,
    "Giving \\ Receiving",
    hlRow
  );

  // Step 5
  document.getElementById("step5-outputs").innerHTML = buildMatrixTable(
    labels,
    headDims.map((h) => `out_${h}`),
    data.step5_output_vectors,
    4,
    "Token Output",
    hlRow
  );

  document.getElementById("step5-breakdown").innerHTML = data.step5_breakdown
    .map((item, idx) => {
      const hlClass = idx === hlRow ? " is-highlighted" : "";
      const partsHtml = item.contributions
        .map(
          (c) => `
          <div class="contrib-row">
            <span><strong>${escapeHtml(c.key_label)}</strong> (&alpha;=${c.weight.toFixed(3)})</span>
            <code>[${c.weighted_vector.map((v) => v.toFixed(3)).join(", ")}]</code>
          </div>`
        )
        .join("");
      return `
        <div class="mini-card${hlClass}">
          <h4>${escapeHtml(item.query_label)} &rarr; Summed Output</h4>
          ${partsHtml}
          <div class="contrib-row" style="margin-top:6px;font-weight:700;">
            <span>Sum</span>
            <code>[${item.summed_output.map((v) => v.toFixed(4)).join(", ")}]</code>
          </div>
        </div>
      `;
    })
    .join("");
}

/* Mode 1 Sentence/Paragraph -> Sandbox Tokenizer Bridge */
async function tokenizeForSandboxBridge() {
  const text = document.getElementById("sandbox-para-input").value;
  const errEl = document.getElementById("sandbox-bridge-error");
  const prevEl = document.getElementById("sandbox-bridge-preview");
  const applyBtn = document.getElementById("sandbox-apply-slice-btn");
  showElement(errEl, false);

  try {
    const resp = await fetch("/api/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errEl.textContent = data.error || "Tokenization failed.";
      showElement(errEl, true);
      showElement(prevEl, false);
      applyBtn.disabled = true;
      return;
    }

    // Content tokens (skip [CLS] and [SEP] so sandbox receives real words/subwords)
    const contentTokens = data.tokens.filter((t) => t.kind !== "special");
    if (contentTokens.length < 3) {
      errEl.textContent = "Please enter at least 3 non-special tokens to slice into the Sandbox.";
      showElement(errEl, true);
      showElement(prevEl, false);
      applyBtn.disabled = true;
      return;
    }

    state.sandboxBridgeTokenization = { ...data, contentTokens };
    state.sandboxBridgeSelectedToken = contentTokens[0];

    const startSel = document.getElementById("sandbox-slice-start");
    startSel.innerHTML = contentTokens
      .slice(0, Math.max(1, contentTokens.length - 2))
      .map((t, idx) => `<option value="${idx}">${idx + 1}: ${escapeHtml(t.token)}</option>`)
      .join("");
    applyBtn.disabled = false;
    showElement(prevEl, true);
    renderSandboxBridgePreview();
  } catch (err) {
    errEl.textContent = `Tokenization error: ${err.message}`;
    showElement(errEl, true);
  }
}

function renderSandboxBridgePreview() {
  const info = state.sandboxBridgeTokenization;
  if (!info) return;

  document.getElementById("sandbox-bridge-text").innerHTML = renderHighlightedTextHtml(
    info.input_text,
    info.sentences,
    state.sandboxBridgeSelectedToken
  );

  const box = document.getElementById("sandbox-bridge-tokens");
  box.innerHTML = info.tokens
    .slice(0, 80)
    .map((t) => {
      const sel = state.sandboxBridgeSelectedToken && state.sandboxBridgeSelectedToken.index === t.index ? "is-selected" : "";
      return `
        <button type="button" class="token-pill token-pill--${escapeHtml(t.kind)} ${sel}" data-btok="${t.index}">
          <span class="token-idx">#${t.index}</span>
          <span>${escapeHtml(t.token)}</span>
          <span class="token-id-tag">${t.token_id}</span>
        </button>
      `;
    })
    .join("");

  box.querySelectorAll(".token-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.btok);
      state.sandboxBridgeSelectedToken = info.tokens[idx];
      renderSandboxBridgePreview();
    });
  });
}

function applySandboxBridgeSlice() {
  const info = state.sandboxBridgeTokenization;
  if (!info) return;
  const start = Number(document.getElementById("sandbox-slice-start").value || 0);
  const count = Number(document.getElementById("sandbox-slice-len").value || 3);
  let slice = info.contentTokens.slice(start, start + count);
  if (slice.length < 3) {
    slice = info.contentTokens.slice(Math.max(0, info.contentTokens.length - count));
  }
  document.getElementById("sandbox-tokens-input").value = slice.map((t) => t.token).join(" ");
  runSandbox();
}

/* ==================== MODE 2: TOKENIZATION & REAL MODEL ==================== */
function updateCharCounter() {
  const input = document.getElementById("model-text-input");
  const counter = document.getElementById("model-char-counter");
  const len = input.value.length;
  counter.textContent = `${len.toLocaleString()} chars`;
}

function stopStepPlayback() {
  if (state.stepTimer) {
    clearInterval(state.stepTimer);
    state.stepTimer = null;
  }
  const btn = document.getElementById("step-play-btn");
  if (btn) btn.textContent = "Play";
}

function getActiveTokens() {
  if (state.modelData && state.modelData.chunks && state.modelData.chunks[state.activeChunkIndex]) {
    return state.modelData.chunks[state.activeChunkIndex].tokens;
  }
  if (state.tokenizationData) {
    return state.tokenizationData.tokens;
  }
  return [];
}

function getActiveChunkMeta() {
  if (state.modelData && state.modelData.chunks && state.modelData.chunks[state.activeChunkIndex]) {
    return state.modelData.chunks[state.activeChunkIndex];
  }
  return null;
}

async function previewTokenization() {
  const text = document.getElementById("model-text-input").value;
  const overlap = Number(document.getElementById("chunk-overlap-select").value);
  const errEl = document.getElementById("model-error");
  const longWarn = document.getElementById("model-long-warning");
  const emptyEl = document.getElementById("model-empty");

  showElement(errEl, false);
  showElement(longWarn, false);

  if (!text.trim()) {
    errEl.textContent = "Please enter a sentence or paragraph first.";
    showElement(errEl, true);
    showElement(document.getElementById("model-token-inspector"), false);
    showElement(document.getElementById("model-step-through"), false);
    showElement(emptyEl, true);
    return null;
  }

  try {
    const resp = await fetch("/api/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, chunk_overlap: overlap }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errEl.textContent = data.error || "Unable to tokenize text.";
      showElement(errEl, true);
      return null;
    }

    state.tokenizationData = data;
    // Clear stale model output if user re-tokenized different text
    if (state.modelData && state.modelData.input_text !== data.input_text) {
      state.modelData = null;
      showElement(document.getElementById("model-results"), false);
    }

    state.tokenPage = 0;
    state.selectedToken = Math.min(1, data.tokens.length - 1);
    state.stepCount = Math.min(1, data.tokens.length);
    stopStepPlayback();

    const tokPill = document.getElementById("model-tok-counter");
    tokPill.textContent = `${data.total_tokens} / ${data.model_max_length} tokens`;
    tokPill.classList.toggle("is-warn", data.exceeds_limit);

    showElement(emptyEl, false);
    showElement(document.getElementById("model-token-inspector"), true);
    showElement(document.getElementById("model-step-through"), true);

    if (data.exceeds_limit) {
      showLongInputWarning(data);
    }

    renderTokenInspector();
    renderStepThroughView();
    return data;
  } catch (err) {
    errEl.textContent = `Tokenization error: ${err.message}`;
    showElement(errEl, true);
    return null;
  }
}

function showLongInputWarning(tokData) {
  const warnEl = document.getElementById("model-long-warning");
  document.getElementById("model-long-warning-text").textContent =
    `This input produced ${tokData.total_tokens} tokens, exceeding ${tokData.model_name}'s ` +
    `${tokData.model_max_length}-token limit. No tokens have been dropped. ` +
    `Choose overlapping chunks to analyze the full text (attention does not cross chunk boundaries), ` +
    `or explicitly truncate to the first ${tokData.model_max_length} tokens.`;

  const chunks = tokData.recommended_chunks || [];
  document.getElementById("model-chunk-preview-summary").textContent =
    chunks.length
      ? `Planned overlapping chunks (${chunks.length}): ` +
        chunks
          .map((c) => `Chunk ${c.chunk_index + 1} [tokens ${c.content_start + 1}..${c.content_end}]`)
          .join(" · ")
      : "";
  showElement(warnEl, true);
}

async function analyzeModelSentence(longMode = "error") {
  const text = document.getElementById("model-text-input").value;
  const overlap = Number(document.getElementById("chunk-overlap-select").value);
  const errEl = document.getElementById("model-error");
  const longWarn = document.getElementById("model-long-warning");
  const emptyEl = document.getElementById("model-empty");
  const loadingEl = document.getElementById("model-loading");
  const resultsEl = document.getElementById("model-results");
  const btn = document.getElementById("model-analyze-btn");

  showElement(errEl, false);
  if (longMode === "error") showElement(longWarn, false);

  if (!text.trim()) {
    errEl.textContent = "Please enter a sentence or paragraph first (or pick an example above).";
    showElement(errEl, true);
    showElement(resultsEl, false);
    showElement(emptyEl, true);
    return;
  }

  btn.disabled = true;
  showElement(emptyEl, false);
  showElement(loadingEl, true);

  try {
    const resp = await fetch("/api/model/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, long_mode: longMode, chunk_overlap: overlap }),
    });
    const data = await resp.json();
    showElement(loadingEl, false);
    btn.disabled = false;

    if (!resp.ok) {
      if (data.error_type === "exceeds_max_length" && data.tokenization) {
        state.tokenizationData = data.tokenization;
        state.modelData = null;
        state.tokenPage = 0;
        state.selectedToken = 1;
        state.stepCount = Math.min(1, data.tokenization.tokens.length);

        const tokPill = document.getElementById("model-tok-counter");
        tokPill.textContent = `${data.tokenization.total_tokens} / ${data.tokenization.model_max_length} tokens`;
        tokPill.classList.add("is-warn");

        showElement(resultsEl, false);
        showElement(document.getElementById("model-token-inspector"), true);
        showElement(document.getElementById("model-step-through"), true);
        showLongInputWarning(data.tokenization);
        renderTokenInspector();
        renderStepThroughView();
        return;
      }

      errEl.textContent = data.error || "Failed to analyze sentence.";
      showElement(errEl, true);
      if (!state.modelData) showElement(emptyEl, true);
      return;
    }

    showElement(longWarn, false);
    state.modelData = data;
    state.tokenizationData = null;
    state.activeChunkIndex = 0;
    state.selectedLayer = 0;
    state.selectedHead = 0;
    state.tokenPage = 0;
    state.matrixRowStart = 0;
    state.matrixColStart = 0;

    const firstChunk = data.chunks[0];
    state.selectedToken = firstChunk.initial_focus_index;
    state.stepCount = Math.min(1, firstChunk.tokens.length);
    stopStepPlayback();

    const tokPill = document.getElementById("model-tok-counter");
    tokPill.textContent = `${data.total_input_tokens} / ${data.model_max_length} tokens`;
    tokPill.classList.toggle("is-warn", data.exceeds_limit);

    updateModelStatusPill(true, data.model_name);
    showElement(document.getElementById("model-token-inspector"), true);
    showElement(document.getElementById("model-step-through"), true);
    showElement(resultsEl, true);

    renderChunkBar();
    renderTokenInspector();
    renderStepThroughView();
    populateModelSelectors();
    await renderModelView();
  } catch (err) {
    showElement(loadingEl, false);
    btn.disabled = false;
    errEl.textContent = `Network or server error: ${err.message}`;
    showElement(errEl, true);
  }
}

function renderChunkBar() {
  const data = state.modelData;
  const chunkBar = document.getElementById("chunk-bar");
  const truncBox = document.getElementById("truncation-notice");

  if (data && data.truncation_warning) {
    document.getElementById("truncation-notice-text").textContent = data.truncation_warning;
    showElement(truncBox, true);
  } else {
    showElement(truncBox, false);
  }

  if (!data || !data.chunks || data.chunks.length <= 1) {
    showElement(chunkBar, false);
    return;
  }

  showElement(chunkBar, true);
  document.getElementById("chunk-banner-text").textContent = data.chunk_note;
  const tabsEl = document.getElementById("chunk-tabs");
  tabsEl.innerHTML = data.chunks
    .map((ch, idx) => {
      const active = idx === state.activeChunkIndex ? "is-active" : "";
      const overlapTxt = ch.overlap_tokens > 0 ? ` · ${ch.overlap_tokens} overlap` : "";
      return `
        <button type="button" class="preset-chip ${active}" data-chunk-idx="${idx}">
          Chunk ${idx + 1}: tokens ${ch.content_start + 1}–${ch.content_end} (${ch.token_count} total${overlapTxt})
        </button>
      `;
    })
    .join("");

  tabsEl.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.activeChunkIndex = Number(btn.dataset.chunkIdx);
      const ch = getActiveChunkMeta();
      state.tokenPage = 0;
      state.matrixRowStart = 0;
      state.matrixColStart = 0;
      state.selectedToken = ch.initial_focus_index;
      state.stepCount = Math.min(1, ch.tokens.length);
      stopStepPlayback();
      renderChunkBar();
      renderTokenInspector();
      renderStepThroughView();
      populateModelSelectors();
      await renderModelView();
    });
  });
}

function renderTokenInspector() {
  const tokens = getActiveTokens();
  if (!tokens.length) return;

  const sourceText = state.modelData ? state.modelData.input_text : state.tokenizationData.input_text;
  const sentences = state.modelData ? state.modelData.sentences : state.tokenizationData.sentences;
  const activeTok = tokens[state.selectedToken] || null;
  const chunkMeta = getActiveChunkMeta();

  document.getElementById("model-highlighted-text").innerHTML = renderHighlightedTextHtml(
    sourceText,
    sentences,
    activeTok,
    chunkMeta
  );

  const readout = document.getElementById("selected-token-readout");
  if (activeTok) {
    const sentPart = activeTok.sentence_index ? ` · S${activeTok.sentence_index}` : "";
    readout.textContent = `Selected: #${activeTok.index} '${activeTok.token}' (ID ${activeTok.token_id}${sentPart})`;
  } else {
    readout.textContent = "Selected: none";
  }

  // Pagination for long token lists
  const totalPages = Math.max(1, Math.ceil(tokens.length / TOKEN_PAGE_SIZE));
  state.tokenPage = Math.max(0, Math.min(state.tokenPage, totalPages - 1));
  const start = state.tokenPage * TOKEN_PAGE_SIZE;
  const end = Math.min(tokens.length, start + TOKEN_PAGE_SIZE);
  const pageTokens = tokens.slice(start, end);

  document.getElementById("token-page-info").textContent =
    `Showing tokens ${start + 1}–${end} of ${tokens.length}` +
    (totalPages > 1 ? ` (Page ${state.tokenPage + 1} of ${totalPages})` : "");

  const pagerControls = document.getElementById("token-pager-controls");
  showElement(pagerControls, totalPages > 1);
  document.getElementById("tok-prev-page").disabled = state.tokenPage === 0;
  document.getElementById("tok-next-page").disabled = state.tokenPage >= totalPages - 1;

  const strip = document.getElementById("token-strip");
  strip.innerHTML = pageTokens
    .map((t) => {
      const sel = t.index === state.selectedToken ? "is-selected" : "";
      return `
        <button
          type="button"
          class="token-pill token-pill--${escapeHtml(t.kind)} ${sel}"
          data-token-idx="${t.index}"
          title="Index #${t.index} · ID: ${t.token_id} · Type: ${t.kind}"
        >
          <span class="token-idx">#${t.index}</span>
          <span>${escapeHtml(t.token)}</span>
          <span class="token-id-tag">${t.token_id}</span>
        </button>
      `;
    })
    .join("");

  strip.querySelectorAll(".token-pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await selectModelToken(Number(btn.dataset.tokenIdx));
    });
  });
}

async function selectModelToken(tokenIdx) {
  const tokens = getActiveTokens();
  if (!tokens.length) return;
  state.selectedToken = Math.max(0, Math.min(tokenIdx, tokens.length - 1));
  state.tokenPage = Math.floor(state.selectedToken / TOKEN_PAGE_SIZE);
  state.focusTablePage = 0;

  // If matrix is windowed, center row window on the selected query token
  if (tokens.length > MATRIX_WINDOW_SIZE) {
    state.matrixRowStart = Math.floor(state.selectedToken / MATRIX_WINDOW_SIZE) * MATRIX_WINDOW_SIZE;
  }

  const focusSel = document.getElementById("focus-token-select");
  if (focusSel && focusSel.options.length) {
    focusSel.value = String(state.selectedToken);
  }
  renderTokenInspector();
  if (state.modelData) {
    await renderModelView();
  }
}

/* Step-Through Learning View (Separate from actual parallel computation) */
function renderStepThroughView() {
  const tokens = getActiveTokens();
  const total = tokens.length;
  if (!total) return;

  state.stepCount = Math.max(0, Math.min(state.stepCount, total));
  document.getElementById("step-progress-label").textContent = `Revealed ${state.stepCount} of ${total} tokens`;

  // Show a compact window around the latest revealed token if > 48 tokens
  const visibleEnd = state.stepCount;
  const visibleStart = Math.max(0, visibleEnd - 48);
  const revealed = tokens.slice(visibleStart, visibleEnd);

  const strip = document.getElementById("step-reveal-strip");
  strip.innerHTML = revealed.length
    ? (visibleStart > 0 ? `<span class="meta-chip">... ${visibleStart} earlier tokens</span>` : "") +
      revealed
        .map((t, i) => {
          const isLatest = visibleStart + i === state.stepCount - 1 ? "is-step-active" : "";
          return `
            <button type="button" class="token-pill token-pill--${escapeHtml(t.kind)} ${isLatest}" data-step-tok="${t.index}">
              <span class="token-idx">#${t.index}</span>
              <span>${escapeHtml(t.token)}</span>
              <span class="token-id-tag">${t.token_id}</span>
            </button>
          `;
        })
        .join("")
    : `<span class="field-hint">Click <strong>Next</strong> or <strong>Play</strong> to step through tokens in order.</span>`;

  strip.querySelectorAll(".token-pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await selectModelToken(Number(btn.dataset.stepTok));
    });
  });

  const detail = document.getElementById("step-current-detail");
  if (state.stepCount > 0) {
    const cur = tokens[state.stepCount - 1];
    detail.innerHTML =
      `<strong>Current revealed token:</strong> <code>${escapeHtml(cur.token)}</code> ` +
      `(index <code>#${cur.index}</code>, vocab ID <code>${cur.token_id}</code>, type <code>${escapeHtml(cur.kind)}</code>` +
      `${cur.sentence_index ? `, sentence <code>S${cur.sentence_index}</code>` : ""}). ` +
      `<span class="field-hint" style="display:inline;">Remember: this step-by-step reveal is a visual aid—the real model encodes all ${total} tokens simultaneously.</span>`;
  } else {
    detail.innerHTML = `Reset to 0 tokens. Click <strong>Next</strong> to reveal token #0 (<code>[CLS]</code>).`;
  }
}

function populateModelSelectors() {
  const data = state.modelData;
  const chunk = getActiveChunkMeta();
  if (!data || !chunk) return;

  const layerSel = document.getElementById("layer-select");
  const headSel = document.getElementById("head-select");
  const tokSel = document.getElementById("focus-token-select");

  layerSel.innerHTML = Array.from({ length: chunk.num_layers }, (_, i) =>
    `<option value="${i}">Layer ${i + 1} of ${chunk.num_layers}</option>`
  ).join("");
  layerSel.value = String(state.selectedLayer);

  headSel.innerHTML = Array.from({ length: chunk.num_heads }, (_, i) =>
    `<option value="${i}">Head ${i + 1} of ${chunk.num_heads}</option>`
  ).join("");
  headSel.value = String(state.selectedHead);

  tokSel.innerHTML = chunk.tokens
    .map((t) => `<option value="${t.index}">${escapeHtml(t.axis_label)} (ID ${t.token_id} · ${escapeHtml(t.kind)})</option>`)
    .join("");
  tokSel.value = String(state.selectedToken);

  document.getElementById("model-meta-chips").innerHTML = `
    <span class="meta-chip">${escapeHtml(data.model_name)}</span>
    <span class="meta-chip">CPU</span>
    <span class="meta-chip">${chunk.token_count} tokens in view</span>
    <span class="meta-chip">${chunk.num_layers} layers &times; ${chunk.num_heads} heads</span>
  `;
}

function renderArchitectureDiagram(numLayers, selectedLayer) {
  const layersHtml = Array.from({ length: numLayers }, (_, i) => {
    const activeClass = i === selectedLayer ? "is-selected" : "";
    return `<button type="button" class="arch-layer-btn ${activeClass}" data-layer="${i}">Layer ${i + 1}</button>`;
  }).join("");

  const container = document.getElementById("architecture-diagram");
  container.innerHTML = `
    <div class="arch-stage">1. Text</div>
    <span class="arch-arrow">&rarr;</span>
    <div class="arch-stage">2. WordPiece Tokens</div>
    <span class="arch-arrow">&rarr;</span>
    <div class="arch-stage">3. Embeddings</div>
    <span class="arch-arrow">&rarr;</span>
    <div class="arch-layers-group" aria-label="Transformer Layers">${layersHtml}</div>
    <span class="arch-arrow">&rarr;</span>
    <div class="arch-stage">5. Output Logits</div>
  `;

  container.querySelectorAll(".arch-layer-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.selectedLayer = Number(btn.dataset.layer);
      document.getElementById("layer-select").value = String(state.selectedLayer);
      await renderModelView();
    });
  });
}

async function resolveCurrentViewData() {
  const data = state.modelData;
  const chunk = getActiveChunkMeta();
  if (!data || !chunk) return null;

  const seqLen = chunk.token_count;
  const allLabels = chunk.tokens.map((t) => t.axis_label);

  // Instant fast-path for the initial Layer 1 / Head 1 window returned by /api/model/analyze
  if (
    state.selectedLayer === 0 &&
    state.selectedHead === 0 &&
    state.matrixRowStart === 0 &&
    state.matrixColStart === 0 &&
    state.selectedToken === chunk.initial_focus_index &&
    chunk.initial_matrix_window &&
    chunk.initial_focus_weights
  ) {
    const winR = chunk.initial_matrix_window.length;
    const winC = winR ? chunk.initial_matrix_window[0].length : 0;
    return {
      queryWeights: chunk.initial_focus_weights,
      matrixWindow: chunk.initial_matrix_window,
      rowStart: 0,
      rowEnd: winR,
      colStart: 0,
      colEnd: winC,
      rowLabels: allLabels.slice(0, winR),
      colLabels: allLabels.slice(0, winC),
      allLabels,
      seqLen,
    };
  }

  // Fast client-side slice when full tensor was returned inline (seqLen <= 40)
  if (chunk.attentions_inline && chunk.attentions) {
    const mat = chunk.attentions[state.selectedLayer][state.selectedHead];
    const rowEnd = Math.min(seqLen, state.matrixRowStart + MATRIX_WINDOW_SIZE);
    const colEnd = Math.min(seqLen, state.matrixColStart + MATRIX_WINDOW_SIZE);
    const matrixWindow = mat
      .slice(state.matrixRowStart, rowEnd)
      .map((row) => row.slice(state.matrixColStart, colEnd));

    return {
      queryWeights: mat[state.selectedToken],
      matrixWindow,
      rowStart: state.matrixRowStart,
      rowEnd,
      colStart: state.matrixColStart,
      colEnd,
      rowLabels: allLabels.slice(state.matrixRowStart, rowEnd),
      colLabels: allLabels.slice(state.matrixColStart, colEnd),
      allLabels,
      seqLen,
    };
  }

  // On-demand RAM slice for longer sequences (up to 512 tokens)
  const resp = await fetch("/api/model/slice", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      analysis_id: data.analysis_id,
      chunk_index: state.activeChunkIndex,
      layer: state.selectedLayer,
      head: state.selectedHead,
      query_index: state.selectedToken,
      row_start: state.matrixRowStart,
      row_limit: MATRIX_WINDOW_SIZE,
      col_start: state.matrixColStart,
      col_limit: MATRIX_WINDOW_SIZE,
    }),
  });
  const slice = await resp.json();
  if (!resp.ok) {
    throw new Error(slice.error || "Unable to fetch attention slice.");
  }
  return {
    queryWeights: slice.query_weights,
    matrixWindow: slice.matrix_window,
    rowStart: slice.row_start,
    rowEnd: slice.row_end,
    colStart: slice.col_start,
    colEnd: slice.col_end,
    rowLabels: slice.row_labels,
    colLabels: slice.col_labels,
    allLabels,
    seqLen,
  };
}

function renderFocusTable() {
  const pairedDesc = state.lastFocusPairs || [];
  const totalFocusPages = Math.max(1, Math.ceil(pairedDesc.length / FOCUS_TABLE_PAGE_SIZE));
  state.focusTablePage = Math.max(0, Math.min(state.focusTablePage, totalFocusPages - 1));
  const ftStart = state.focusTablePage * FOCUS_TABLE_PAGE_SIZE;
  const ftEnd = Math.min(pairedDesc.length, ftStart + FOCUS_TABLE_PAGE_SIZE);
  const focusSliceRows = pairedDesc.slice(ftStart, ftEnd);

  document.getElementById("focus-table-info").textContent =
    totalFocusPages > 1
      ? `Sorted targets ${ftStart + 1}–${ftEnd} of ${pairedDesc.length} (Page ${state.focusTablePage + 1}/${totalFocusPages})`
      : `All ${pairedDesc.length} attention targets sorted by weight`;

  const ftPager = document.getElementById("focus-table-pager");
  showElement(ftPager, totalFocusPages > 1);
  document.getElementById("focus-table-prev").disabled = state.focusTablePage === 0;
  document.getElementById("focus-table-next").disabled = state.focusTablePage >= totalFocusPages - 1;

  document.getElementById("model-focus-table").innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Receiving Token</th>
          <th>Weight</th>
          <th>Share</th>
        </tr>
      </thead>
      <tbody>
        ${focusSliceRows
          .map(
            (item) => `
            <tr>
              <td>${escapeHtml(item.label)}</td>
              <td class="num">${item.weight.toFixed(4)}</td>
              <td class="num">${(item.weight * 100).toFixed(1)}%</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

async function renderModelView() {
  const data = state.modelData;
  const chunk = getActiveChunkMeta();
  if (!data || !chunk) return;

  const mySeq = ++state.renderSeq;
  renderArchitectureDiagram(chunk.num_layers, state.selectedLayer);
  renderMaskPredictions(chunk.mask_prediction);

  let view;
  try {
    view = await resolveCurrentViewData();
  } catch (err) {
    const errEl = document.getElementById("model-error");
    errEl.textContent = err.message;
    showElement(errEl, true);
    return;
  }
  if (!view || mySeq !== state.renderSeq) return;

  // Matrix window controls (shown whenever seqLen > 32)
  const winBar = document.getElementById("matrix-window-bar");
  const isWindowed = view.seqLen > MATRIX_WINDOW_SIZE;
  showElement(winBar, isWindowed);
  if (isWindowed) {
    document.getElementById("matrix-window-info").textContent =
      `Matrix Window: Queries #${view.rowStart}–${view.rowEnd - 1} × Keys #${view.colStart}–${view.colEnd - 1} (of ${view.seqLen})`;
    document.getElementById("mat-row-prev").disabled = view.rowStart === 0;
    document.getElementById("mat-row-next").disabled = view.rowEnd >= view.seqLen;
    document.getElementById("mat-col-prev").disabled = view.colStart === 0;
    document.getElementById("mat-col-next").disabled = view.colEnd >= view.seqLen;
  }

  // Heatmap trace using lazy hovertemplate (avoids building 1,024 HTML strings per update)
  const nR = view.rowLabels.length;
  const nC = view.colLabels.length;
  const showText = nR <= 14 && nC <= 14;
  const textGrid = showText ? view.matrixWindow.map((row) => row.map((v) => v.toFixed(2))) : null;

  const heatmapTrace = {
    z: view.matrixWindow,
    x: view.colLabels,
    y: view.rowLabels,
    type: "heatmap",
    colorscale: DAYLIGHT_SKY_SCALE,
    zmin: 0,
    zmax: 1,
    text: textGrid,
    texttemplate: showText ? "%{text}" : null,
    textfont: { color: "#0F172A", size: 11 },
    hovertemplate:
      "<b>Giving attention (Query):</b> %{y}<br>" +
      "<b>Receiving attention (Key):</b> %{x}<br>" +
      "<b>Attention weight:</b> %{z:.4f}<extra></extra>",
    xgap: 2,
    ygap: 2,
    colorbar: {
      title: { text: "Weight", side: "right", font: { color: "#0F172A" } },
      tickfont: { color: "#475569" },
      tickformat: ".2f",
      thickness: 12,
      outlinecolor: "#CBD5E1",
      outlinewidth: 1,
    },
  };

  const heatmapLayout = {
    title: {
      text: `Layer ${state.selectedLayer + 1} · Head ${state.selectedHead + 1} Attention Heatmap`,
      font: { size: 14, color: "#0F172A" },
      x: 0.02,
    },
    height: Math.max(380, Math.min(540, 175 + nR * 18)),
    margin: { l: 108, r: 24, t: 46, b: 88 },
    paper_bgcolor: "#FFFFFF",
    plot_bgcolor: "#F8FAFC",
    font: { family: "Inter, Segoe UI, system-ui, sans-serif", color: "#0F172A", size: 12 },
    xaxis: {
      title: { text: "Token Receiving Attention (Key)", standoff: 12, font: { color: "#475569" } },
      tickangle: nC > 6 ? -35 : 0,
      tickfont: { size: 11, color: "#475569" },
      gridcolor: "#E2E8F0",
    },
    yaxis: {
      title: { text: "Token Giving Attention (Query)", standoff: 10, font: { color: "#475569" } },
      autorange: "reversed",
      tickfont: { size: 11, color: "#475569" },
      gridcolor: "#E2E8F0",
    },
  };

  Plotly.react("model-heatmap", [heatmapTrace], heatmapLayout, {
    responsive: true,
    displayModeBar: false,
  });

  // Single-Query Token Focus chart + sorted table
  const focusLabel = view.allLabels[state.selectedToken];
  const focusWeights = view.queryWeights;
  const pairedDesc = view.allLabels
    .map((lbl, idx) => ({ label: lbl, weight: focusWeights[idx], index: idx }))
    .sort((a, b) => b.weight - a.weight);
  state.lastFocusPairs = pairedDesc;

  const chartSlice = pairedDesc.slice(0, 18).reverse();
  const maxW = Math.max(...focusWeights, 0.1);

  const focusTrace = {
    x: chartSlice.map((p) => p.weight),
    y: chartSlice.map((p) => p.label),
    type: "bar",
    orientation: "h",
    marker: {
      color: chartSlice.map((p) => p.weight),
      colorscale: [[0.0, "#BAE6FD"], [0.5, "#38BDF8"], [1.0, "#4F46E5"]],
      cmin: 0,
      cmax: maxW,
      line: { color: "#4F46E5", width: 0.8 },
    },
    text: chartSlice.map((p) => `${p.weight.toFixed(4)} (${(p.weight * 100).toFixed(1)}%)`),
    textposition: "outside",
    textfont: { color: "#0F172A", size: 11 },
    hovertemplate: `<b>From:</b> ${escapeHtml(focusLabel)}<br><b>To:</b> %{y}<br><b>Weight:</b> %{x:.4f}<extra></extra>`,
  };

  const focusLayout = {
    title: {
      text: `Where '${focusLabel}' Directs Attention`,
      font: { size: 14, color: "#0F172A" },
      x: 0.02,
    },
    height: Math.max(270, Math.min(540, 95 + chartSlice.length * 25)),
    margin: { l: 124, r: 64, t: 44, b: 42 },
    paper_bgcolor: "#FFFFFF",
    plot_bgcolor: "#F8FAFC",
    font: { family: "Inter, Segoe UI, system-ui, sans-serif", color: "#0F172A", size: 12 },
    xaxis: {
      title: { text: "Attention Weight", font: { color: "#475569" } },
      range: [0, Math.min(1.22, maxW * 1.32)],
      gridcolor: "#E2E8F0",
      tickfont: { color: "#475569" },
      tickformat: ".2f",
    },
    yaxis: { automargin: false, tickfont: { color: "#0F172A" } },
  };

  Plotly.react("model-focus-chart", [focusTrace], focusLayout, {
    responsive: true,
    displayModeBar: false,
  });

  renderFocusTable();
}

function renderMaskPredictions(maskInfo) {
  const expEl = document.getElementById("mask-explanation");
  const bodyEl = document.getElementById("mask-predictions-body");
  expEl.textContent = maskInfo.explanation || "";

  if (maskInfo.status !== "available" || !maskInfo.predictions.length) {
    bodyEl.innerHTML = `<p class="field-hint">No single <code>[MASK]</code> prediction table for this view.</p>`;
    return;
  }

  const topProb = maskInfo.predictions[0].probability || 1;
  bodyEl.innerHTML = `
    <div class="pred-list">
      ${maskInfo.predictions
        .map((pred) => {
          const widthPct = Math.max(4, Math.round((pred.probability / topProb) * 100));
          return `
            <div class="pred-row">
              <strong>#${pred.rank}</strong>
              <code>${escapeHtml(pred.display_word)}</code>
              <div class="pred-bar-track"><div class="pred-bar-fill" style="width:${widthPct}%"></div></div>
              <span class="num">${pred.percent.toFixed(2)}%</span>
            </div>`;
        })
        .join("")}
    </div>
  `;
}

function updateModelStatusPill(loaded, modelName) {
  const pill = document.getElementById("model-status-pill");
  const text = loaded
    ? `Model Ready · ${modelName} (cached)`
    : `Model · ${modelName} (loads on Analyze)`;
  pill.innerHTML = `<span class="badge-dot" aria-hidden="true"></span>${escapeHtml(text)}`;
  pill.classList.toggle("status-badge--mint", loaded);
  pill.classList.toggle("status-badge--neutral", !loaded);
}

/* ==================== BOOTSTRAP ==================== */
async function bootstrap() {
  initTabs();

  const resp = await fetch("/api/health");
  const meta = await resp.json();
  state.limits = meta.limits;
  updateModelStatusPill(meta.model.loaded_in_memory, meta.model.model_name);

  // Mode 1 presets
  const presetBox = document.getElementById("sandbox-presets");
  presetBox.innerHTML = meta.sandbox_presets
    .map(
      (p) =>
        `<button type="button" class="preset-chip" data-tokens="${escapeHtml(p.tokens.join(" "))}">${escapeHtml(p.label)}</button>`
    )
    .join("");
  presetBox.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("sandbox-tokens-input").value = btn.dataset.tokens;
      runSandbox();
    });
  });

  // Mode 2 example sentences
  const exBox = document.getElementById("model-examples");
  const exNote = document.getElementById("model-example-note");
  exBox.innerHTML = meta.model_examples
    .map(
      (ex) =>
        `<button type="button" class="preset-chip" data-text="${escapeHtml(ex.text)}" data-note="${escapeHtml(ex.note)}">${escapeHtml(ex.label)}</button>`
    )
    .join("");
  exBox.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("model-text-input").value = btn.dataset.text;
      exNote.textContent = btn.dataset.note;
      updateCharCounter();
      analyzeModelSentence("error");
    });
  });

  // Mode 1 events
  document.getElementById("sandbox-run-btn").addEventListener("click", runSandbox);
  document.getElementById("sandbox-tokens-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSandbox();
  });
  document.getElementById("sharpness-slider").addEventListener("input", (e) => {
    document.getElementById("sharpness-value").textContent = formatSharpnessLabel(e.target.value);
    clearTimeout(state.sandboxTimer);
    state.sandboxTimer = setTimeout(runSandbox, 60);
  });
  document.getElementById("sandbox-tokenize-btn").addEventListener("click", tokenizeForSandboxBridge);
  document.getElementById("sandbox-apply-slice-btn").addEventListener("click", applySandboxBridgeSlice);

  // Mode 2 events
  document.getElementById("model-text-input").addEventListener("input", updateCharCounter);
  document.getElementById("model-tokenize-btn").addEventListener("click", previewTokenization);
  document.getElementById("model-analyze-btn").addEventListener("click", () => analyzeModelSentence("error"));
  document.getElementById("btn-run-chunks").addEventListener("click", () => analyzeModelSentence("chunks"));
  document.getElementById("btn-run-truncate").addEventListener("click", () => analyzeModelSentence("truncate"));

  document.getElementById("layer-select").addEventListener("change", async (e) => {
    state.selectedLayer = Number(e.target.value);
    await renderModelView();
  });
  document.getElementById("head-select").addEventListener("change", async (e) => {
    state.selectedHead = Number(e.target.value);
    await renderModelView();
  });
  document.getElementById("focus-token-select").addEventListener("change", async (e) => {
    await selectModelToken(Number(e.target.value));
  });

  // Token strip pagination
  document.getElementById("tok-prev-page").addEventListener("click", () => {
    state.tokenPage = Math.max(0, state.tokenPage - 1);
    renderTokenInspector();
  });
  document.getElementById("tok-next-page").addEventListener("click", () => {
    state.tokenPage += 1;
    renderTokenInspector();
  });

  // Focus table pagination (pure client slice, no Plotly redraw needed)
  document.getElementById("focus-table-prev").addEventListener("click", () => {
    state.focusTablePage = Math.max(0, state.focusTablePage - 1);
    renderFocusTable();
  });
  document.getElementById("focus-table-next").addEventListener("click", () => {
    state.focusTablePage += 1;
    renderFocusTable();
  });

  // Matrix window pagination
  document.getElementById("mat-row-prev").addEventListener("click", async () => {
    state.matrixRowStart = Math.max(0, state.matrixRowStart - MATRIX_WINDOW_SIZE);
    await renderModelView();
  });
  document.getElementById("mat-row-next").addEventListener("click", async () => {
    state.matrixRowStart += MATRIX_WINDOW_SIZE;
    await renderModelView();
  });
  document.getElementById("mat-col-prev").addEventListener("click", async () => {
    state.matrixColStart = Math.max(0, state.matrixColStart - MATRIX_WINDOW_SIZE);
    await renderModelView();
  });
  document.getElementById("mat-col-next").addEventListener("click", async () => {
    state.matrixColStart += MATRIX_WINDOW_SIZE;
    await renderModelView();
  });

  // Step-through learning view controls
  document.getElementById("step-reset-btn").addEventListener("click", () => {
    stopStepPlayback();
    state.stepCount = 0;
    renderStepThroughView();
  });
  document.getElementById("step-prev-btn").addEventListener("click", async () => {
    stopStepPlayback();
    state.stepCount = Math.max(0, state.stepCount - 1);
    renderStepThroughView();
    if (state.stepCount > 0) await selectModelToken(state.stepCount - 1);
  });
  document.getElementById("step-next-btn").addEventListener("click", async () => {
    stopStepPlayback();
    const total = getActiveTokens().length;
    state.stepCount = Math.min(total, state.stepCount + 1);
    renderStepThroughView();
    if (state.stepCount > 0) await selectModelToken(state.stepCount - 1);
  });
  document.getElementById("step-all-btn").addEventListener("click", () => {
    stopStepPlayback();
    state.stepCount = getActiveTokens().length;
    renderStepThroughView();
  });
  document.getElementById("step-play-btn").addEventListener("click", () => {
    if (state.stepTimer) {
      stopStepPlayback();
      return;
    }
    const total = getActiveTokens().length;
    if (state.stepCount >= total) state.stepCount = 0;
    document.getElementById("step-play-btn").textContent = "Pause";
    state.stepTimer = setInterval(async () => {
      const len = getActiveTokens().length;
      if (state.stepCount >= len) {
        stopStepPlayback();
        return;
      }
      state.stepCount += 1;
      renderStepThroughView();
      await selectModelToken(state.stepCount - 1);
    }, 550);
  });

  updateCharCounter();
  showElement(document.getElementById("model-empty"), true);
  await runSandbox();
}

window.addEventListener("DOMContentLoaded", bootstrap);

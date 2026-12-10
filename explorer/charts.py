"""Plotly figure builders styled for the Daylight Sky & Indigo white theme."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go


DAYLIGHT_SKY_SCALE = [
    [0.0, "#F8FAFC"],
    [0.35, "#E0F2FE"],
    [0.7, "#7DD3FC"],
    [1.0, "#38BDF8"],
]

DAYLIGHT_MINT_SCALE = [
    [0.0, "#F8FAFC"],
    [0.35, "#CCFBF1"],
    [0.7, "#5EEAD4"],
    [1.0, "#2DD4BF"],
]


def build_attention_heatmap_figure(
    labels: list[str],
    weights: list[list[float]],
    title: str,
    colorscale: str | list[list[Any]] = "sky",
    height: int = 390,
    x_labels: list[str] | None = None,
    y_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Build a crisp light-themed Plotly heatmap with rows=query (giving) and cols=key (receiving)."""
    row_labels = y_labels if y_labels is not None else labels
    col_labels = x_labels if x_labels is not None else labels

    if colorscale in ("sky", "cyan", "Blues"):
        resolved_scale: Any = DAYLIGHT_SKY_SCALE
    elif colorscale in ("mint", "violet", "Teal"):
        resolved_scale = DAYLIGHT_MINT_SCALE
    else:
        resolved_scale = colorscale

    n_rows = len(row_labels)
    n_cols = len(col_labels)
    show_cell_text = n_rows <= 14 and n_cols <= 14

    hover_text = []
    text_grid = []
    for i, q_tok in enumerate(row_labels):
        hover_row = []
        text_row = []
        for j, k_tok in enumerate(col_labels):
            val = float(weights[i][j])
            hover_row.append(
                f"<b>Giving attention (Query):</b> {q_tok}<br>"
                f"<b>Receiving attention (Key):</b> {k_tok}<br>"
                f"<b>Attention weight:</b> {val:.4f} ({val * 100:.1f}%)"
            )
            text_row.append(f"{val:.2f}" if show_cell_text else "")
        hover_text.append(hover_row)
        text_grid.append(text_row)

    heatmap_kwargs: dict[str, Any] = {
        "z": weights,
        "x": col_labels,
        "y": row_labels,
        "type": "heatmap",
        "colorscale": resolved_scale,
        "zmin": 0.0,
        "zmax": 1.0,
        "text": text_grid if show_cell_text else None,
        "texttemplate": "%{text}" if show_cell_text else None,
        "textfont": {"color": "#0F172A", "size": 11},
        "hovertext": hover_text,
        "hoverinfo": "text",
        "colorbar": {
            "title": {"text": "Weight", "side": "right", "font": {"color": "#0F172A"}},
            "tickfont": {"color": "#475569"},
            "tickformat": ".2f",
            "thickness": 12,
            "outlinecolor": "#CBD5E1",
            "outlinewidth": 1,
        },
        "xgap": 2,
        "ygap": 2,
    }

    fig = go.Figure(data=[go.Heatmap(**heatmap_kwargs)])
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": "#0F172A"}, "x": 0.02},
        height=height,
        margin={"l": 100, "r": 24, "t": 46, "b": 88},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font={"family": "Inter, Segoe UI, system-ui, sans-serif", "color": "#0F172A", "size": 12},
        xaxis={
            "title": {"text": "Token Receiving Attention (Key)", "standoff": 12, "font": {"color": "#475569"}},
            "side": "bottom",
            "tickangle": -35 if n_cols > 6 else 0,
            "tickfont": {"size": 11, "color": "#475569"},
            "gridcolor": "#E2E8F0",
        },
        yaxis={
            "title": {"text": "Token Giving Attention (Query)", "standoff": 10, "font": {"color": "#475569"}},
            "autorange": "reversed",
            "tickfont": {"size": 11, "color": "#475569"},
            "gridcolor": "#E2E8F0",
        },
    )
    return fig.to_plotly_json()


def build_token_focus_bar_figure(
    source_label: str,
    target_labels: list[str],
    weights: list[float],
) -> dict[str, Any]:
    """Build a light-themed horizontal Plotly bar chart for one token's attention distribution."""
    paired = sorted(
        zip(target_labels, weights),
        key=lambda item: item[1],
        reverse=False,
    )
    if len(paired) > 20:
        paired = paired[-20:]

    sorted_labels = [item[0] for item in paired]
    sorted_weights = [float(item[1]) for item in paired]
    max_w = max(sorted_weights) if sorted_weights else 0.5

    fig = go.Figure(
        data=[
            go.Bar(
                x=sorted_weights,
                y=sorted_labels,
                orientation="h",
                marker={
                    "color": sorted_weights,
                    "colorscale": [[0.0, "#BAE6FD"], [0.5, "#38BDF8"], [1.0, "#4F46E5"]],
                    "cmin": 0.0,
                    "cmax": max_w if max_w > 0 else 1.0,
                    "line": {"color": "#4F46E5", "width": 0.8},
                },
                text=[f"{w:.4f} ({w * 100:.1f}%)" for w in sorted_weights],
                textposition="outside",
                textfont={"color": "#0F172A", "size": 11},
                hovertemplate=(
                    f"<b>From:</b> {source_label}<br>"
                    "<b>To:</b> %{y}<br>"
                    "<b>Weight:</b> %{x:.4f}<extra></extra>"
                ),
            )
        ]
    )
    height = max(270, min(560, 90 + 26 * len(sorted_labels)))
    x_max = max(0.25, min(1.22, max_w * 1.32))
    fig.update_layout(
        title={
            "text": f"Where '{source_label}' Directs Attention",
            "font": {"size": 14, "color": "#0F172A"},
            "x": 0.02,
        },
        height=height,
        margin={"l": 124, "r": 64, "t": 44, "b": 42},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font={"family": "Inter, Segoe UI, system-ui, sans-serif", "color": "#0F172A", "size": 12},
        xaxis={
            "title": {"text": "Attention Weight", "font": {"color": "#475569"}},
            "range": [0, x_max],
            "gridcolor": "#E2E8F0",
            "tickfont": {"color": "#475569"},
            "tickformat": ".2f",
        },
        yaxis={
            "automargin": False,
            "tickfont": {"color": "#0F172A"},
        },
    )
    return fig.to_plotly_json()

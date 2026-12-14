"""Plotly figures used by the Streamlit app.

Conventions (dataviz method): one hue for a single series, emphasis (accent vs
neutral grey) for "which one is predicted", markets in validated slots 1-2,
sequential blue for heatmaps, hairline solid grid, hover on every mark, a
legend whenever two series are shown.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from src.visualization.theme import (
    BLUE_RAMP,
    BRAND_ACCENT,
    GRID,
    MARKET_COLORS,
    MARKET_NAMES,
    NEUTRAL_MARK,
    SHORT_LABELS,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"


def _layout(fig: go.Figure, height: int = 320, **kw) -> go.Figure:
    margin = kw.pop("margin", dict(l=10, r=20, t=30, b=10))
    fig.update_layout(
        height=height, margin=margin, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=TEXT_PRIMARY),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, size=12, color=TEXT_PRIMARY)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=TEXT_SECONDARY)),
        **kw,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False, linecolor=GRID,
                     tickfont=dict(color=TEXT_SECONDARY), title_font=dict(color=TEXT_SECONDARY, size=12))
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor=GRID,
                     tickfont=dict(color=TEXT_SECONDARY), title_font=dict(color=TEXT_SECONDARY, size=12))
    return fig


def category_probabilities(probs: dict, predicted: str, unsupported: list | None = None) -> go.Figure:
    """Horizontal bars, predicted category in the accent colour, others neutral.

    Categories the selected system has no training examples for are listed with a
    "no data" label instead of a bar, so all seven codebook categories stay visible.
    """
    unsupported = set(unsupported or [])
    cats = [c for c in probs if c not in unsupported] + [c for c in probs if c in unsupported]
    cats = cats[::-1]  # highest at the top
    vals = [0.0 if c in unsupported else probs[c] * 100 for c in cats]
    colors = [BRAND_ACCENT if c == predicted else NEUTRAL_MARK for c in cats]
    text = ["no data" if c in unsupported else (f"{v:.0f}%" if c == predicted else "") for v, c in zip(vals, cats)]
    hover = [f"<b>{c}</b><br>" + ("No training examples for this audience" if c in unsupported
                                    else f"Model probability: {probs[c] * 100:.1f}%") for c in cats]
    fig = go.Figure(go.Bar(
        x=vals, y=[SHORT_LABELS[c] for c in cats], orientation="h", marker=dict(color=colors, cornerradius=4),
        width=0.55, hovertext=hover, hovertemplate="%{hovertext}<extra></extra>",
        text=text, textposition="outside", textfont=dict(color=TEXT_PRIMARY, size=12), cliponaxis=False,
    ))
    _layout(fig, height=290, bargap=0.35)
    fig.update_xaxes(range=[0, 105], ticksuffix="%", title=None)
    return fig


def apv_position(apv: float, lo: float, hi: float, ref: dict, market: str) -> go.Figure:
    """Bullet-style strip: reference channel's middle 50% and median, estimate + range."""
    q = ref.get("quantiles", {})
    x_min = min(q.get("5", apv - 20), lo) - 5
    x_max = max(q.get("95", apv + 20), hi) + 5
    fig = go.Figure()
    fig.add_shape(type="rect", x0=ref["q25"], x1=ref["q75"], y0=-0.32, y1=0.32, fillcolor="#e8f1fc", line_width=0,
                  layer="below")
    fig.add_trace(go.Scatter(x=[ref["q25"], ref["q75"]], y=[0, 0], mode="markers", marker=dict(size=1, opacity=0),
                             hovertemplate=f"Middle 50% of {MARKET_NAMES[market]} videos: "
                                           f"{ref['q25']:.0f}–{ref['q75']:.0f}% APV<extra></extra>", showlegend=False))
    fig.add_shape(type="line", x0=ref["median"], x1=ref["median"], y0=-0.38, y1=0.38,
                  line=dict(color=TEXT_SECONDARY, width=2), layer="below")
    fig.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines+markers", line=dict(color=BRAND_ACCENT, width=2),
                             marker=dict(symbol="line-ns", size=12, line=dict(color=BRAND_ACCENT, width=2)),
                             hovertemplate="Typical error range: %{x:.0f}%<extra></extra>", showlegend=False))
    fig.add_trace(go.Scatter(x=[apv], y=[0], mode="markers",
                             marker=dict(size=16, color=BRAND_ACCENT, line=dict(color="white", width=2)),
                             hovertemplate="Estimated APV: %{x:.1f}%<extra></extra>", showlegend=False))
    fig.add_annotation(x=ref["median"], y=0.42, text=f"channel median {ref['median']:.0f}%", showarrow=False,
                       font=dict(size=11, color=TEXT_SECONDARY), yanchor="bottom")
    fig.add_annotation(x=apv, y=-0.42, text=f"<b>estimate {apv:.0f}%</b>", showarrow=False,
                       font=dict(size=12, color=TEXT_PRIMARY), yanchor="top")
    _layout(fig, height=150, margin=dict(l=10, r=20, t=10, b=10))
    fig.update_yaxes(visible=False, range=[-0.9, 0.9])
    fig.update_xaxes(range=[x_min, x_max], ticksuffix="%", showgrid=False)
    return fig


def duration_curve(curve: list, market: str, duration: float | None = None, apv: float | None = None) -> go.Figure:
    """Median APV by duration band in the reference channel (+ IQR), with the user's estimate."""
    color = MARKET_COLORS[market]
    x = [c["mid"] for c in curve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x + x[::-1], y=[c["q75"] for c in curve] + [c["q25"] for c in curve][::-1],
                             fill="toself", fillcolor="rgba(37,125,224,0.10)" if market == "EN" else "rgba(244,114,48,0.12)",
                             line=dict(width=0), hoverinfo="skip", name="Middle 50% of videos"))
    fig.add_trace(go.Scatter(
        x=x, y=[c["median"] for c in curve], mode="lines+markers", line=dict(color=color, width=2),
        marker=dict(size=8, color=color, line=dict(color="white", width=2)), name=f"{MARKET_NAMES[market]}: median APV",
        customdata=[[c["lo"], c["hi"], c["n"], c["q25"], c["q75"]] for c in curve],
        hovertemplate="Duration %{customdata[0]:.0f}–%{customdata[1]:.0f}s (n=%{customdata[2]})<br>"
                      "Median APV %{y:.1f}% · middle 50%: %{customdata[3]:.0f}–%{customdata[4]:.0f}%<extra></extra>"))
    if duration is not None and apv is not None:
        fig.add_trace(go.Scatter(x=[duration], y=[apv], mode="markers", name="Your estimate",
                                 marker=dict(size=13, color=TEXT_PRIMARY, symbol="diamond", line=dict(color="white", width=2)),
                                 hovertemplate="Your Short: %{x:.0f}s → estimated %{y:.1f}% APV<extra></extra>"))
    _layout(fig, height=340)
    fig.update_xaxes(title="Video duration (seconds)", type="log", tickvals=[10, 15, 20, 30, 45, 60, 90, 120])
    fig.update_yaxes(title="APV (%)", ticksuffix="%", showgrid=True, gridcolor=GRID)
    return fig


def confusion_heatmap(labels: list, matrix: list, title: str = "") -> go.Figure:
    m = np.asarray(matrix, dtype=float)
    row = m / np.clip(m.sum(axis=1, keepdims=True), 1, None)
    short = [SHORT_LABELS[l] for l in labels]
    text = [[str(int(v)) if v else "" for v in r] for r in m]
    fig = go.Figure(go.Heatmap(
        z=row, x=short, y=short, text=text, texttemplate="%{text}", textfont=dict(size=12),
        colorscale=[[0, SURFACE]] + [[(i + 1) / len(BLUE_RAMP), c] for i, c in enumerate(BLUE_RAMP)],
        zmin=0, zmax=1, xgap=2, ygap=2, customdata=m,
        hovertemplate="Label: %{y}<br>Predicted: %{x}<br>Hooks: %{customdata:.0f} (%{z:.0%} of row)<extra></extra>",
        colorbar=dict(title=dict(text="share of row", font=dict(size=11, color=TEXT_SECONDARY)), tickformat=".0%",
                      thickness=10, outlinewidth=0),
    ))
    _layout(fig, height=460, margin=dict(l=10, r=10, t=30, b=90),
            title=dict(text=title, font=dict(size=13, color=TEXT_SECONDARY)) if title else None)
    fig.update_yaxes(autorange="reversed", title="Working label")
    fig.update_xaxes(title="Predicted", showgrid=False, tickangle=-30)
    return fig


def actual_vs_predicted(df) -> go.Figure:
    lo = float(min(df["apv"].min(), df["pred"].min())) - 5
    hi = float(max(df["apv"].max(), df["pred"].max())) + 5
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=TEXT_SECONDARY, width=1),
                             name="Perfect prediction", hoverinfo="skip"))
    for m in ["EN", "TR"]:
        g = df[df["market"] == m]
        fig.add_trace(go.Scatter(
            x=g["pred"], y=g["apv"], mode="markers", name=f"{MARKET_NAMES[m]} (n={len(g)})",
            marker=dict(size=8, color=MARKET_COLORS[m], opacity=0.85, line=dict(color="white", width=1)),
            customdata=g["duration_s"],
            hovertemplate="Predicted %{x:.1f}% · actual %{y:.1f}%<br>Duration %{customdata:.0f}s<extra></extra>"))
    _layout(fig, height=420)
    fig.update_xaxes(title="Predicted APV (%)", range=[lo, hi], ticksuffix="%")
    fig.update_yaxes(title="Actual APV (%)", range=[lo, hi], ticksuffix="%", showgrid=True, gridcolor=GRID)
    return fig


def model_comparison(rows: list, metric: str, selected: str, label: str, lower_is_better: bool = True) -> go.Figure:
    rows = sorted(rows, key=lambda r: r[metric], reverse=not lower_is_better)[::-1]
    names = [r["model"] for r in rows]
    vals = [r[metric] for r in rows]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h", width=0.6,
        marker=dict(color=[BRAND_ACCENT if n == selected else NEUTRAL_MARK for n in names], cornerradius=4),
        hovertemplate="%{y}<br>" + label + ": %{x:.3f}<extra></extra>",
    ))
    _layout(fig, height=max(260, 26 * len(rows) + 60))
    fig.update_xaxes(title=label)
    fig.update_yaxes(tickfont=dict(size=11, color=TEXT_SECONDARY))
    return fig


def category_distribution(counts: dict, order: list) -> go.Figure:
    """Share of hooks per category, English vs Turkish channel (grouped bars)."""
    fig = go.Figure()
    for m in ["EN", "TR"]:
        c = counts.get(m, {})
        total = max(sum(c.values()), 1)
        fig.add_trace(go.Bar(
            y=[SHORT_LABELS[k] for k in order], x=[100 * c.get(k, 0) / total for k in order], orientation="h",
            name=MARKET_NAMES[m], marker=dict(color=MARKET_COLORS[m], cornerradius=3),
            customdata=[c.get(k, 0) for k in order],
            hovertemplate="%{y}: %{x:.1f}% of " + MARKET_NAMES[m] + " hooks (n=%{customdata})<extra></extra>"))
    _layout(fig, height=380, barmode="group", bargap=0.3, bargroupgap=0.12)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Share of the channel's usable hooks", ticksuffix="%")
    return fig


def apv_by_category(stats: dict, order: list, metric: str = "apv") -> go.Figure:
    """Median and middle-50% range of APV per category for each channel (descriptive)."""
    fig = go.Figure()
    offsets = {"EN": -0.17, "TR": 0.17}
    ypos = {SHORT_LABELS[k]: i for i, k in enumerate(order)}
    for m in ["EN", "TR"]:
        s = stats.get(m, {})
        keys = [k for k in order if k in s and s[k][metric]["n"] > 0]
        ys = [ypos[SHORT_LABELS[k]] + offsets[m] for k in keys]
        for k, y in zip(keys, ys):
            v = s[k][metric]
            fig.add_trace(go.Scatter(x=[v["q25"], v["q75"]], y=[y, y], mode="lines", showlegend=False,
                                     line=dict(color=MARKET_COLORS[m], width=2), hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=[s[k][metric]["median"] for k in keys], y=ys, mode="markers", name=MARKET_NAMES[m],
            marker=dict(size=10, color=MARKET_COLORS[m], line=dict(color="white", width=2)),
            customdata=[[SHORT_LABELS[k], s[k][metric]["n"], s[k][metric]["q25"], s[k][metric]["q75"]] for k in keys],
            hovertemplate="%{customdata[0]} · " + MARKET_NAMES[m] +
                          "<br>Median %{x:.1f}% (n=%{customdata[1]})<br>Middle 50%: %{customdata[2]:.0f}–%{customdata[3]:.0f}%<extra></extra>"))
    _layout(fig, height=400)
    fig.update_yaxes(tickvals=list(ypos.values()), ticktext=list(ypos.keys()), autorange="reversed",
                     showgrid=False)
    fig.update_xaxes(title=("APV (%)" if metric == "apv" else "Stayed to watch (%)"), ticksuffix="%")
    return fig

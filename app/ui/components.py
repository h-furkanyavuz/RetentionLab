"""Small HTML building blocks. All user-provided text is escaped."""
from __future__ import annotations

import html

import streamlit as st

LOGO_SVG = """
<svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true">
  <rect x="3" y="15" width="4" height="9" rx="2" fill="#9dc8f7"/>
  <rect x="9.5" y="10" width="4" height="14" rx="2" fill="#6aabf1"/>
  <rect x="16" y="6" width="4" height="18" rx="2" fill="#338ced"/>
  <path d="M3 9.5 L11.5 5.5 L18 8 L25 3" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="25" cy="3" r="2" fill="#ffffff"/>
</svg>
"""

STATUS_COLORS = {"High": "#0aac23", "Moderate": "#fbb315", "Low": "#dc3c3d"}


def esc(text) -> str:
    return html.escape(str(text))


def header(codebook: str, trained_at: str | None) -> None:
    chips = f'<span class="rl-chip">Codebook {esc(codebook)}</span><span class="rl-chip">CSE 491 MVP</span>'
    if trained_at:
        chips += f'<span class="rl-chip">Models trained {esc(trained_at[:10])}</span>'
    st.markdown(
        f"""
        <div class="rl-header">
          <div class="rl-brand">
            <div class="rl-logo">{LOGO_SVG}</div>
            <div>
              <div class="rl-title">RetentionLab</div>
              <div class="rl-subtitle">Hook analysis &amp; viewer-retention estimates for YouTube Shorts</div>
            </div>
          </div>
          <div>{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(label: str, value: str, note: str = "", big: bool = False, accent: bool = False, value_html: bool = False) -> None:
    v = value if value_html else esc(value)
    st.markdown(
        f"""<div class="rl-card{' accent' if accent else ''}">
              <div class="rl-card-label">{esc(label)}</div>
              <div class="rl-card-value{' big' if big else ''}">{v}</div>
              <div class="rl-card-note">{note}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def tile(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""<div class="rl-tile"><div class="rl-tile-label">{esc(label)}</div>
        <div class="rl-tile-value">{esc(value)}</div><div class="rl-tile-sub">{esc(sub)}</div></div>""",
        unsafe_allow_html=True,
    )


def confidence_badge(level: str, probability: float) -> str:
    color = STATUS_COLORS.get(level, "#666")
    return (f'<span class="rl-badge"><span class="rl-dot" style="background:{color}"></span>'
            f'{esc(level)} confidence · {probability:.0%}</span>')


def section(title: str) -> None:
    st.markdown(f'<div class="rl-section">{esc(title)}</div>', unsafe_allow_html=True)


def callout(text_html: str, kind: str = "warn") -> None:
    st.markdown(f'<div class="rl-callout {"info" if kind == "info" else ""}">{text_html}</div>', unsafe_allow_html=True)


def terms(words: list[str]) -> str:
    return '<div class="rl-terms">' + "".join(f"<span>{esc(w)}</span>" for w in words) + "</div>"


def pct(x: float, nd: int = 0) -> str:
    return f"{100 * x:.{nd}f}%"

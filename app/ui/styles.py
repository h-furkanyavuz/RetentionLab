"""Global CSS for the RetentionLab visual identity (no external fonts or assets)."""
import streamlit as st

CSS = """
<style>
:root {
  --rl-ink: #14123a;
  --rl-accent: #257de0;
  --rl-accent-soft: #e8f1fc;
  --rl-text: #191919;
  --rl-muted: #666666;
  --rl-line: #e6e6e6;
  --rl-surface: #ffffff;
  --rl-bg: #f6f7fb;
  --rl-good: #0aac23;
  --rl-warn: #fbb315;
  --rl-crit: #dc3c3d;
}
html, body, [class*="css"] {
  font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
}
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }

/* Header */
.rl-header {
  background: linear-gradient(120deg, #14123a 0%, #1e2a6e 60%, #257de0 130%);
  border-radius: 18px; padding: 22px 28px; color: #fff; margin-bottom: 18px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
}
.rl-brand { display: flex; align-items: center; gap: 14px; }
.rl-logo {
  width: 46px; height: 46px; border-radius: 12px; background: rgba(255,255,255,0.12);
  display: flex; align-items: center; justify-content: center;
}
.rl-title { font-size: 1.65rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.1; }
.rl-subtitle { font-size: 0.92rem; opacity: 0.82; margin-top: 3px; }
.rl-chip {
  display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
  background: rgba(255,255,255,0.14); color: #fff; margin-left: 6px; white-space: nowrap;
}

/* Cards */
.rl-card {
  background: var(--rl-surface); border: 1px solid var(--rl-line); border-radius: 14px;
  padding: 18px 20px; height: 100%;
}
.rl-card-label { font-size: 0.76rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--rl-muted); }
.rl-card-value { font-size: 1.55rem; font-weight: 750; color: var(--rl-text); letter-spacing: -0.02em; margin: 6px 0 4px; line-height: 1.2; }
.rl-card-value.big { font-size: 2.6rem; }
.rl-card-note { font-size: 0.86rem; color: var(--rl-muted); line-height: 1.45; }
.rl-card.accent { border-left: 4px solid var(--rl-accent); }

/* Stat tiles */
.rl-tile { background: var(--rl-surface); border: 1px solid var(--rl-line); border-radius: 12px; padding: 14px 16px; }
.rl-tile-label { font-size: 0.78rem; color: var(--rl-muted); font-weight: 600; }
.rl-tile-value { font-size: 1.5rem; font-weight: 750; color: var(--rl-text); letter-spacing: -0.02em; }
.rl-tile-sub { font-size: 0.78rem; color: var(--rl-muted); }

/* Badges (status always paired with a text label) */
.rl-badge { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 650; border: 1px solid var(--rl-line); background: #fafafa; color: var(--rl-text); }
.rl-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

.rl-section { font-size: 1.08rem; font-weight: 720; color: var(--rl-ink); margin: 18px 0 6px; letter-spacing: -0.01em; }
.rl-muted { color: var(--rl-muted); font-size: 0.88rem; }
.rl-terms span { display: inline-block; background: var(--rl-accent-soft); color: #0e3d7e; border-radius: 6px;
  padding: 2px 8px; margin: 2px 4px 2px 0; font-size: 0.84rem; font-weight: 600; }
.rl-callout { border-radius: 12px; padding: 12px 16px; font-size: 0.88rem; line-height: 1.5;
  background: #fff8e6; border: 1px solid #f6dfa5; color: #4a3b10; }
.rl-callout.info { background: var(--rl-accent-soft); border-color: #c4dcf8; color: #0e3d7e; }
.rl-hook-quote { font-size: 0.95rem; color: var(--rl-text); border-left: 3px solid var(--rl-line);
  padding: 2px 0 2px 12px; margin: 6px 0 10px; font-style: italic; }

div[data-testid="stForm"] { background: var(--rl-surface); border: 1px solid var(--rl-line); border-radius: 14px; padding: 18px 18px 6px; }
div[data-testid="stButtonGroup"] > div { flex-wrap: wrap; row-gap: 6px; }
div[data-testid="stTabs"] button p { font-weight: 650; font-size: 0.95rem; }
div[data-testid="stExpander"] { background: var(--rl-surface); border-radius: 12px; }
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

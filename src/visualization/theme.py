"""RetentionLab visual identity and chart palette.

Chart colours follow the validated reference palette of the dataviz method
(slots 1-2 pass all-pairs CVD checks on a white surface). Category charts use
emphasis (one hue for the highlighted bar, neutral grey for the rest) rather
than seven hues, so no chart depends on telling seven colours apart.
"""
from __future__ import annotations

from src.data.taxonomy import NO_VERBAL_GAP

# Brand
BRAND_INK = "#14123a"        # deep indigo for headers
BRAND_ACCENT = "#257de0"     # = series slot 1
BRAND_ACCENT_SOFT = "#e8f1fc"

# Chart roles (light surface)
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
NEUTRAL_MARK = "#c9ced6"     # de-emphasised bars

SERIES = ["#257de0", "#f47230", "#00b894"]  # slots 1-3, validated all-pairs
MARKET_COLORS = {"EN": SERIES[0], "TR": SERIES[1]}
MARKET_NAMES = {"EN": "English channel", "TR": "Turkish channel"}

# Sequential blue ramp (steps 100 -> 700) for heatmaps.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

SHORT_LABELS = {
    "Emotional / Heartwarming Curiosity": "Heartwarming",
    "Heartbreaking / Sadness Curiosity": "Sadness",
    "Shock / Twist Curiosity": "Twist",
    "Danger / Threat Curiosity": "Danger",
    "Mystery / Hidden Information": "Mystery",
    "Lesson / Practical Takeaway": "Lesson",
    "Anticipation / Reveal Curiosity": "Anticipation",
    NO_VERBAL_GAP: "No Verbal Gap",
    "Unresolved (A/B disagree)": "Unresolved",
}

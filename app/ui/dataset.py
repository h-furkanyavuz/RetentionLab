"""Dataset, annotation and human-validation page (aggregates only)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui import components as ui
from src.data.taxonomy import NO_VERBAL_GAP, PRIMARY_CATEGORIES
from src.visualization import charts
from src.visualization.theme import SHORT_LABELS

ORDER = list(PRIMARY_CATEGORIES) + [NO_VERBAL_GAP]


def render(summary: dict) -> None:
    inv = summary.get("inventory", {})
    if not inv:
        st.info("Dataset summary not found. Run `python -m scripts.prepare_data` and `python -m scripts.train_models`.")
        return
    cols = st.columns(5)
    vb, hb, eb = inv["videos_by_dataset"], inv["hooks_usable_by_dataset"], inv["empty_hook_text"]
    with cols[0]:
        ui.tile("Videos in the exports", f"{inv['videos_total']}", f"EN {vb.get('English')} · TR {vb.get('Turkish')}")
    with cols[1]:
        ui.tile("Usable hooks", f"{inv['hooks_usable']}", f"EN {hb.get('English')} · TR {hb.get('Turkish')}")
    with cols[2]:
        ui.tile("Excluded: empty Hook Text", f"{sum(eb.values())}", f"EN {eb.get('English', 0)} · TR {eb.get('Turkish', 0)}")
    with cols[3]:
        nvg = inv.get("ai_no_verbal_gap", {})
        ui.tile("No Verbal Gap flag (AI)", f"{sum(nvg.values())}", "QC flag, not a category")
    with cols[4]:
        cb = inv.get("classification_by_dataset", {})
        ui.tile("Classifier training rows", f"{inv['classification_rows']}",
                f"TR {cb.get('Turkish', 0)} · EN {cb.get('English', 0)} (separate models)")

    tab_dist, tab_val, tab_method = st.tabs(["Categories & retention", "Human validation", "Data pipeline"])
    with tab_dist:
        a, b = st.columns(2, gap="large")
        with a:
            ui.section("Hook categories by channel")
            st.plotly_chart(charts.category_distribution(summary.get("category_counts", {}), ORDER),
                            width="stretch", config={"displayModeBar": False})
            st.markdown("<div class='rl-muted'>Working labels (mostly preliminary AI labels). The English channel is "
                        "story-driven (Anticipation, emotional hooks); the Turkish channel is fact- and process-driven "
                        "(Mystery ≈ 70%). No Turkish hook carries an emotional category.</div>", unsafe_allow_html=True)
        with b:
            ui.section("Retention by category (descriptive)")
            metric = st.radio("Metric", ["apv", "stayed_to_watch"], horizontal=True, key="cat_metric",
                              format_func=lambda x: "Average percentage viewed" if x == "apv" else "Stayed to watch",
                              label_visibility="collapsed")
            st.plotly_chart(charts.apv_by_category(summary.get("apv_by_category", {}), ORDER, metric),
                            width="stretch", config={"displayModeBar": False})
            st.markdown("<div class='rl-muted'>Dot = median, line = middle 50% of videos. Observational associations "
                        "within two channels; categories with few hooks (see hover n) are unreliable. Durations differ "
                        "between categories, which alone shifts APV.</div>", unsafe_allow_html=True)
    with tab_val:
        _validation(summary.get("validation", {}))
    with tab_method:
        _method(inv)


def _validation(v: dict) -> None:
    if not v:
        st.info("Validation report not found. Run `python -m scripts.compute_agreement`.")
        return
    p = v["primary_combined"]
    cols = st.columns(4)
    with cols[0]:
        ui.tile("Cohen's κ (A vs B)", f"{p['kappa']:.2f}", f"95% CI {p['kappa_95ci'][0]:.2f}–{p['kappa_95ci'][1]:.2f}")
    with cols[1]:
        ui.tile("Raw agreement", ui.pct(p["raw_agreement"]), f"{p['n']} hooks (10 EN, 10 TR)")
    with cols[2]:
        ui.tile("Disagreements", f"{v.get('n_disagreements', 0)}", "not used for training")
    with cols[3]:
        c = v.get("claude_comparison", {})
        ui.tile("AI label vs human consensus", ui.pct(c.get("claude_vs_human_consensus", 0)),
                f"on {c.get('claude_vs_human_consensus_n', 0)} agreed hooks")
    k = p["kappa"]
    if k is None:
        verdict = "Combined κ is undefined for these sheets."
    elif k >= 0.70:
        verdict = ("Combined κ meets the protocol's 0.70 target, but with n = 20 the confidence interval is wide "
                   "and the result is <b>preliminary</b>.")
    elif k >= 0.60:
        verdict = ("Combined κ is in the protocol's intermediate range (0.60–0.69): category-level disagreements "
                   "must be reviewed before the codebook is used further. The result is <b>preliminary</b>.")
    else:
        verdict = ("Combined κ is <b>below the protocol's 0.60 threshold</b>, so the codebook is not validated yet: "
                   "the category definitions or decision rules have to be revised and another validation round run. "
                   "With n = 20 the confidence interval is wide.")
    ui.callout(
        "Furkan (A) and Yağız (B) both labelled the same 20 hooks with codebook v1.0a. These figures come from the "
        "corrected validation sheets; the first submission is superseded because sheet B had inherited fields from "
        f"sheet A. {verdict} The disagreements are not adjudicated. The AI draft labels are not an annotator in "
        "this calculation.", kind="info" if (k is not None and k >= 0.60) else "warn")
    a, b = st.columns(2, gap="large")
    with a:
        ui.section("By language (preliminary, n = 10 each)")
        st.dataframe(pd.DataFrame([{"Language": k, "Raw agreement": ui.pct(x["raw_agreement"]),
                                    "κ": f"{x['kappa']:.2f}" if x["kappa"] is not None else "—"}
                                   for k, x in v["primary_by_language"].items()]),
                     hide_index=True, width="stretch")
    with b:
        ui.section("Disagreement pairs")
        st.dataframe(pd.DataFrame(v["primary_disagreement_pairs"]).rename(columns={"pair": "Pair", "count": "Count"}),
                     hide_index=True, width="stretch")


def _method(inv: dict) -> None:
    steps = [
        ("1 · YouTube Studio exports", "Two channels: English (380 Shorts) and Turkish (435 Shorts) with creator-side analytics."),
        ("2 · Hook Text extraction", "Opening narration extracted from transcripts, kept in its original language; "
                                     "speech-recognition errors reviewed by hand."),
        ("3 · Taxonomy audit → Codebook v1.0a", "7 primary categories, 8 secondary tags, Emotional Register, Content Type, "
                                                "Visual Dependency, No Verbal Gap and Hook Boundary Issue."),
        ("4 · AI-assisted first pass", "All 788 hooks labelled by Claude with the codebook (preliminary, not ground truth)."),
        ("5 · Human validation", "20 hooks double-coded by Furkan and Yağız; Cohen's κ computed."),
        ("6 · Two independent systems", "Turkish / Turkish Audience and English / Global Audience are trained "
                                        "separately, each on its own language's data only, with its own "
                                        "preprocessing and TF-IDF vocabulary. Each has a hook-category classifier "
                                        "(TF-IDF features with a linear text classifier chosen by cross-validation) "
                                        "and an APV regressor (Ridge on a duration spline). Grouped splits keep re-uploads and identical hooks together."),
    ]
    for title, text in steps:
        st.markdown(f"**{title}** — {text}")
    ui.section("Exclusions")
    rows = [{"Reason": k, "Rows": v, "Applies to": "classifier"} for k, v in inv.get("classification_exclusions", {}).items()]
    rows += [{"Reason": k, "Rows": v, "Applies to": "APV regression"} for k, v in inv.get("regression_exclusions", {}).items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    ui.section("Leakage controls")
    st.markdown(
        "* Inputs are restricted to **hook text, duration and market**; an allow-list check fails training if any "
        "post-publication column (views, watch time, average view duration, Stayed to watch, likes, …) is used.\n"
        "* APV is only ever the target. Average view duration is excluded because APV = average view duration ÷ duration.\n"
        f"* {inv.get('split_groups_multi_member', 0)} multi-video groups (codebook source-clip groups G01–G13, 7 further "
        "groups of probable re-uploads, identical hook texts) never straddle a train/test split.")

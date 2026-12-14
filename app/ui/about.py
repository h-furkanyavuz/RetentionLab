"""About & limitations page."""
from __future__ import annotations

import streamlit as st

from app.ui import components as ui
from src.data.taxonomy import (
    CATEGORY_DESCRIPTIONS,
    CODEBOOK_SECTION,
    CODEBOOK_STATUS,
    CODEBOOK_VERSION,
    NO_VERBAL_GAP_DESCRIPTION,
    PRIMARY_CATEGORIES,
    SECONDARY_TAGS,
)


def render(meta: dict) -> None:
    a, b = st.columns([7, 5], gap="large")
    with a:
        ui.section("About RetentionLab")
        st.markdown(
            "RetentionLab is the CSE 491 Senior Design MVP of **Data-Driven Hook Analysis and Viewer Retention "
            "Prediction for Short-Form Video Content** (Akdeniz University, Department of Computer Engineering).\n\n"
            "* **Team:** Hüseyin Furkan Yavuz · Yağız Ömür Arık\n"
            "* **Supervisor:** Dr. Öğr. Üyesi Murat Ak\n\n"
            "A creator chooses the target audience, enters a proposed hook and the planned duration. RetentionLab "
            "returns the hook's category under the project's codebook and an estimated Average Percentage Viewed "
            "(APV).\n\n"
            "**Two independent systems under one interface.** *Turkish / Turkish Audience* uses a classifier and an "
            "APV model trained only on the Turkish channel's hooks. *English / Global Audience* uses a classifier and "
            "an APV model trained only on the English channel's hooks. The datasets are never combined. Each system "
            "has its own text preprocessing and vocabulary, and the audience choice decides which system answers."
        )
        ui.section(f"The hook taxonomy (codebook {CODEBOOK_VERSION})")
        st.caption(f"Status: {CODEBOOK_STATUS}. Categories are tested in the codebook's fixed decision order (steps 1–6).")
        for c in PRIMARY_CATEGORIES:
            st.markdown(f"**{c}** (§{CODEBOOK_SECTION[c]}) — {CATEGORY_DESCRIPTIONS[c]}")
        st.markdown(f"**No Verbal Gap** — {NO_VERBAL_GAP_DESCRIPTION}")
        st.caption("Secondary tags: " + " · ".join(SECONDARY_TAGS))
    with b:
        ui.section("Limitations")
        st.markdown(
            "* **One channel per audience.** Each system learns from a single channel, so its predictions describe "
            "that channel's patterns. Language, niche and channel cannot be separated.\n"
            "* **Turkish categories.** The Turkish data contain no Heartwarming or Sadness hooks, so the Turkish "
            "system cannot predict those two categories; it also has only 4 Danger examples.\n"
            "* **Preliminary labels.** Category labels are AI-assisted first-pass labels; only 20 hooks are "
            "human-validated (κ = 0.76, preliminary). The four hooks on which "
            "the annotators disagreed are not used for training.\n"
            "* **Small, imbalanced data per system.** 400 Turkish and 336 English labelled hooks; Mystery is 70 % "
            "of the Turkish labels, Anticipation 42 % of the English labels.\n"
            "* **APV depends on more than words.** Visuals, sound, topic and distribution are not modelled. In both "
            "systems the hook text did not improve APV predictions beyond duration by more than noise.\n"
            "* **Observational data.** Associations, not causal effects; no guarantee for any new video.\n"
            "* **No Verbal Gap is not detected** by the classifier.")
        ui.section("Deferred to CSE 492")
        st.markdown(
            "* Video upload, automatic transcription and hook-boundary detection\n"
            "* Visual and audio hook features (planned subsample of 100–150 videos)\n"
            "* Larger human-validated sample, adjudication rounds, codebook freeze\n"
            "* SHAP-style explanations for a model that warrants them\n"
            "* More channels to separate language from niche")
        ui.section("Model build")
        st.markdown(
            f"* Trained: {meta.get('trained_at', '—')}\n"
            + "".join(
                f"* **{s['label']}**: classifier `{s['classification']['model']}` "
                f"({s['classification']['n_training_rows']} labelled hooks, own vocabulary of "
                f"{s['classification']['vocabulary'].get('word', '?')} words), APV model `{s['regression']['model']}`\n"
                for s in meta.get("systems", {}).values())
            + f"* scikit-learn {meta.get('scikit_learn', '—')}, seed {meta.get('random_state', '—')}")

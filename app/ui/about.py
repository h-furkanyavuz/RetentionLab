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


def _data_facts(summary: dict) -> dict:
    """Figures quoted in the limitations, read from the current build instead of being hard-coded."""
    inv = (summary or {}).get("inventory", {})
    by = inv.get("classification_label_counts_by_dataset", {})
    n = inv.get("classification_by_dataset", {})
    tr, en = by.get("Turkish", {}), by.get("English", {})
    val = (summary or {}).get("validation", {})
    p = val.get("primary_combined", {})
    kappa = p.get("kappa")
    if kappa is None:
        reading = "κ not available"
    else:
        level = ("meets the 0.70 target" if kappa >= 0.70 else
                 "intermediate under the protocol" if kappa >= 0.60 else "below the protocol's 0.60 threshold")
        reading = f"κ = {kappa:.2f}, {level}; preliminary"

    def share(counts: dict, label: str, total: int) -> str:
        return f"{100 * counts.get(label, 0) / total:.0f} %" if total else "—"

    return {
        "tr_danger": tr.get("Danger / Threat Curiosity", 0),
        "n_tr": n.get("Turkish", 0), "n_en": n.get("English", 0),
        "tr_mystery": share(tr, "Mystery / Hidden Information", n.get("Turkish", 0)),
        "en_anticipation": share(en, "Anticipation / Reveal Curiosity", n.get("English", 0)),
        "kappa_reading": reading,
        "n_validation": p.get("n", 20),
        "n_disagreements": val.get("n_disagreements", 0),
    }


def render(meta: dict, summary: dict | None = None) -> None:
    f = _data_facts(summary or {})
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
            f"system cannot predict those two categories; it also has only {f['tr_danger']} Danger examples.\n"
            "* **Preliminary labels.** Category labels are AI-assisted first-pass suggestions, not human ground "
            f"truth. Only {f['n_validation']} hooks were double-coded by the two researchers "
            f"({f['kappa_reading']}). The {f['n_disagreements']} hooks on which the annotators disagreed are not "
            "adjudicated and are not used for training.\n"
            f"* **Small, imbalanced data per system.** {f['n_tr']} Turkish and {f['n_en']} English labelled hooks; "
            f"Mystery is {f['tr_mystery']} of the Turkish labels, Anticipation {f['en_anticipation']} of the "
            "English labels.\n"
            "* **APV depends on more than words.** Visuals, sound, topic and distribution are not modelled. In both "
            "systems the hook text did not improve APV predictions beyond duration by more than noise.\n"
            "* **Observational data.** Associations, not causal effects; no guarantee for any new video.\n"
            "* **No Verbal Gap is not detected** by the classifier.")
        ui.section("Deferred to CSE 492")
        st.markdown(
            "* Video upload, automatic transcription and hook-boundary detection\n"
            "* Visual and audio hook features (planned subsample of 100–150 videos)\n"
            "* Adjudication, codebook revision and a larger blind validation round; codebook freeze\n"
            "* A larger research dataset: Turkish Heartwarming, Sadness and Danger hooks, more channels\n"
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

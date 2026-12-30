"""Build the single modelling table from the authoritative research files.

Inputs (all read-only, see data/README.md):
* Book1_filled.xlsx / Turkish-dataset_filled.xlsx — video metrics + reviewed Hook Text
* Hook_AI_Annotations.xlsx — Claude's preliminary codebook-v1.0a labels
* Hook_Human_Validation_A/B_corrected.xlsx — Furkan's and Yağız's corrected
  labels for the 20 validation hooks (the first submissions are superseded,
  see config.SUPERSEDED_FILES)

Label policy for the classifier (``primary_label`` / ``label_source``):
* Validation hooks where both human annotators chose the same primary category
  -> that human consensus label (``human_consensus``).
* Validation hooks where the annotators disagree -> excluded until adjudicated
  (no adjudicated label is invented).
* All other hooks -> Claude's preliminary label (``ai_v1.0a``).
* No Verbal Gap = Yes -> excluded from the classifier (QC flag, no primary
  category; it is never turned into an eighth class).

The workbook ``Hook Category`` column is NOT used: it equals the AI label for
all categorised hooks but force-assigns a category to the 50 No Verbal Gap
hooks, which contradicts codebook §5.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.data.grouping import assign_split_groups, load_supplementary_groups
from src.data.loaders import (
    load_ai_annotations,
    load_channel_workbook,
    load_validation_sheet,
    tag_column,
)
from src.data.taxonomy import NO_VERBAL_GAP, PRIMARY_CATEGORIES, SECONDARY_TAGS

# Columns written to the processed table. Post-publication outcomes other than
# the APV target (and Stayed to watch, for descriptive analysis) are dropped.
OUTPUT_COLUMNS = [
    "dataset", "market", "video_id", "source_row", "hook_text", "duration_s",
    "apv", "stayed_to_watch",
    "ai_primary", "ai_no_verbal_gap", "ai_uncertain", "ai_decision_step",
    "ai_emotional_register", "ai_visual_dependency", "ai_content_type", "ai_hook_boundary_issue",
    *[tag_column(t, "ai_") for t in SECONDARY_TAGS],
    "codebook_example", "calibration_item", "in_validation_sample", "source_clip_group",
    "human_a", "human_b", "validation_status",
    "primary_label", "label_source",
    "use_for_classification", "classification_exclusion",
    "use_for_regression", "regression_exclusion",
    "split_group", "split_group_source",
]


@dataclass
class BuildResult:
    table: pd.DataFrame
    inventory: dict


def _validation_labels() -> pd.DataFrame:
    a, meta_a = load_validation_sheet(config.raw_path("validation_a"))
    b, meta_b = load_validation_sheet(config.raw_path("validation_b"))
    if list(zip(a.dataset, a.video_id)) != list(zip(b.dataset, b.video_id)):
        raise ValueError("Validation sheets A and B do not contain the same items in the same order")
    return pd.DataFrame(
        {
            "dataset": a["dataset"],
            "video_id": a["video_id"],
            "human_a": a["reliability_label"],
            "human_b": b["reliability_label"],
        }
    )


def build_model_table(use_human_consensus: bool = True) -> BuildResult:
    workbooks = pd.concat(
        [
            load_channel_workbook(config.raw_path("english_workbook"), "English"),
            load_channel_workbook(config.raw_path("turkish_workbook"), "Turkish"),
        ],
        ignore_index=True,
    )
    ai = load_ai_annotations(config.raw_path("ai_annotations"))

    df = workbooks.merge(
        ai.drop(columns=["source_row"]), on=["dataset", "video_id"], how="left",
        suffixes=("", "_ai"), validate="one_to_one",
    )
    # Integrity: AI annotation Hook Text must equal the workbook Hook Text.
    annotated = df["hook_text_ai"].notna()
    mismatch = annotated & (df["hook_text"] != df["hook_text_ai"])
    if mismatch.any():
        raise ValueError(f"Hook Text differs between workbook and AI annotations for {int(mismatch.sum())} rows")
    orphan = df["hook_text"].notna() & ~annotated
    if orphan.any():
        raise ValueError(f"{int(orphan.sum())} non-empty hooks have no AI annotation")
    df = df.drop(columns=["hook_text_ai"])
    df["market"] = df["dataset"].map(config.MARKET_CODES)

    # Human validation labels.
    val = _validation_labels()
    df = df.merge(val, on=["dataset", "video_id"], how="left", validate="one_to_one")
    in_val = df["human_a"].notna()
    df["validation_status"] = np.where(
        ~in_val, "not in validation sample",
        np.where(df["human_a"] == df["human_b"], "A and B agree", "A and B disagree (adjudication pending)"),
    )

    # Training label for the classifier.
    labels, sources, cls_excl = [], [], []
    for row in df.itertuples(index=False):
        if not isinstance(row.hook_text, str):
            labels.append(None); sources.append(None); cls_excl.append("empty Hook Text")
            continue
        if use_human_consensus and isinstance(row.human_a, str):
            if row.human_a != row.human_b:
                labels.append(None); sources.append(None)
                cls_excl.append("validation hook with unresolved A/B disagreement")
                continue
            if row.human_a == NO_VERBAL_GAP:
                labels.append(None); sources.append(None)
                cls_excl.append("No Verbal Gap (human consensus)")
                continue
            labels.append(row.human_a); sources.append("human_consensus"); cls_excl.append("")
            continue
        if row.ai_no_verbal_gap or pd.isna(row.ai_primary):
            labels.append(None); sources.append(None); cls_excl.append("No Verbal Gap (QC flag, no primary category)")
            continue
        labels.append(row.ai_primary); sources.append("ai_v1.0a"); cls_excl.append("")
    df["primary_label"] = labels
    df["label_source"] = sources
    df["classification_exclusion"] = cls_excl
    df["use_for_classification"] = df["classification_exclusion"] == ""
    bad = df.loc[df["use_for_classification"], "primary_label"].map(lambda v: v not in PRIMARY_CATEGORIES)
    if bad.any():
        raise ValueError("Classifier labels outside the seven codebook categories")

    # Regression eligibility: needs Hook Text, duration and APV.
    reg_excl = np.where(
        df["hook_text"].isna(), "empty Hook Text",
        np.where(df["apv"].isna() | df["duration_s"].isna(), "missing APV or duration", ""),
    )
    df["regression_exclusion"] = reg_excl
    df["use_for_regression"] = df["regression_exclusion"] == ""

    df = assign_split_groups(df, load_supplementary_groups(config.SUPPLEMENTARY_GROUPS_FILE))
    table = df[OUTPUT_COLUMNS].copy()
    return BuildResult(table=table, inventory=_inventory(table, workbooks))


def _counts(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts().items()}


def _inventory(t: pd.DataFrame, workbooks: pd.DataFrame) -> dict:
    usable = t["hook_text"].notna()
    cls = t[t["use_for_classification"]]
    reg = t[t["use_for_regression"]]
    inv = {
        "videos_total": int(len(t)),
        "videos_by_dataset": _counts(t["dataset"]),
        "hooks_usable": int(usable.sum()),
        "hooks_usable_by_dataset": _counts(t.loc[usable, "dataset"]),
        "empty_hook_text": _counts(t.loc[~usable, "dataset"]),
        "ai_no_verbal_gap": _counts(t.loc[t["ai_no_verbal_gap"] == True, "dataset"]),  # noqa: E712
        "classification_rows": int(len(cls)),
        "classification_by_dataset": _counts(cls["dataset"]),
        "classification_label_counts": _counts(cls["primary_label"]),
        "classification_label_counts_by_dataset": {
            ds: _counts(g["primary_label"]) for ds, g in cls.groupby("dataset")
        },
        "classification_label_source": _counts(cls["label_source"]),
        "classification_exclusions": _counts(t.loc[~t["use_for_classification"], "classification_exclusion"]),
        "regression_rows": int(len(reg)),
        "regression_by_dataset": _counts(reg["dataset"]),
        "regression_exclusions": _counts(t.loc[~t["use_for_regression"], "regression_exclusion"]),
        "validation_status": _counts(t.loc[t["human_a"].notna(), "validation_status"]),
        "split_group_sources": _counts(t.loc[usable, "split_group_source"]),
        "split_groups_multi_member": int(
            (t.loc[usable].groupby("split_group").size() > 1).sum()
        ),
        "apv_summary": {
            ds: {k: round(float(v), 2) for k, v in g["apv"].describe().items()}
            for ds, g in reg.groupby("dataset")
        },
        "duration_summary": {
            ds: {k: round(float(v), 2) for k, v in g["duration_s"].describe().items()}
            for ds, g in reg.groupby("dataset")
        },
        "duration_range": {
            ds: [float(g["duration_s"].min()), float(g["duration_s"].max())] for ds, g in reg.groupby("dataset")
        },
    }
    return inv


def write_outputs(result: BuildResult) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    result.table.to_csv(config.MODEL_TABLE_FILE, index=False, encoding="utf-8-sig")
    config.INVENTORY_FILE.write_text(json.dumps(result.inventory, indent=2, ensure_ascii=False), encoding="utf-8")


def load_model_table() -> pd.DataFrame:
    """Read the processed table written by ``scripts.prepare_data``."""
    if not config.MODEL_TABLE_FILE.exists():
        raise FileNotFoundError(
            f"{config.MODEL_TABLE_FILE} not found. Run: python -m scripts.prepare_data"
        )
    df = pd.read_csv(config.MODEL_TABLE_FILE, encoding="utf-8-sig", dtype={"video_id": str})
    for c in ["use_for_classification", "use_for_regression"]:
        df[c] = df[c].astype(bool)
    df["hook_text"] = df["hook_text"].where(df["hook_text"].notna(), None)
    return df

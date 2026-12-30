"""Readers for the authoritative research files.

Every reader is read-only and returns a tidy DataFrame with English snake_case
column names. Hook Text is returned exactly as stored (never translated,
trimmed only of surrounding whitespace for emptiness checks).
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd

from src.data.taxonomy import NO_VERBAL_GAP, SECONDARY_TAGS

# YouTube Studio export columns (English channel / Turkish channel) -> standard names.
WORKBOOK_COLUMNS = {
    "English": {
        "Content": "video_id",
        "Video title": "title",
        "Video publish time": "publish_time",
        "Duration": "duration_s",
        "Hook Text": "hook_text",
        "Hook Category": "workbook_hook_category",
        "Engaged views": "engaged_views",
        "Average view duration": "avg_view_duration",
        "Average percentage viewed (%)": "apv",
        "Stayed to watch (%)": "stayed_to_watch",
        "Views": "views",
        "Watch time (hours)": "watch_time_h",
        "Subscribers gained": "subscribers_gained",
        "Likes": "likes",
        "Comments added": "comments",
        "Shares": "shares",
        "Thumbnail click-through rate (%)": "thumbnail_ctr",
    },
    "Turkish": {
        "İçerik": "video_id",
        "Video başlığı": "title",
        "Videonun yayınlanma tarihi": "publish_time",
        "Süre": "duration_s",
        "Hook Text": "hook_text",
        "Hook Category": "workbook_hook_category",
        "Aktif izlenme": "engaged_views",
        "Ortalama görüntüleme süresi": "avg_view_duration",
        "Ortalama görüntüleme yüzdesi (%)": "apv",
        "İzlemeye devam edenler (%)": "stayed_to_watch",
        "Görüntüleme": "views",
        "İzlenme süresi (saat)": "watch_time_h",
        "Kazanılan abone sayısı": "subscribers_gained",
        "Beğenenler": "likes",
        "Eklenen yorum sayısı": "comments",
        "Paylaşım": "shares",
        "Küçük resim tıklama oranı (%)": "thumbnail_ctr",
    },
}
WORKBOOK_SHEET = {"English": "Sheet1", "Turkish": "Tablo verileri"}
TOTAL_ROW_IDS = {"Total", "Toplam"}

AI_COLUMNS = {
    "Dataset": "dataset",
    "Video ID": "video_id",
    "Source Row": "source_row",
    "Source Clip Group": "source_clip_group",
    "Hook Text": "hook_text",
    "Primary Category": "ai_primary",
    "No Verbal Gap": "ai_no_verbal_gap",
    "Emotional Register": "ai_emotional_register",
    "Visual Dependency": "ai_visual_dependency",
    "Content Type": "ai_content_type",
    "Hook Boundary Issue": "ai_hook_boundary_issue",
    "Decision Step": "ai_decision_step",
    "Uncertain": "ai_uncertain",
    "Codebook Example": "codebook_example",
    "Calibration Item": "calibration_item",
    "In Validation Sample": "in_validation_sample",
    "Notes": "ai_notes",
}


def tag_column(tag: str, prefix: str = "") -> str:
    """Snake-case column name for a secondary tag, e.g. 'tag_direct_question'."""
    slug = re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_")
    return f"{prefix}tag_{slug}"


def _require(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required research file not found: {path}\n"
            "Copy the research files first: python -m scripts.import_research_data --source <folder>"
        )
    return path


def _duration_to_seconds(value) -> float:
    """Parse '0:00:27', datetime.time or numbers into seconds."""
    if pd.isna(value):
        return float("nan")
    if hasattr(value, "hour") and hasattr(value, "second"):
        return value.hour * 3600 + value.minute * 60 + value.second
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return pd.to_timedelta(str(value)).total_seconds()
    except (ValueError, TypeError):
        return float("nan")


def is_empty_text(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == ""


def load_channel_workbook(path: Path, dataset: str) -> pd.DataFrame:
    """Load one YouTube Studio export workbook (English or Turkish channel).

    Drops the aggregate 'Total'/'Toplam' row and records the original Excel row
    number (header = row 1, total = row 2, first video = row 3).
    """
    if dataset not in WORKBOOK_COLUMNS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = pd.read_excel(_require(path), sheet_name=WORKBOOK_SHEET[dataset], header=0)
    raw = raw.reset_index(drop=True)
    raw["source_row"] = raw.index + 2  # pandas index 0 == Excel row 2
    colmap = WORKBOOK_COLUMNS[dataset]
    missing = [c for c in colmap if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name}: expected columns missing: {missing}")
    df = raw.rename(columns=colmap)[list(colmap.values()) + ["source_row"]]
    df = df[~df["video_id"].astype(str).isin(TOTAL_ROW_IDS)].copy()
    df["dataset"] = dataset
    df["video_id"] = df["video_id"].astype(str)
    df["duration_s"] = pd.to_numeric(df["duration_s"], errors="coerce")
    df["apv"] = pd.to_numeric(df["apv"], errors="coerce")
    df["stayed_to_watch"] = pd.to_numeric(df["stayed_to_watch"], errors="coerce")
    df["avg_view_duration_s"] = df.pop("avg_view_duration").map(_duration_to_seconds)
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce", format="mixed")
    df["hook_text"] = df["hook_text"].where(~df["hook_text"].map(is_empty_text), None)
    if df["video_id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate video IDs found")
    return df.reset_index(drop=True)


def _yes_no(series: pd.Series) -> pd.Series:
    return series.map(lambda v: None if pd.isna(v) else str(v).strip().lower() == "yes")


def load_ai_annotations(path: Path) -> pd.DataFrame:
    """Claude's preliminary codebook-v1.0a annotations (one row per non-empty hook)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = pd.read_excel(_require(path), sheet_name="Annotations")
    cols = dict(AI_COLUMNS)
    cols.update({t: tag_column(t, "ai_") for t in SECONDARY_TAGS})
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        raise ValueError(f"{Path(path).name}: expected columns missing: {missing}")
    df = raw.rename(columns=cols)[list(cols.values())].copy()
    df["video_id"] = df["video_id"].astype(str)
    for c in ["ai_no_verbal_gap", "ai_uncertain", "codebook_example", "calibration_item",
              "in_validation_sample", "ai_hook_boundary_issue"] + [tag_column(t, "ai_") for t in SECONDARY_TAGS]:
        df[c] = _yes_no(df[c])
    return df


def _parse_annotator_meta(path: Path) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ins = pd.read_excel(path, sheet_name="Instructions", header=None)
    meta = {"annotator": None, "name": None, "date_submitted": None}
    for value in ins.iloc[:, 0].dropna().astype(str):
        m = re.search(r"Annotator:\s*(\S+)\s+Name:\s*(.*?)\s+Date submitted:\s*(\S+)", value)
        if m:
            meta.update(annotator=m.group(1), name=m.group(2).strip(), date_submitted=m.group(3))
    return meta


def load_validation_sheet(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load one human validation sheet exactly as submitted.

    Returns the annotations and the annotator metadata (A/B, name, date).

    Interpretation rules (documented in the validation report):
    * Secondary-tag cells hold explicit Yes/No values in the corrected sheets.
      The first submissions held only "Yes" entries; a blank tag cell is read
      as "not tagged" (No).
    * The reliability label is the Primary Category, or "No Verbal Gap" when
      No Verbal Gap = Yes / the primary category is blank (protocol §7.1).
    Nothing in the sheet is altered.
    """
    path = _require(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = pd.read_excel(path, sheet_name="Annotation")
    meta = _parse_annotator_meta(path)
    df = pd.DataFrame(
        {
            "item": range(1, len(raw) + 1),
            "dataset": raw["Dataset"].astype(str),
            "video_id": raw["Video ID"].astype(str),
            "hook_text": raw["Hook Text"],
            "primary_category": raw["Primary Category"].where(raw["Primary Category"].notna(), None),
            "no_verbal_gap": raw["No Verbal Gap"].map(lambda v: str(v).strip().lower() == "yes" if pd.notna(v) else None),
            "emotional_register": raw["Emotional Register"],
            "visual_dependency": raw["Visual Dependency"],
            "content_type": raw["Content Type"],
            "hook_boundary_issue": raw["Hook Boundary Issue"].map(
                lambda v: str(v).strip().lower() == "yes" if pd.notna(v) else None),
            "notes": raw["Notes"],
        }
    )
    for tag in SECONDARY_TAGS:
        df[tag_column(tag)] = raw[tag].map(lambda v: pd.notna(v) and str(v).strip().lower() == "yes")
        df[tag_column(tag) + "_blank"] = raw[tag].isna()
    df["reliability_label"] = [
        NO_VERBAL_GAP if (nvg is True or pc is None) else pc
        for pc, nvg in zip(df["primary_category"], df["no_verbal_gap"])
    ]
    return df, meta

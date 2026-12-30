"""Paths, file names and project-wide constants.

All private research files live under ``data/`` (git-ignored). Copy them there
with ``python -m scripts.import_research_data --source <research folder>``.
The location can be overridden with the ``RETENTIONLAB_DATA_DIR`` environment
variable.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("RETENTIONLAB_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"

ARTIFACTS_DIR = Path(os.environ.get("RETENTIONLAB_ARTIFACTS_DIR", REPO_ROOT / "models" / "artifacts"))
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
VALIDATION_REPORT_DIR = REPORTS_DIR / "validation"
DOCS_DIR = REPO_ROOT / "docs"

# --- Authoritative source files (see data/README.md) ---
# Key: logical name -> (relative path inside the research folder, file name in data/raw)
SOURCE_FILES: dict[str, tuple[str, str]] = {
    "english_workbook": ("Book1_filled.xlsx", "Book1_filled.xlsx"),
    "turkish_workbook": ("turkish/Turkish-dataset_filled.xlsx", "Turkish-dataset_filled.xlsx"),
    "ai_annotations": ("Hook_AI_Annotations.xlsx", "Hook_AI_Annotations.xlsx"),
    # Corrected validation sheets (saved 29 Dec 2026). They are stored with a "_corrected" suffix so
    # that the first submissions of 10 Dec 2026 stay in data/raw untouched (see SUPERSEDED_FILES).
    "validation_a": ("Hook_Human_Validation_A.xlsx", "Hook_Human_Validation_A_corrected.xlsx"),
    "validation_b": ("Hook_Human_Validation_B.xlsx", "Hook_Human_Validation_B_corrected.xlsx"),
}

# First submissions of the validation sheets (10 Dec 2026). Sheet B was started from a copy of
# sheet A that already contained A's secondary tags, so its secondary fields were not B's own
# work. Both files are kept as evidence, are never overwritten by the import script and are not
# used for reliability statistics or training labels. Key: logical name -> file name in data/raw.
SUPERSEDED_FILES: dict[str, str] = {
    "validation_a_original": "Hook_Human_Validation_A.xlsx",
    "validation_b_original": "Hook_Human_Validation_B.xlsx",
}

SUPPLEMENTARY_GROUPS_FILE = REFERENCE_DIR / "supplementary_clip_groups.csv"
MODEL_TABLE_FILE = PROCESSED_DIR / "hooks_model_table.csv"
INVENTORY_FILE = PROCESSED_DIR / "dataset_inventory.json"


def raw_path(name: str) -> Path:
    """Path of an authoritative source file inside ``data/raw``."""
    return RAW_DIR / SOURCE_FILES[name][1]


def superseded_path(name: str) -> Path:
    """Path of a superseded (kept, unused) file inside ``data/raw``."""
    return RAW_DIR / SUPERSEDED_FILES[name]


# --- Datasets / markets -----------------------------------------------------
DATASETS = ("English", "Turkish")
MARKET_CODES = {"English": "EN", "Turkish": "TR"}
MARKET_LABELS = {
    "EN": "English-language Shorts (reference: English channel)",
    "TR": "Turkish-language Shorts (reference: Turkish channel)",
}

# --- Reproducibility ----------------------------------------------------------
RANDOM_STATE = 20261210
N_SPLITS = 5          # grouped cross-validation folds
TEST_FRACTION_FOLDS = 5  # hold-out = one of 5 grouped stratified folds (~20 %)

# --- Leakage guard -------------------------------------------------------------
# Columns that are outcomes of publication. They may be used as targets or for
# descriptive analysis, never as model inputs. ``assert_no_leakage`` enforces it.
POST_PUBLICATION_COLUMNS = frozenset(
    {
        "apv",
        "avg_view_duration_s",
        "stayed_to_watch",
        "views",
        "engaged_views",
        "watch_time_h",
        "subscribers_gained",
        "likes",
        "comments",
        "shares",
        "thumbnail_ctr",
    }
)

# Pre-publication inputs the models are allowed to use.
ALLOWED_FEATURES = frozenset({"hook_text", "duration_s", "market"})


def assert_no_leakage(feature_columns) -> None:
    """Raise if any feature column is a post-publication outcome or not allowed."""
    cols = set(feature_columns)
    leaked = cols & POST_PUBLICATION_COLUMNS
    if leaked:
        raise ValueError(f"Post-publication outcome(s) used as model input: {sorted(leaked)}")
    unknown = cols - ALLOWED_FEATURES
    if unknown:
        raise ValueError(f"Feature(s) not on the pre-publication allow-list: {sorted(unknown)}")

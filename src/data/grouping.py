"""Split groups that keep related videos on the same side of every split.

Priority (first match wins):

1. Codebook §9.5 Source Clip Groups G01-G13 (from the AI annotation file),
   including the cross-language pairs G04 and G11.
2. Supplementary candidate groups (``data/reference/supplementary_clip_groups.csv``):
   probable re-uploads found by title/hook/creator similarity during the
   RetentionLab audit that are *not* in the codebook list. They are unconfirmed
   and are used **only** to make evaluation conservative; they do not change
   any label or the codebook.
3. Identical normalised Hook Text (e.g. five videos that share one
   template sentence). These are different videos, but identical model input in
   train and test would inflate scores, so they are kept together.
4. Otherwise the video is its own group.
"""
from __future__ import annotations

import hashlib
import re
import warnings
from pathlib import Path

import pandas as pd

TEMPLATE_GROUP_VALUE = "Template (not duplicate)"


def normalise_text(text: str) -> str:
    text = str(text).replace("İ", "i").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def load_supplementary_groups(path: Path) -> pd.DataFrame:
    """Columns: group_id, dataset, video_id, evidence. Empty frame if the file is absent."""
    path = Path(path)
    if not path.exists():
        warnings.warn(f"{path} not found: probable re-uploads outside the codebook's G01-G13 groups will not be "
                      "kept together in train/test splits.", stacklevel=2)
        return pd.DataFrame(columns=["group_id", "dataset", "video_id", "evidence"])
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    required = {"group_id", "dataset", "video_id"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path.name} must contain columns {sorted(required)}")
    return df


def assign_split_groups(df: pd.DataFrame, supplementary: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add ``split_group`` and ``split_group_source`` columns.

    ``df`` needs: dataset, video_id, hook_text, source_clip_group (may be NaN).
    """
    out = df.copy()
    group = pd.Series([None] * len(out), index=out.index, dtype=object)
    source = pd.Series(["single video"] * len(out), index=out.index, dtype=object)

    # 1. Codebook source-clip groups (not the template marker).
    scg = out.get("source_clip_group")
    if scg is not None:
        mask = scg.notna() & (scg != TEMPLATE_GROUP_VALUE)
        group[mask] = "codebook:" + scg[mask].astype(str)
        source[mask] = "codebook §9.5 source-clip group"

    # 2. Supplementary candidate groups.
    if supplementary is not None and len(supplementary):
        key = dict(zip(zip(supplementary["dataset"], supplementary["video_id"]), supplementary["group_id"]))
        for idx, (ds, vid) in zip(out.index, zip(out["dataset"], out["video_id"])):
            if group[idx] is None and (ds, vid) in key:
                group[idx] = "supplementary:" + key[(ds, vid)]
                source[idx] = "supplementary candidate (unconfirmed)"

    # 3. Identical normalised hook text (only for rows that have text).
    has_text = out["hook_text"].notna()
    norm = out.loc[has_text, "hook_text"].map(normalise_text)
    dup_mask = norm.duplicated(keep=False)
    for idx in norm[dup_mask].index:
        if group[idx] is None:
            group[idx] = "identical-text:" + hashlib.sha1(norm[idx].encode("utf-8")).hexdigest()[:10]
            source[idx] = "identical hook text"

    # 4. Singletons.
    single = group.isna()
    group[single] = "video:" + out.loc[single, "dataset"] + ":" + out.loc[single, "video_id"]
    out["split_group"] = group
    out["split_group_source"] = source
    return out


def groups_overlap(train_groups, test_groups) -> set:
    """Groups that appear on both sides of a split (should always be empty)."""
    return set(train_groups) & set(test_groups)

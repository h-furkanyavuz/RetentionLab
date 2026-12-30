"""Checks on the real research data (skipped when the private data are absent)."""
from tests.conftest import needs_data

from src.data.taxonomy import NO_VERBAL_GAP, PRIMARY_CATEGORIES


@needs_data
def test_inventory_counts():
    from src.data.build_dataset import build_model_table
    res = build_model_table()
    t, inv = res.table, res.inventory
    assert inv["videos_total"] == 815
    assert inv["hooks_usable"] == 788
    assert sum(inv["empty_hook_text"].values()) == 27
    # Corrected validation sheets (29 Dec 2026): 12 consensus hooks, 8 unresolved disagreements.
    assert int(t["use_for_classification"].sum()) == 732
    assert inv["classification_label_source"] == {"ai_v1.0a": 720, "human_consensus": 12}
    assert inv["validation_status"] == {"A and B agree": 12, "A and B disagree (adjudication pending)": 8}
    assert inv["classification_rows"] + 48 + 8 == inv["hooks_usable"]   # + No Verbal Gap + unresolved
    assert int(t["use_for_regression"].sum()) == 788


@needs_data
def test_labels_respect_codebook():
    from src.data.build_dataset import build_model_table
    t = build_model_table().table
    labels = set(t.loc[t["use_for_classification"], "primary_label"])
    assert labels <= set(PRIMARY_CATEGORIES)
    assert NO_VERBAL_GAP not in labels           # QC flag is never a training class


@needs_data
def test_related_videos_share_split_group():
    from src.data.build_dataset import build_model_table
    t = build_model_table().table
    multi = t.groupby("split_group").size()
    assert (multi > 1).sum() > 0
    # Every codebook source-clip group maps to exactly one split group.
    cb = t.dropna(subset=["source_clip_group"])
    cb = cb[cb["source_clip_group"] != "Template (not duplicate)"]
    assert (cb.groupby("source_clip_group")["split_group"].nunique() == 1).all()

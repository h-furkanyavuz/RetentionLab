import pandas as pd

from src.data.grouping import assign_split_groups, groups_overlap
from src.models.splitting import grouped_cv, grouped_holdout


def _frame():
    return pd.DataFrame({
        "dataset": ["English"] * 6 + ["Turkish"] * 2,
        "video_id": list("abcdefgh"),
        "hook_text": ["Same hook.", "same hook.", "Other one", "Third", "Fourth", "Fifth", "Bir", "İki"],
        "source_clip_group": [None, None, "G04", None, None, None, "G04", None],
    })


def test_codebook_supplementary_and_identical_text_groups():
    supp = pd.DataFrame({"group_id": ["S01", "S01"], "dataset": ["English", "English"], "video_id": ["d", "e"]})
    g = assign_split_groups(_frame(), supp).set_index("video_id")["split_group"]
    assert g["a"] == g["b"]                      # identical text, case-insensitive
    assert g["c"] == g["g"]                      # cross-language codebook group
    assert g["d"] == g["e"]                      # supplementary re-upload
    assert g["f"] != g["d"] and g["h"].startswith("video:")


def test_group_ids_are_deterministic():
    a = assign_split_groups(_frame())["split_group"].tolist()
    b = assign_split_groups(_frame())["split_group"].tolist()
    assert a == b


def test_grouped_splits_never_share_a_group():
    n = 200
    df = pd.DataFrame({"g": [f"g{i // 3}" for i in range(n)], "y": [i % 4 for i in range(n)]})
    tr, te = grouped_holdout(df["y"], df["g"], 5, seed=1)
    assert not groups_overlap(df["g"].iloc[tr], df["g"].iloc[te])
    for tr, te in grouped_cv(5, 1).split(df, df["y"], df["g"]):
        assert not groups_overlap(df["g"].iloc[tr], df["g"].iloc[te])

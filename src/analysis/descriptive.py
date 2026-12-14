"""Aggregate, descriptive summaries of the dataset (no row-level data).

These describe associations in two specific channels. They are not causal and
do not show what a hook category "does" to retention.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.taxonomy import NO_VERBAL_GAP, PRIMARY_CATEGORIES

DURATION_BINS = [0, 15, 20, 25, 30, 35, 40, 50, 60, 90, 180, 600]


def _stats(s: pd.Series) -> dict:
    s = s.dropna().astype(float)
    if s.empty:
        return {"n": 0}
    return {"n": int(len(s)), "mean": float(s.mean()), "median": float(s.median()),
            "q25": float(s.quantile(0.25)), "q75": float(s.quantile(0.75)),
            "min": float(s.min()), "max": float(s.max())}


def working_category(df: pd.DataFrame) -> pd.Series:
    """Current working label per usable hook: classifier label, else No Verbal Gap / unresolved."""
    lab = df["primary_label"].copy()
    lab[lab.isna() & (df["ai_no_verbal_gap"].astype(str).str.lower() == "true")] = NO_VERBAL_GAP
    lab[lab.isna() & df["classification_exclusion"].astype(str).str.startswith("validation hook")] = "Unresolved (A/B disagree)"
    lab[lab.isna() & (df["classification_exclusion"].astype(str) == "No Verbal Gap (human consensus)")] = NO_VERBAL_GAP
    return lab


def dataset_summary(table: pd.DataFrame) -> dict:
    usable = table[table["use_for_regression"]].copy()
    usable["working_label"] = working_category(usable)
    out: dict = {"markets": {}, "apv_reference": {}, "apv_by_category": {}, "duration_curve": {},
                 "duration_range": {}, "category_counts": {}}
    order = list(PRIMARY_CATEGORIES) + [NO_VERBAL_GAP, "Unresolved (A/B disagree)"]
    for market, g in usable.groupby("market"):
        m = str(market)
        out["markets"][m] = {"n_hooks": int(len(g)), "apv": _stats(g["apv"]), "duration_s": _stats(g["duration_s"]),
                             "stayed_to_watch": _stats(g["stayed_to_watch"]),
                             "apv_duration_spearman": float(g["apv"].corr(g["duration_s"], method="spearman"))}
        qs = {str(q): float(g["apv"].quantile(q / 100)) for q in range(0, 101, 5)}
        out["apv_reference"][m] = {"median": float(g["apv"].median()), "q25": float(g["apv"].quantile(0.25)),
                                   "q75": float(g["apv"].quantile(0.75)), "quantiles": qs, "n": int(len(g))}
        out["duration_range"][m] = [float(g["duration_s"].min()), float(g["duration_s"].max())]
        counts = g["working_label"].value_counts()
        out["category_counts"][m] = {c: int(counts.get(c, 0)) for c in order}
        out["apv_by_category"][m] = {
            c: {"apv": _stats(g.loc[g["working_label"] == c, "apv"]),
                "stayed_to_watch": _stats(g.loc[g["working_label"] == c, "stayed_to_watch"])}
            for c in order if counts.get(c, 0) > 0
        }
        bins = pd.cut(g["duration_s"], DURATION_BINS)
        curve = []
        for interval, gg in g.groupby(bins, observed=True):
            if len(gg) >= 5:
                curve.append({"lo": float(interval.left), "hi": float(interval.right),
                              "mid": float(np.median(gg["duration_s"])), **_stats(gg["apv"])})
        out["duration_curve"][m] = curve
    return out

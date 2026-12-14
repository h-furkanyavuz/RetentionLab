"""Grouped, stratified splits so a source clip never appears on both sides."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.grouping import groups_overlap


def grouped_holdout(strata: pd.Series, groups: pd.Series, n_folds: int, seed: int):
    """Return (train_idx, test_idx) positions: one grouped stratified fold as the test set."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(strata)), strata, groups))
    assert not groups_overlap(groups.iloc[train_idx], groups.iloc[test_idx])
    return train_idx, test_idx


def grouped_cv(n_splits: int, seed: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def regression_strata(df: pd.DataFrame, n_bins: int = 4) -> pd.Series:
    """Stratify APV regression splits on market x APV quartile (within market)."""
    q = df.groupby("market")["apv"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_bins, labels=False)
    )
    return df["market"].astype(str) + "_" + q.astype(int).astype(str)


def classification_strata(df: pd.DataFrame) -> pd.Series:
    """Stratify on category; rare category/market cells fall back to the category alone."""
    return df["primary_label"].astype(str)

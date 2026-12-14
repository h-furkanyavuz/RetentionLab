"""Inter-annotator agreement statistics (pilot protocol v1.0a §7).

All functions are pure and work on two equal-length label sequences.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def raw_agreement(a, b) -> float:
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Label sequences must be non-empty and of equal length")
    return float(np.mean(a == b))


def expected_agreement(a, b, labels=None) -> float:
    """p_e = sum_k (n_Ak / N) * (n_Bk / N)."""
    a, b = list(a), list(b)
    n = len(a)
    labels = labels if labels is not None else sorted(set(a) | set(b), key=str)
    ca, cb = Counter(a), Counter(b)
    return float(sum((ca[k] / n) * (cb[k] / n) for k in labels))


def cohens_kappa(a, b) -> float:
    """Cohen's kappa; NaN when expected agreement equals 1 (kappa undefined)."""
    po = raw_agreement(a, b)
    pe = expected_agreement(a, b)
    if np.isclose(pe, 1.0):
        return float("nan")
    return float((po - pe) / (1 - pe))


def pabak(a, b) -> float:
    """Prevalence-adjusted bias-adjusted kappa for binary data: 2*p_o - 1."""
    return 2 * raw_agreement(a, b) - 1


def bootstrap_kappa_ci(a, b, n_boot: int = 2000, seed: int = 20261125, alpha: float = 0.05):
    """Percentile bootstrap CI for kappa, resampling items with replacement.

    Resamples where kappa is undefined (all labels identical) are skipped and
    counted, as the protocol's CI is only defined over valid resamples.
    """
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    rng = np.random.default_rng(seed)
    n = len(a)
    values, undefined = [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        k = cohens_kappa(a[idx], b[idx])
        if np.isnan(k):
            undefined += 1
        else:
            values.append(k)
    if not values:
        return float("nan"), float("nan"), undefined
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), undefined


def positive_specific_agreement(a, b, labels) -> pd.DataFrame:
    """PSA_k = 2 a_k / (n_Ak + n_Bk) for every label k."""
    a, b = list(a), list(b)
    rows = []
    for k in labels:
        both = sum(1 for x, y in zip(a, b) if x == k and y == k)
        na, nb = a.count(k), b.count(k)
        rows.append(
            {
                "label": k,
                "used_by_A": na,
                "used_by_B": nb,
                "both": both,
                "psa": (2 * both / (na + nb)) if (na + nb) else float("nan"),
                "interpretable": (na + nb) >= 5,
            }
        )
    return pd.DataFrame(rows)


def confusion(a, b, labels) -> pd.DataFrame:
    """Annotator A in rows, annotator B in columns (protocol §7.1)."""
    m = pd.crosstab(pd.Categorical(a, categories=labels), pd.Categorical(b, categories=labels), dropna=False)
    m.index.name, m.columns.name = "Annotator A", "Annotator B"
    return m


def disagreement_pairs(a, b) -> pd.DataFrame:
    pairs = Counter(tuple(sorted((x, y), key=str)) for x, y in zip(a, b) if x != y)
    return pd.DataFrame(
        [{"pair": f"{p[0]} ↔ {p[1]}", "count": c} for p, c in pairs.most_common()],
        columns=["pair", "count"],
    )


@dataclass
class AgreementSummary:
    n: int
    agreement: float
    kappa: float
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    undefined_resamples: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {
            "n": self.n,
            "raw_agreement": round(self.agreement, 4),
            "kappa": None if np.isnan(self.kappa) else round(self.kappa, 4),
            "kappa_95ci": None if np.isnan(self.ci_low) else [round(self.ci_low, 4), round(self.ci_high, 4)],
            "bootstrap_undefined_resamples": self.undefined_resamples,
        }
        d.update(self.extra)
        return d


def summarise(a, b, with_ci: bool = True, **kw) -> AgreementSummary:
    s = AgreementSummary(n=len(a), agreement=raw_agreement(a, b), kappa=cohens_kappa(a, b))
    if with_ci:
        s.ci_low, s.ci_high, s.undefined_resamples = bootstrap_kappa_ci(a, b, **kw)
    return s


def binary_field_agreement(a, b) -> dict:
    """Agreement statistics for a Yes/No field (secondary tags, flags)."""
    a = [bool(x) for x in a]
    b = [bool(x) for x in b]
    n = len(a)
    prevalence = (sum(a) + sum(b)) / (2 * n)
    k = cohens_kappa(a, b)
    out = {
        "n": n,
        "yes_A": int(sum(a)),
        "yes_B": int(sum(b)),
        "prevalence": round(prevalence, 4),
        "raw_agreement": round(raw_agreement(a, b), 4),
        "kappa": None if np.isnan(k) else round(k, 4),
        "kappa_note": "undefined (expected agreement = 1: both annotators gave the same answer to every item)"
        if np.isnan(k) else "",
    }
    if prevalence < 0.10 or prevalence > 0.90:
        out["pabak"] = round(pabak(a, b), 4)
    return out

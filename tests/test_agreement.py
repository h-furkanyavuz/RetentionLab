import math

import pytest
from sklearn.metrics import cohen_kappa_score

from src.analysis import agreement as ag

A = ["x", "x", "y", "y", "z", "z", "x", "y", "z", "x"]
B = ["x", "y", "y", "y", "z", "x", "x", "y", "z", "z"]


def test_raw_agreement():
    assert ag.raw_agreement(A, B) == pytest.approx(0.7)


def test_kappa_matches_sklearn():
    assert ag.cohens_kappa(A, B) == pytest.approx(cohen_kappa_score(A, B))


def test_kappa_perfect_and_degenerate():
    assert ag.cohens_kappa(A, A) == pytest.approx(1.0)
    # Both raters always use the same single label: expected agreement 1 -> kappa undefined.
    assert math.isnan(ag.cohens_kappa(["x"] * 5, ["x"] * 5))


def test_pabak():
    assert ag.pabak(["Yes", "No", "No", "No"], ["Yes", "No", "No", "Yes"]) == pytest.approx(2 * 0.75 - 1)


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    lo, hi, undefined = ag.bootstrap_kappa_ci(A, B, n_boot=500)
    k = ag.cohens_kappa(A, B)
    assert lo <= k <= hi
    assert undefined >= 0
    assert ag.bootstrap_kappa_ci(A, B, n_boot=500) == (lo, hi, undefined)


def test_confusion_totals():
    m = ag.confusion(A, B, ["x", "y", "z"])
    assert int(m.values.sum()) == len(A)
    assert int(m.values.trace()) == 7


def test_import_never_overwrites_superseded_validation_sheets():
    """The first validation submissions are kept as evidence under their own file names."""
    from src import config
    targets = {target for _, target in config.SOURCE_FILES.values()}
    assert not targets & set(config.SUPERSEDED_FILES.values())

"""Prediction API on the trained artifacts (skipped when models are not trained)."""
import pytest

from tests.conftest import needs_artifacts

from src.data.taxonomy import PRIMARY_CATEGORIES


@needs_artifacts
@pytest.mark.parametrize("hook,dur,market", [
    ("She thought her parents forgot her birthday, but they had planned something much bigger.", 28, "EN"),
    ("Eğer telefonunuz suya düşerse sakın onu pirincin içine koymayın.", 27, "TR"),
])
def test_prediction_is_well_formed(predictor, hook, dur, market):
    r = predictor.predict(hook, dur, market)
    assert r.category in PRIMARY_CATEGORIES
    assert r.category not in r.unsupported_categories
    assert set(r.probabilities) == set(PRIMARY_CATEGORIES)            # all seven always reported
    assert all(r.probabilities[c] == 0 for c in r.unsupported_categories)
    assert sum(r.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert r.confidence == max(r.probabilities.values())
    assert r.apv_low <= r.apv <= r.apv_high
    assert 20 < r.apv < 200


@needs_artifacts
@pytest.mark.parametrize("hook,market", [("This is a test hook about a dog.", "EN"),
                                         ("Bu köpek yapraklara bayılıyor.", "TR")])
def test_shorter_videos_get_higher_apv(predictor, hook, market):
    assert predictor.predict(hook, 15, market).apv > predictor.predict(hook, 60, market).apv


@needs_artifacts
def test_warnings_for_mismatch_and_extrapolation(predictor):
    r = predictor.predict("This dog loves leaves.", 170, "TR")
    assert any("English" in w for w in r.warnings)
    assert any("outside the range" in w for w in r.warnings)


@needs_artifacts
def test_predictions_are_deterministic(predictor):
    a = predictor.predict("Bu adam eski bir lastikten ne yapacak?", 30, "TR")
    b = predictor.predict("Bu adam eski bir lastikten ne yapacak?", 30, "TR")
    assert a.category == b.category and a.apv == b.apv


@needs_artifacts
@pytest.mark.parametrize("hook,market", [
    ("She thought her parents forgot her birthday, but they had planned something much bigger.", "EN"),
    ("Eğer telefonunuz suya düşerse sakın onu pirincin içine koymayın.", "TR"),
])
def test_category_terms_come_from_the_hook(predictor, hook, market):
    """Term explanations must work for whichever linear text classifier was selected."""
    r = predictor.predict(hook, 30, market)
    assert r.category_terms, "no explanatory terms returned"
    lowered = hook.lower()
    assert all(all(word in lowered for word in term.split()) for term in r.category_terms)

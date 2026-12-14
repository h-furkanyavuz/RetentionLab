import pytest

from src import config
from src.models.predict import validate_inputs
from src.models.regression import candidate_models as reg_candidates


def test_post_publication_columns_are_rejected():
    for col in ["views", "apv", "avg_view_duration_s", "stayed_to_watch", "watch_time_hours"]:
        with pytest.raises(ValueError):
            config.assert_no_leakage(["hook_text", col])


def test_allowed_features_pass():
    config.assert_no_leakage(["hook_text", "duration_s", "market"])


@pytest.mark.parametrize("market", ["EN", "TR"])
def test_every_regression_candidate_uses_only_allowed_inputs(market):
    for name, (_, cols) in reg_candidates(market).items():
        assert set(cols) <= config.ALLOWED_FEATURES, name


@pytest.mark.parametrize("hook,dur,market", [
    ("", 30, "EN"), ("   ", 30, "EN"), ("ok hook", 0, "EN"), ("ok hook", "abc", "EN"),
    ("ok hook", 30, "DE"), ("x" * 5000, 30, "EN"),
])
def test_invalid_inputs_raise(hook, dur, market):
    with pytest.raises(ValueError):
        validate_inputs(hook, dur, market)


def test_valid_input_is_normalised():
    assert validate_inputs("  Bu bir kanca.  ", "35", "TR") == ("Bu bir kanca.", 35.0, "TR")

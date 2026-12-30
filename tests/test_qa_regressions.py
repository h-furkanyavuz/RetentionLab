"""Artifact-independent regressions reproduced during the Yağız QA pass."""
import unicodedata

import pytest

from src.models.predict import validate_inputs
from src.models.text import detect_language, preprocess_en, preprocess_tr, word_count


@pytest.mark.parametrize("preprocess,hook", [
    (preprocess_tr, "IŞIK İstanbul ILIK ŞĞÜÖÇ şğüöç"),
    (preprocess_en, "This is a story about a café."),
])
def test_visually_identical_text_has_identical_preprocessing(preprocess, hook):
    assert preprocess(hook) == preprocess(unicodedata.normalize("NFD", hook))


def test_language_detection_is_canonically_equivalent():
    hook = "IŞIK İstanbul ILIK ŞĞÜÖÇ şğüöç"
    assert detect_language(hook) == detect_language(unicodedata.normalize("NFD", hook)) == "TR"


def test_word_count_is_canonically_equivalent():
    hook = "İstanbul’da ışığın gücünü ölçüyoruz."
    assert word_count(hook) == word_count(unicodedata.normalize("NFD", hook))


def test_canonical_text_has_same_api_length_limit():
    hook = "ş" * 600
    assert validate_inputs(hook, 30, "TR") == validate_inputs(unicodedata.normalize("NFD", hook), 30, "TR")


@pytest.mark.parametrize("duration,market", [
    pytest.param(10**400, "EN", id="overflowing-integer-duration"),
    pytest.param(30, [], id="unhashable-audience"),
    pytest.param(0.5, "EN", id="below-documented-duration-minimum"),
])
def test_invalid_api_values_raise_value_error(duration, market):
    with pytest.raises(ValueError):
        validate_inputs("A new discovery awaits us.", duration, market)

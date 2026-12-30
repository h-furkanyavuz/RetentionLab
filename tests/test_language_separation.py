"""The Turkish and English systems must be fully independent."""
import pandas as pd
import pytest

from tests.conftest import needs_artifacts, needs_data

from src.models.classification import candidate_models as cls_candidates
from src.models.classification import market_rows
from src.models.regression import candidate_models as reg_candidates
from src.models.text import preprocess_en, preprocess_tr


def test_turkish_lowercasing_is_locale_correct():
    assert preprocess_tr("IŞIK İstanbul") == "ışık istanbul"
    assert preprocess_en("ISTANBUL It’s") == "istanbul it's"


def _vectorizers(pipeline):
    text = pipeline.named_steps["features"].transformers[0][1]
    return [v for _, v in text.transformer_list] if hasattr(text, "transformer_list") else [text]


def test_candidates_use_language_specific_preprocessing_and_fresh_objects():
    en, tr = cls_candidates("EN"), cls_candidates("TR")
    for name in en:
        for v in _vectorizers(en[name]):
            assert v.preprocessor is preprocess_en
        for v in _vectorizers(tr[name]):
            assert v.preprocessor is preprocess_tr
        assert en[name] is not tr[name]
    # Every call builds new objects, so nothing fitted can leak between systems.
    assert cls_candidates("EN")["majority_class"] is not en["majority_class"]
    r_en, r_tr = reg_candidates("EN"), reg_candidates("TR")
    assert all(r_en[k][0] is not r_tr[k][0] for k in r_en)


def test_market_rows_never_mixes_languages():
    t = pd.DataFrame({"market": ["EN", "TR", "TR"], "use_for_classification": [True, True, False]})
    assert list(market_rows(t, "TR", "use_for_classification")["market"]) == ["TR"]
    assert list(market_rows(t, "EN", "use_for_classification")["market"]) == ["EN"]


@needs_data
def test_turkish_training_data_lack_emotional_categories():
    """Documents a data fact the app must surface: TR has no Heartwarming/Sadness labels."""
    from src.data.build_dataset import build_model_table
    t = build_model_table().table
    tr = set(t.loc[t["use_for_classification"] & (t["market"] == "TR"), "primary_label"])
    assert "Emotional / Heartwarming Curiosity" not in tr
    assert "Heartbreaking / Sadness Curiosity" not in tr


@needs_artifacts
def test_saved_systems_are_independent(predictor):
    en, tr = predictor.system("EN"), predictor.system("TR")
    assert en.classifier is not tr.classifier and en.regressor is not tr.regressor
    v_en = _fitted_vocab(en.classifier)
    v_tr = _fitted_vocab(tr.classifier)
    assert v_en != v_tr
    assert "ve" in v_tr and "ve" not in v_en          # Turkish "and"
    assert "the" in v_en and "the" not in v_tr
    assert _fitted_word_vectorizer(en.classifier).preprocessor is preprocess_en
    assert _fitted_word_vectorizer(tr.classifier).preprocessor is preprocess_tr
    assert set(tr.supported) <= set(en.supported)
    assert "Emotional / Heartwarming Curiosity" in tr.unsupported


def _fitted_word_vectorizer(classifier):
    """Word-level TF-IDF vectorizer of a fitted classifier (word-only or word + character features)."""
    text = classifier.named_steps["features"].named_transformers_["text"]
    return text.transformer_list[0][1] if hasattr(text, "transformer_list") else text


def _fitted_vocab(classifier):
    return set(_fitted_word_vectorizer(classifier).vocabulary_)


@needs_artifacts
@pytest.mark.parametrize("market", ["EN", "TR"])
def test_selected_audience_decides_which_models_answer(predictor, market, monkeypatch):
    other = "TR" if market == "EN" else "EN"

    def boom(*a, **k):
        raise AssertionError("the other audience's model was used")

    monkeypatch.setattr(predictor.system(other).classifier, "predict_proba", boom)
    monkeypatch.setattr(predictor.system(other).regressor, "predict", boom)
    r = predictor.predict("Bu adam ne yapacak? What will he do?", 30, market)
    assert r.market == market

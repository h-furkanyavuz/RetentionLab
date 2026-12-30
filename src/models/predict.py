"""Reusable prediction API (used by the Streamlit app and tests).

RetentionLab is two independent prediction systems behind one interface:

    "TR"  Turkish / Turkish audience   — models trained on Turkish hooks only
    "EN"  English / Global audience    — models trained on English hooks only

The ``market`` argument selects the system; the other system's models are never
consulted.

Example
-------
>>> from src.models.predict import RetentionLabPredictor
>>> p = RetentionLabPredictor.load()
>>> r = p.predict("Most people think X, but...", duration_s=30, market="EN")
>>> r.category, r.apv
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.taxonomy import PRIMARY_CATEGORIES
from src.models import artifacts as art
from src.models.regression import linear_contributions
from src.models.text import detect_language, word_count

MAX_HOOK_CHARS = 600
CONFIDENCE_LEVELS = ((0.60, "High"), (0.40, "Moderate"), (0.0, "Low"))
SYSTEM_LABELS = {"TR": "Turkish / Turkish audience", "EN": "English / Global audience"}
LANGUAGE_NAMES = {"TR": "Turkish", "EN": "English"}


@dataclass
class PredictionResult:
    hook_text: str
    duration_s: float
    market: str
    system: str
    category: str
    probabilities: dict
    unsupported_categories: list
    confidence: float
    confidence_level: str
    runner_up: str
    runner_up_probability: float
    category_terms: list
    apv: float
    apv_low: float
    apv_high: float
    apv_breakdown: dict | None
    reference: dict
    detected_language: str
    warnings: list = field(default_factory=list)


def confidence_level(p: float) -> str:
    for threshold, name in CONFIDENCE_LEVELS:
        if p >= threshold:
            return name
    return "Low"


def validate_inputs(hook_text: str, duration_s, market: str) -> tuple[str, float, str]:
    if hook_text is None or not str(hook_text).strip():
        raise ValueError("Please enter the hook text (the opening narration of the Short).")
    text = str(hook_text).strip()
    if len(text) > MAX_HOOK_CHARS:
        raise ValueError(f"The hook is longer than {MAX_HOOK_CHARS} characters; enter only the opening hook.")
    try:
        d = float(duration_s)
    except (TypeError, ValueError):
        raise ValueError("Duration must be a number of seconds.") from None
    if not np.isfinite(d) or d <= 0 or d > 600:
        raise ValueError("Duration must be between 1 and 600 seconds.")
    if market not in SYSTEM_LABELS:
        raise ValueError(f"Audience must be one of {sorted(SYSTEM_LABELS)}.")
    return text, d, market


class LanguageSystem:
    """One audience's classifier + regressor and the statistics needed to present their output."""

    def __init__(self, market: str, classifier, regressor, cls_metrics: dict, reg_metrics: dict):
        self.market = market
        self.classifier = classifier
        self.regressor = regressor
        self.cls_metrics = cls_metrics
        self.reg_metrics = reg_metrics
        self.reg_features = reg_metrics["features"]
        self.residual_q = reg_metrics.get("residual_quantiles_oof", {"q_low": np.nan, "q_high": np.nan})
        self.supported = list(classifier.classes_)
        self.unsupported = [c for c in PRIMARY_CATEGORIES if c not in self.supported]

    @classmethod
    def load(cls, market: str, path: Path | None = None) -> "LanguageSystem":
        return cls(
            market=market,
            classifier=art.load_model(art.CLASSIFIER_FILE, path, market=market),
            regressor=art.load_model(art.REGRESSOR_FILE, path, market=market),
            cls_metrics=art.load_json(art.CLS_METRICS_FILE, path, market=market),
            reg_metrics=art.load_json(art.REG_METRICS_FILE, path, market=market),
        )

    # ------------------------------------------------------------------ category
    def predict_category(self, hook_text: str) -> tuple[dict, list]:
        """Probabilities over all seven codebook categories (0 for categories this system never saw)."""
        X = pd.DataFrame({"hook_text": [hook_text]})
        proba = self.classifier.predict_proba(X)[0]
        classes = list(self.classifier.classes_)
        probs = {c: float(proba[classes.index(c)]) if c in classes else 0.0 for c in PRIMARY_CATEGORIES}
        probs = dict(sorted(probs.items(), key=lambda kv: -kv[1]))
        return probs, self._top_terms(X, next(iter(probs)))

    def _top_terms(self, X: pd.DataFrame, category: str, k: int = 6) -> list:
        """Words/phrases in the hook that most increased the predicted category's score."""
        est = self.classifier.named_steps.get("model")
        feats = self.classifier.named_steps.get("features")
        weights = _class_weights(est)
        if weights is None or category not in est.classes_:
            return []
        Z = feats.transform(X)
        names = feats.get_feature_names_out()
        coef = weights[list(est.classes_).index(category)]
        z = Z.tocsr() if hasattr(Z, "tocsr") else Z
        contrib = z.data * coef[z.indices]
        rows = [(_word_term(names[i]), c) for i, c in zip(z.indices, contrib) if c > 0]
        rows = [(t, c) for t, c in rows if t is not None]
        rows.sort(key=lambda r: -r[1])
        return [t for t, _ in rows[:k]]

    # ------------------------------------------------------------------ APV
    def predict_apv(self, hook_text: str, duration_s: float) -> tuple[float, float, float, dict | None]:
        X = pd.DataFrame({"hook_text": [hook_text], "duration_s": [duration_s]})[self.reg_features]
        apv = float(self.regressor.predict(X)[0])
        breakdown = None
        contrib = linear_contributions(self.regressor, X)
        if contrib is not None:
            row = contrib.iloc[0]
            uses_text = "hook_text" in self.reg_features
            breakdown = {
                "duration": float(row.get("intercept", 0.0) + row.get("duration", 0.0)),
                "hook_wording": float(row.get("hook_wording", 0.0) + row.get("hook_length", 0.0)) if uses_text else None,
            }
        return apv, apv + self.residual_q["q_low"], apv + self.residual_q["q_high"], breakdown


class RetentionLabPredictor:
    """Routes each request to the selected audience's independent system."""

    def __init__(self, systems: dict, metadata: dict, summary: dict):
        self.systems = systems
        self.metadata = metadata
        self.summary = summary

    @classmethod
    def load(cls, path: Path | None = None) -> "RetentionLabPredictor":
        meta = art.load_json(art.METADATA_FILE, path)
        if not meta:
            raise FileNotFoundError("Model metadata missing. Train the models first: python -m scripts.train_models")
        return cls(
            systems={m: LanguageSystem.load(m, path) for m in SYSTEM_LABELS},
            metadata=meta,
            summary=art.load_json(art.SUMMARY_FILE, path),
        )

    def system(self, market: str) -> LanguageSystem:
        return self.systems[market]

    def predict(self, hook_text: str, duration_s, market: str) -> PredictionResult:
        text, dur, market = validate_inputs(hook_text, duration_s, market)
        sys_ = self.systems[market]
        warnings = []
        lang = detect_language(text)
        if lang != "unknown" and lang != market:
            warnings.append(
                f"The hook looks {LANGUAGE_NAMES[lang]}, but the {SYSTEM_LABELS[market]} models were trained only on "
                f"{LANGUAGE_NAMES[market]} hooks, so most of its words are unknown to them. Switch the audience to "
                f"{SYSTEM_LABELS[lang]} if this Short is for that audience."
            )
        if word_count(text) < 4:
            warnings.append("Very short hook: there is little text for the models to work with.")
        lo, hi = self.summary.get("duration_range", {}).get(market, [None, None])
        if lo is not None and not (lo <= dur <= hi):
            warnings.append(
                f"Duration {dur:.0f}s is outside the range seen in the {LANGUAGE_NAMES[market]} training data "
                f"({lo:.0f}-{hi:.0f}s); the APV estimate is an extrapolation."
            )
        probs, terms = sys_.predict_category(text)
        items = list(probs.items())
        apv, apv_lo, apv_hi, breakdown = sys_.predict_apv(text, dur)
        ref = self.summary.get("apv_reference", {}).get(market, {})
        if ref:
            ref = dict(ref)
            ref["percentile_of_estimate"] = _percentile(apv, ref.get("quantiles", {}))
        return PredictionResult(
            hook_text=text, duration_s=dur, market=market, system=SYSTEM_LABELS[market],
            category=items[0][0], probabilities=probs, unsupported_categories=sys_.unsupported,
            confidence=items[0][1], confidence_level=confidence_level(items[0][1]),
            runner_up=items[1][0], runner_up_probability=items[1][1], category_terms=terms,
            apv=apv, apv_low=apv_lo, apv_high=apv_hi, apv_breakdown=breakdown,
            reference=ref, detected_language=lang, warnings=warnings,
        )


def _class_weights(est):
    """Per-class linear term weights of a fitted text classifier, or None if it has none.

    Logistic regression: its coefficients. Complement Naive Bayes: its feature weights
    centred across the classes, so that a positive value means the term favours this
    category over the others (the raw weights are all positive).
    """
    if hasattr(est, "coef_"):
        return est.coef_
    if hasattr(est, "feature_log_prob_"):
        w = np.asarray(est.feature_log_prob_)
        return w - w.mean(axis=0, keepdims=True)
    return None


def _word_term(feature_name: str) -> str | None:
    """Readable word/phrase for a word-level TF-IDF feature; None for character n-grams."""
    if "__char__" in feature_name:
        return None
    if "__word__" in feature_name:
        return feature_name.split("__word__")[-1]
    return feature_name.split("__", 1)[-1]      # word-only vectorizer: "text__<term>"


def _percentile(value: float, quantiles: dict) -> float | None:
    """Approximate percentile of ``value`` among training videos, from stored quantiles."""
    if not quantiles:
        return None
    qs = sorted((float(k), float(v)) for k, v in quantiles.items())
    ps, vs = [q for q, _ in qs], [v for _, v in qs]
    return float(np.interp(value, vs, ps, left=0.0, right=100.0))

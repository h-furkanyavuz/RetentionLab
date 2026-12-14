"""Feature builders. Only pre-publication inputs are allowed (see config.ALLOWED_FEATURES).

RetentionLab trains two fully separate systems, one per audience:

* ``TR`` (Turkish / Turkish audience) — trained only on the Turkish channel's hooks
* ``EN`` (English / Global audience) — trained only on the English channel's hooks

Every builder below takes the market code and returns a *new, unfitted* object
with that language's preprocessing, so no vectorizer, vocabulary or fitted
pipeline is ever shared between the two languages.

Inputs per system: ``hook_text`` (original language, never translated) and
``duration_s`` (planned duration). The market is not a feature inside a system;
it selects which system is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import SplineTransformer

from src.models.text import PREPROCESSORS, word_count

DURATION_CLIP = (5.0, 180.0)  # YouTube Shorts length range used for features
MARKETS = ("EN", "TR")


def _pre(market: str):
    if market not in PREPROCESSORS:
        raise ValueError(f"Unknown market {market!r}; expected one of {MARKETS}")
    return PREPROCESSORS[market]


def word_tfidf(market: str, min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=_pre(market), analyzer="word", ngram_range=(1, 2), min_df=min_df,
        sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
    )


def char_tfidf(market: str, min_df: int = 2) -> TfidfVectorizer:
    """Character n-grams inside word boundaries. Useful for Turkish, where one stem appears with
    many suffixes (gör-, görmüş, görünce ...), and for English spelling/ASR variants."""
    return TfidfVectorizer(
        preprocessor=_pre(market), analyzer="char_wb", ngram_range=(2, 5), min_df=min_df,
        sublinear_tf=True, max_features=30000,
    )


def word_char_union(market: str) -> FeatureUnion:
    return FeatureUnion([("word", word_tfidf(market)), ("char", char_tfidf(market))])


class TextStats(BaseEstimator, TransformerMixin):
    """Simple wording statistics: log word count, characters per word, question mark."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = pd.Series(np.asarray(X).ravel()).astype(str)
        wc = texts.map(word_count).clip(lower=1)
        return np.column_stack([
            np.log1p(wc),
            texts.str.len() / wc,
            texts.str.contains(r"\?").astype(float),
        ])

    def get_feature_names_out(self, input_features=None):
        return np.array(["log_word_count", "chars_per_word", "has_question_mark"])


class DurationSpline(BaseEstimator, TransformerMixin):
    """Cubic spline basis of log duration (clipped to the Shorts range).

    Retention falls non-linearly with length (short Shorts are replayed), so a
    smooth curve fits better than a straight line. Input: ``duration_s`` column.
    """

    def __init__(self, n_knots: int = 5, degree: int = 3):
        self.n_knots = n_knots
        self.degree = degree

    @staticmethod
    def _log_duration(X):
        d = pd.to_numeric(pd.DataFrame(X).iloc[:, 0], errors="coerce").to_numpy(dtype=float)
        return np.log(np.clip(d, *DURATION_CLIP)).reshape(-1, 1)

    def fit(self, X, y=None):
        self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=self.degree, extrapolation="linear",
                                         include_bias=False)
        self.spline_.fit(self._log_duration(X))
        return self

    def transform(self, X):
        return self.spline_.transform(self._log_duration(X))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"dur_spline_{i}" for i in range(self.spline_.n_features_out_)])


def log_duration(X):
    """Plain log duration column (for tree models)."""
    return DurationSpline._log_duration(X)

"""Hook-category classifier, trained separately for each audience.

``train_classifier(table, market)`` uses only that market's hooks: the Turkish
model never sees an English hook and vice versa, and each gets its own,
freshly constructed vectorizers with language-specific preprocessing.

Training labels are Claude's preliminary codebook-v1.0a labels, replaced by the
human consensus label for validation hooks where both annotators agree. No
Verbal Gap hooks and unresolved validation disagreements are excluded (see
src/data/build_dataset.py). Scores therefore estimate agreement with the
*current working labels*, not with validated human ground truth.

A model can only predict categories that occur in its training data. The
Turkish data contain no Heartwarming or Sadness hooks, so the Turkish model
covers the five categories it has examples of; this is reported, not hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from src import config
from src.data.taxonomy import PRIMARY_CATEGORIES
from src.models import evaluation as ev
from src.models.features import word_char_union, word_tfidf
from src.models.splitting import classification_strata, grouped_cv, grouped_holdout

FEATURES = ["hook_text"]
ALL_LABELS = list(PRIMARY_CATEGORIES)


def _text_block(vectorizer) -> ColumnTransformer:
    return ColumnTransformer([("text", vectorizer, "hook_text")])


def candidate_models(market: str) -> dict[str, Pipeline]:
    """Candidates sized for ~300 training hooks. Every call builds new, unfitted objects."""
    c: dict[str, Pipeline] = {
        "majority_class": Pipeline([("features", _text_block(word_tfidf(market))),
                                    ("model", DummyClassifier(strategy="most_frequent"))]),
    }
    for C in (1.0, 5.0, 20.0):
        c[f"tfidf_word_logreg_balanced_C{C:g}"] = Pipeline([
            ("features", _text_block(word_tfidf(market))),
            ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=5000)),
        ])
        c[f"tfidf_word_char_logreg_balanced_C{C:g}"] = Pipeline([
            ("features", _text_block(word_char_union(market))),
            ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=5000)),
        ])
        c[f"tfidf_word_char_logreg_unweighted_C{C:g}"] = Pipeline([
            ("features", _text_block(word_char_union(market))),
            ("model", LogisticRegression(C=C, max_iter=5000)),
        ])
    for alpha in (0.1, 0.3, 1.0):
        c[f"tfidf_word_char_complement_nb_a{alpha:g}"] = Pipeline([
            ("features", _text_block(word_char_union(market))),
            ("model", ComplementNB(alpha=alpha)),
        ])
    return c


def cross_val_predict_grouped(model, X, y, groups, strata, n_splits, seed):
    """Out-of-fold predictions (labels and probabilities over ALL_LABELS)."""
    pred = np.empty(len(y), dtype=object)
    proba = np.full((len(y), len(ALL_LABELS)), np.nan)
    for tr, te in grouped_cv(n_splits, seed).split(X, strata, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred[te] = m.predict(X.iloc[te])
        if hasattr(m, "predict_proba"):
            p = m.predict_proba(X.iloc[te])
            cols = [ALL_LABELS.index(c) for c in m.classes_]
            proba[np.ix_(te, cols)] = p
    return pred, proba


@dataclass
class ClassificationResult:
    market: str
    supported_labels: list
    unsupported_labels: list
    selected: str
    final_model: Pipeline
    cv_table: pd.DataFrame
    test_metrics: dict
    test_metrics_all_candidates: pd.DataFrame
    test_per_class: pd.DataFrame
    test_confusion: pd.DataFrame
    oof_metrics: dict
    oof_per_class: pd.DataFrame
    oof_confusion: pd.DataFrame
    oof_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    human_check: dict = field(default_factory=dict)
    split_info: dict = field(default_factory=dict)


def market_rows(table: pd.DataFrame, market: str, flag: str) -> pd.DataFrame:
    """Rows of one market only. Raises if anything from the other market slips through."""
    data = table[table[flag] & (table["market"] == market)].reset_index(drop=True)
    assert set(data["market"]) == {market}, "training data must come from one market only"
    return data


def train_classifier(table: pd.DataFrame, market: str, seed: int = config.RANDOM_STATE,
                     log=print) -> ClassificationResult:
    config.assert_no_leakage(FEATURES)
    data = market_rows(table, market, "use_for_classification")
    X, y, groups = data[FEATURES], data["primary_label"], data["split_group"]
    strata = classification_strata(data)
    labels = [c for c in ALL_LABELS if c in set(y)]          # categories this market can learn
    missing = [c for c in ALL_LABELS if c not in labels]
    tag = f"[classifier {market}]"
    if missing:
        log(f"{tag} no training examples for: {', '.join(missing)} (cannot be predicted)")

    # 1. Fixed grouped hold-out test set (~20 %), never used for model selection.
    tr_idx, te_idx = grouped_holdout(strata, groups, config.TEST_FRACTION_FOLDS, seed)
    Xtr, ytr, gtr, str_ = X.iloc[tr_idx], y.iloc[tr_idx], groups.iloc[tr_idx], strata.iloc[tr_idx]
    Xte, yte = X.iloc[te_idx], y.iloc[te_idx]
    log(f"{tag} train {len(tr_idx)} / test {len(te_idx)} hooks")

    # 2. Model selection by grouped 5-fold CV on the training portion (macro-F1 over supported labels).
    cands = candidate_models(market)
    rows = []
    for name, model in cands.items():
        pred, _ = cross_val_predict_grouped(model, Xtr.reset_index(drop=True), ytr.reset_index(drop=True),
                                            gtr.reset_index(drop=True), str_.reset_index(drop=True),
                                            config.N_SPLITS, seed)
        m = ev.classification_metrics(ytr, pred, labels)
        rows.append({"model": name, **{f"cv_{k}": v for k, v in m.items() if k != "n"}})
        log(f"  cv {name:45s} macroF1={m['macro_f1']:.3f} acc={m['accuracy']:.3f}")
    cv_table = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
    selected = cv_table.loc[cv_table["model"] != "majority_class", "model"].iloc[0]
    log(f"{tag} selected {selected}")

    # 3. Hold-out evaluation (all candidates reported, selection already fixed).
    test_rows, fitted_sel = [], None
    for name, model in cands.items():
        fm = clone(model).fit(Xtr, ytr)
        test_rows.append({"model": name, **ev.classification_metrics(yte, fm.predict(Xte), labels)})
        if name == selected:
            fitted_sel = fm
    test_all = pd.DataFrame(test_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    yhat = fitted_sel.predict(Xte)
    test_pred = data.iloc[te_idx][["dataset", "market", "video_id", "primary_label", "label_source"]].copy()
    test_pred["predicted"] = yhat
    test_pred["confidence"] = fitted_sel.predict_proba(Xte).max(axis=1)

    # 4. Out-of-fold predictions on all of this market's labelled hooks.
    oof_pred, oof_proba = cross_val_predict_grouped(cands[selected], X, y, groups, strata, config.N_SPLITS, seed)
    oof = data[["dataset", "market", "video_id", "primary_label", "label_source"]].copy()
    oof["predicted"] = oof_pred
    oof["confidence"] = np.nanmax(oof_proba, axis=1)

    # 5. Human-reference spot check (this market's validation hooks only).
    human = _human_reference_check(table, market, cands[selected])

    # 6. Final model on all of this market's labelled hooks.
    final = clone(cands[selected]).fit(X, y)
    return ClassificationResult(
        market=market, supported_labels=labels, unsupported_labels=missing,
        selected=selected, final_model=final, cv_table=cv_table,
        test_metrics=ev.classification_metrics(yte, yhat, labels),
        test_metrics_all_candidates=test_all,
        test_per_class=ev.per_class_report(yte, yhat, ALL_LABELS),
        test_confusion=ev.confusion_df(yte, yhat, labels),
        oof_metrics=ev.classification_metrics(y, oof_pred, labels),
        oof_per_class=ev.per_class_report(y, oof_pred, ALL_LABELS),
        oof_confusion=ev.confusion_df(y, oof_pred, labels),
        oof_predictions=oof, test_predictions=test_pred, human_check=human,
        split_info={"train": int(len(tr_idx)), "test": int(len(te_idx)), "total": int(len(data)),
                    "label_counts": y.value_counts().to_dict(),
                    "train_label_counts": ytr.value_counts().to_dict(),
                    "test_label_counts": yte.value_counts().to_dict()},
    )


def _human_reference_check(table: pd.DataFrame, market: str, model) -> dict:
    mk = table["market"] == market
    val = table[mk & table["human_a"].notna()]
    if val.empty:
        return {}
    held_groups = set(val["split_group"])
    train = table[mk & table["use_for_classification"] & ~table["split_group"].isin(held_groups)]
    m = clone(model).fit(train[FEATURES], train["primary_label"])
    pred = m.predict(val[FEATURES])
    agree = (val["human_a"] == val["human_b"]).to_numpy()
    return {
        "n_validation_hooks": int(len(val)),
        "n_training_hooks": int(len(train)),
        "match_annotator_A": float(np.mean(pred == val["human_a"])),
        "match_annotator_B": float(np.mean(pred == val["human_b"])),
        "n_consensus": int(agree.sum()),
        "match_consensus": float(np.mean(pred[agree] == val.loc[agree, "human_a"])) if agree.any() else None,
        "note": ("Model retrained without this market's validation hooks and their split groups. "
                 "The classifier can never output No Verbal Gap, so NVG labels always count as misses."),
    }

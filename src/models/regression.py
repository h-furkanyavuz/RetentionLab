"""APV regression, trained separately for each audience: (hook text, duration) -> APV.

``train_regressor(table, market)`` uses only that market's videos, with that
language's text preprocessing; no fitted object is shared between markets.

Only pre-publication inputs are used (``config.assert_no_leakage``). APV is the
target. Average view duration is excluded because APV = average view duration
/ duration (it is the target in seconds); views, watch time, Stayed to watch
and engagement counts are post-publication outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.models import evaluation as ev
from src.models.classification import market_rows
from src.models.features import DurationSpline, TextStats, log_duration, word_char_union, word_tfidf
from src.models.splitting import grouped_cv, grouped_holdout, regression_strata

FEATURES_FULL = ["hook_text", "duration_s"]
INTERVAL_QUANTILES = (0.10, 0.90)  # ~80 % empirical range

# Complexity rank used by the one-standard-error selection rule (lower = simpler).
COMPLEXITY = {
    "baseline_mean": 0,
    "ridge_duration": 1,
    "random_forest_duration": 2,
    "ridge_text_duration": 3,
    "random_forest_text_svd_duration": 4,
}


def complexity(name: str) -> int:
    for prefix, rank in sorted(COMPLEXITY.items(), key=lambda kv: -len(kv[0])):
        if name.startswith(prefix):
            return rank
    return 99


def _text_pipeline(market: str, alpha: float, text_weight: float) -> Pipeline:
    """Ridge on the duration spline plus TF-IDF hook wording.

    ``text_weight`` scales the text block before the shared Ridge penalty, which is
    equivalent to a stronger penalty on wording than on duration.
    """
    return Pipeline([
        ("features", ColumnTransformer(
            [
                ("duration", DurationSpline(), ["duration_s"]),
                ("hook_wording", word_char_union(market), "hook_text"),
                ("hook_length", Pipeline([("stats", TextStats()), ("scale", StandardScaler())]), "hook_text"),
            ],
            transformer_weights={"duration": 1.0, "hook_wording": text_weight, "hook_length": text_weight},
        )),
        ("model", Ridge(alpha=alpha)),
    ])


def candidate_models(market: str) -> dict[str, tuple[Pipeline, list[str]]]:
    """name -> (pipeline, feature columns). Every call builds new, unfitted objects."""
    c: dict[str, tuple[Pipeline, list[str]]] = {
        "baseline_mean": (Pipeline([("model", DummyRegressor())]), ["duration_s"]),
    }
    for a in (0.3, 3.0):
        c[f"ridge_duration_a{a:g}"] = (Pipeline([
            ("features", ColumnTransformer([("duration", DurationSpline(), ["duration_s"])])),
            ("model", Ridge(alpha=a))]), ["duration_s"])
    for w in (0.1, 0.3, 1.0):
        c[f"ridge_text_duration_w{w:g}_a0.3"] = (_text_pipeline(market, 0.3, w), FEATURES_FULL)
    c["random_forest_duration"] = (Pipeline([
        ("features", ColumnTransformer([("duration", FunctionTransformer(log_duration), ["duration_s"])])),
        ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=0, n_jobs=-1))]),
        ["duration_s"])
    c["random_forest_text_svd_duration"] = (Pipeline([
        ("features", ColumnTransformer([
            ("duration", FunctionTransformer(log_duration), ["duration_s"]),
            ("hook_wording", Pipeline([("tfidf", word_tfidf(market)),
                                       ("svd", TruncatedSVD(n_components=30, random_state=0))]), "hook_text"),
            ("hook_length", TextStats(), "hook_text"),
        ])),
        ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.33,
                                        random_state=0, n_jobs=-1))]), FEATURES_FULL)
    for _, cols in c.values():
        config.assert_no_leakage(cols)
    return c


def oof_predict(model, X, y, groups, strata, n_splits, seed, return_folds: bool = False):
    pred = np.full(len(y), np.nan)
    fold = np.full(len(y), -1)
    for k, (tr, te) in enumerate(grouped_cv(n_splits, seed).split(X, strata, groups)):
        pred[te] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        fold[te] = k
    return (pred, fold) if return_folds else pred


def select_one_se(cv: pd.DataFrame) -> str:
    """Simplest candidate whose CV MAE is within one standard error of the best (Hastie et al.)."""
    best = cv.sort_values("cv_mae").iloc[0]
    eligible = cv[cv["cv_mae"] <= best["cv_mae"] + best["cv_mae_se"]].copy()
    eligible["complexity"] = eligible["model"].map(complexity)
    return eligible.sort_values(["complexity", "cv_mae"]).iloc[0]["model"]


def residual_quantiles(df: pd.DataFrame, pred_col: str) -> dict:
    """Residual quantiles (actual - predicted) used for the app's range."""
    r = df["apv"] - df[pred_col]
    return {"q_low": float(r.quantile(INTERVAL_QUANTILES[0])), "q_high": float(r.quantile(INTERVAL_QUANTILES[1])),
            "mae": float(r.abs().mean()), "n": int(len(df))}


@dataclass
class RegressionResult:
    market: str
    selected: str
    selected_features: list
    final_model: Pipeline
    cv_table: pd.DataFrame
    test_table: pd.DataFrame
    test_metrics: dict
    test_predictions: pd.DataFrame
    interval_coverage_test: dict
    oof_metrics: dict
    oof_predictions: pd.DataFrame
    residual_q: dict
    text_ablation: dict = field(default_factory=dict)
    split_info: dict = field(default_factory=dict)


def train_regressor(table: pd.DataFrame, market: str, seed: int = config.RANDOM_STATE,
                    log=print) -> RegressionResult:
    data = market_rows(table, market, "use_for_regression")
    y, groups = data["apv"].astype(float), data["split_group"]
    strata = regression_strata(data)
    tr_idx, te_idx = grouped_holdout(strata, groups, config.TEST_FRACTION_FOLDS, seed)
    train, test = data.iloc[tr_idx].reset_index(drop=True), data.iloc[te_idx].reset_index(drop=True)
    tag = f"[regression {market}]"
    log(f"{tag} train {len(train)} / test {len(test)} videos")

    cands = candidate_models(market)
    rows, test_rows, fitted = [], [], {}
    for name, (model, cols) in cands.items():
        pred, folds = oof_predict(model, train[cols], train["apv"], train["split_group"],
                                  regression_strata(train), config.N_SPLITS, seed, return_folds=True)
        m = ev.regression_metrics(train["apv"], pred)
        fold_mae = pd.Series(np.abs(train["apv"] - pred)).groupby(folds).mean()
        rows.append({"model": name, "features": ", ".join(cols), "complexity": complexity(name),
                     "cv_mae": m["mae"], "cv_mae_se": float(fold_mae.std(ddof=1) / np.sqrt(len(fold_mae))),
                     "cv_rmse": m["rmse"], "cv_r2": m["r2"]})
        log(f"  cv {name:40s} MAE={m['mae']:.2f} R2={m['r2']:.3f}")
        fm = clone(model).fit(train[cols], train["apv"])
        fitted[name] = fm
        tm = ev.regression_metrics(test["apv"], fm.predict(test[cols]))
        test_rows.append({"model": name, **{k: tm[k] for k in ("mae", "rmse", "r2")}})
    cv_table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    test_table = pd.DataFrame(test_rows).set_index("model").loc[cv_table["model"]].reset_index()
    selected = select_one_se(cv_table)
    best_by_mae = cv_table["model"].iloc[0]
    sel_model, sel_cols = cands[selected]
    log(f"{tag} lowest CV MAE: {best_by_mae}; selected by one-SE rule: {selected}")

    # Hold-out predictions + interval coverage (quantiles from training OOF residuals).
    train_oof = oof_predict(sel_model, train[sel_cols], train["apv"], train["split_group"],
                            regression_strata(train), config.N_SPLITS, seed)
    q_train = residual_quantiles(train.assign(pred=train_oof), "pred")
    test_pred = test[["dataset", "market", "video_id", "duration_s", "apv"]].copy()
    test_pred["pred"] = fitted[selected].predict(test[sel_cols])
    inside = ((test_pred["apv"] >= test_pred["pred"] + q_train["q_low"])
              & (test_pred["apv"] <= test_pred["pred"] + q_train["q_high"]))
    coverage = {"nominal": INTERVAL_QUANTILES[1] - INTERVAL_QUANTILES[0], "observed": float(inside.mean())}

    # OOF over all of this market's data for the final residual range and the performance page.
    oof = oof_predict(sel_model, data[sel_cols], y, groups, strata, config.N_SPLITS, seed)
    oof_df = data[["dataset", "market", "video_id", "duration_s", "apv"]].assign(pred=oof)

    final = clone(sel_model).fit(data[sel_cols], y)
    return RegressionResult(
        market=market, selected=selected, selected_features=sel_cols, final_model=final, cv_table=cv_table,
        test_table=test_table, test_metrics=ev.regression_metrics(test_pred["apv"], test_pred["pred"]),
        test_predictions=test_pred, interval_coverage_test=coverage,
        oof_metrics=ev.regression_metrics(oof_df["apv"], oof_df["pred"]), oof_predictions=oof_df,
        residual_q=residual_quantiles(oof_df, "pred"), text_ablation=_text_ablation(cv_table),
        split_info={"train": int(len(train)), "test": int(len(test)), "total": int(len(data)),
                    "selection_rule": "one-standard-error rule on grouped 5-fold CV MAE (simplest model within 1 SE)",
                    "lowest_cv_mae_model": best_by_mae},
    )


def _text_ablation(cv: pd.DataFrame) -> dict:
    """Best CV MAE per model family: does hook wording add anything beyond duration?"""
    def best(prefix):
        sub = cv[cv["model"].str.startswith(prefix)]
        return None if sub.empty else sub.sort_values("cv_mae").iloc[0][["model", "cv_mae", "cv_mae_se", "cv_r2"]].to_dict()
    return {
        "mean_only": best("baseline_mean"),
        "duration_only": best("ridge_duration"),
        "duration_random_forest": best("random_forest_duration"),
        "text_and_duration": best("ridge_text_duration"),
        "text_and_duration_random_forest": best("random_forest_text_svd_duration"),
    }


def linear_contributions(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame | None:
    """Additive decomposition of a Ridge pipeline prediction into feature blocks.

    Returns one row per input with columns: intercept, <block names>..., prediction.
    None if the final estimator is not linear.
    """
    est = model.named_steps.get("model")
    feats = model.named_steps.get("features")
    if not hasattr(est, "coef_") or feats is None:
        return None
    Z = feats.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    coef = np.asarray(est.coef_).ravel()
    out = {"intercept": np.full(len(X), float(est.intercept_))}
    for name, sl in feats.output_indices_.items():
        if sl.stop > sl.start:
            out[name] = Z[:, sl] @ coef[sl]
    df = pd.DataFrame(out)
    df["prediction"] = df.sum(axis=1)
    return df

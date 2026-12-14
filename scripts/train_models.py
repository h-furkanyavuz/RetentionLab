"""Train, evaluate and save the two independent RetentionLab systems.

    TR  Turkish / Turkish audience     — Turkish hooks only
    EN  English / Global audience      — English hooks only

Each system has its own hook-category classifier and APV regressor, built from
freshly constructed pipelines with language-specific preprocessing. The two
datasets are never combined and no vectorizer or fitted model is shared.

Usage:
    python -m scripts.train_models

Requires data/processed/hooks_model_table.csv (python -m scripts.prepare_data).
Writes models/artifacts/{EN,TR}/* and models/artifacts/*.json (git-ignored),
reports/figures/* (git-ignored) and docs/MODEL_RESULTS.md (metrics only).
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import sklearn

from src import config
from src.analysis.descriptive import dataset_summary
from src.data.build_dataset import load_model_table
from src.data.taxonomy import CODEBOOK_VERSION
from src.models import artifacts as art
from src.models.classification import FEATURES as CLS_FEATURES
from src.models.classification import ClassificationResult, train_classifier
from src.models.regression import RegressionResult, train_regressor
from scripts.report import write_figures, write_model_results

SYSTEMS = {"TR": "Turkish / Turkish audience", "EN": "English / Global audience"}
LEGACY_FILES = [art.CLASSIFIER_FILE, art.REGRESSOR_FILE, art.CLS_METRICS_FILE, art.REG_METRICS_FILE,
                "classification_test_predictions.csv", "classification_oof_predictions.csv",
                "regression_test_predictions.csv", "regression_oof_predictions.csv"]


def classification_metrics(cls: ClassificationResult) -> dict:
    return {
        "market": cls.market,
        "selected_model": cls.selected,
        "supported_labels": cls.supported_labels,
        "unsupported_labels": cls.unsupported_labels,
        "split": cls.split_info,
        "cv_model_selection": cls.cv_table.to_dict(orient="records"),
        "test": cls.test_metrics,
        "test_all_candidates": cls.test_metrics_all_candidates.to_dict(orient="records"),
        "test_per_class": cls.test_per_class.to_dict(orient="records"),
        "test_confusion": {"labels": list(cls.test_confusion.index), "matrix": cls.test_confusion.values.tolist()},
        "oof": cls.oof_metrics,
        "oof_per_class": cls.oof_per_class.to_dict(orient="records"),
        "oof_confusion": {"labels": list(cls.oof_confusion.index), "matrix": cls.oof_confusion.values.tolist()},
        "human_reference_check": cls.human_check,
    }


def regression_metrics(reg: RegressionResult) -> dict:
    return {
        "market": reg.market,
        "selected_model": reg.selected,
        "features": reg.selected_features,
        "split": reg.split_info,
        "cv_model_selection": reg.cv_table.to_dict(orient="records"),
        "test_all_candidates": reg.test_table.to_dict(orient="records"),
        "test": reg.test_metrics,
        "interval_coverage_test": reg.interval_coverage_test,
        "oof": reg.oof_metrics,
        "residual_quantiles_oof": reg.residual_q,
        "text_ablation_cv": reg.text_ablation,
    }


def vocabulary_info(cls: ClassificationResult) -> dict:
    """Vocabulary sizes of the system's own fitted vectorizers (evidence of separation)."""
    out = {}
    text = cls.final_model.named_steps["features"].named_transformers_["text"]
    parts = text.transformer_list if hasattr(text, "transformer_list") else [("word", text)]
    for name, vec in parts:
        out[name] = len(vec.vocabulary_)
    out["preprocessor"] = parts[0][1].preprocessor.__name__
    return out


def main() -> None:
    t0 = time.time()
    table = load_model_table()
    for f in LEGACY_FILES:  # single-model layout from before the per-language split
        (config.ARTIFACTS_DIR / f).unlink(missing_ok=True)

    results, systems_meta = {}, {}
    for market, label in SYSTEMS.items():
        print(f"\n===== {market}: {label} =====")
        cls = train_classifier(table, market)
        reg = train_regressor(table, market)
        cm, rm = classification_metrics(cls), regression_metrics(reg)

        art.save_model(cls.final_model, art.CLASSIFIER_FILE, market=market)
        art.save_model(reg.final_model, art.REGRESSOR_FILE, market=market)
        art.save_json(cm, art.CLS_METRICS_FILE, market=market)
        art.save_json(rm, art.REG_METRICS_FILE, market=market)
        art.save_table(cls.test_predictions, "classification_test_predictions.csv", market=market)
        art.save_table(cls.oof_predictions, "classification_oof_predictions.csv", market=market)
        art.save_table(reg.test_predictions, "regression_test_predictions.csv", market=market)
        art.save_table(reg.oof_predictions, "regression_oof_predictions.csv", market=market)

        results[market] = {"cls": cls, "reg": reg, "cls_metrics": cm, "reg_metrics": rm}
        systems_meta[market] = {
            "label": label,
            "dataset": config.MARKET_LABELS[market],
            "classification": {"model": cls.selected, "features": CLS_FEATURES,
                               "n_training_rows": cls.split_info["total"],
                               "supported_labels": cls.supported_labels,
                               "unsupported_labels": cls.unsupported_labels,
                               "vocabulary": vocabulary_info(cls)},
            "regression": {"model": reg.selected, "features": reg.selected_features, "target": "apv",
                           "n_training_rows": reg.split_info["total"]},
        }

    # The two systems must not share any fitted object.
    en, tr = results["EN"]["cls"].final_model, results["TR"]["cls"].final_model
    assert en is not tr and en.named_steps["features"] is not tr.named_steps["features"]

    summary = dataset_summary(table)
    inv_path = config.INVENTORY_FILE
    summary["inventory"] = json.loads(inv_path.read_text(encoding="utf-8")) if inv_path.exists() else {}
    val_path = config.VALIDATION_REPORT_DIR / "agreement.json"
    if val_path.exists():
        v = json.loads(val_path.read_text(encoding="utf-8"))
        summary["validation"] = {k: v[k] for k in ("primary_combined", "primary_by_language",
                                                   "primary_disagreement_pairs", "claude_comparison") if k in v}
        summary["validation"]["n_disagreements"] = len(v.get("primary_disagreements", []))
    art.save_json(summary, art.SUMMARY_FILE)

    manifest = config.RAW_DIR / "MANIFEST.json"
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "codebook_version": CODEBOOK_VERSION,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "random_state": config.RANDOM_STATE,
        "design": "two independent systems (TR, EN); datasets never combined; no shared vectorizers or pipelines",
        "label_policy": "AI v1.0a labels; human A=B consensus for validation hooks; "
                        "No Verbal Gap and unresolved A/B disagreements excluded",
        "systems": systems_meta,
        "input_files": json.loads(manifest.read_text(encoding="utf-8"))["files"] if manifest.exists() else {},
    }
    art.save_json(meta, art.METADATA_FILE)

    write_figures(results)
    write_model_results(results, meta, summary)
    print(f"\nDone in {time.time() - t0:.0f}s. Artifacts in {config.ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

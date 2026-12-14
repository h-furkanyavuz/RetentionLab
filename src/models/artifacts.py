"""Save / load trained pipelines and their evaluation outputs.

Layout (git-ignored)::

    models/artifacts/
        metadata.json            build info for both systems
        dataset_summary.json     descriptive statistics (aggregates)
        EN/                      English / Global audience system
            classifier.joblib  regressor.joblib  metrics_*.json  *_predictions.csv
        TR/                      Turkish / Turkish audience system (same files)

Pass ``market="EN"`` or ``"TR"`` to read or write inside a system's folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src import config

CLASSIFIER_FILE = "classifier.joblib"
REGRESSOR_FILE = "regressor.joblib"
METADATA_FILE = "metadata.json"
CLS_METRICS_FILE = "metrics_classification.json"
REG_METRICS_FILE = "metrics_regression.json"
SUMMARY_FILE = "dataset_summary.json"
MARKETS = ("EN", "TR")


def artifacts_dir(path: Path | None = None, market: str | None = None) -> Path:
    base = Path(path) if path else config.ARTIFACTS_DIR
    if market is None:
        return base
    if market not in MARKETS:
        raise ValueError(f"Unknown market {market!r}")
    return base / market


def save_json(obj, name: str, path: Path | None = None, market: str | None = None) -> None:
    d = artifacts_dir(path, market)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def load_json(name: str, path: Path | None = None, market: str | None = None) -> dict:
    f = artifacts_dir(path, market) / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save_table(df: pd.DataFrame, name: str, path: Path | None = None, market: str | None = None, index: bool = False) -> None:
    d = artifacts_dir(path, market)
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / name, index=index, encoding="utf-8-sig")


def load_table(name: str, path: Path | None = None, market: str | None = None, **kw) -> pd.DataFrame | None:
    f = artifacts_dir(path, market) / name
    return pd.read_csv(f, encoding="utf-8-sig", **kw) if f.exists() else None


def save_model(model, name: str, path: Path | None = None, market: str | None = None) -> None:
    d = artifacts_dir(path, market)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / name)


def load_model(name: str, path: Path | None = None, market: str | None = None):
    f = artifacts_dir(path, market) / name
    if not f.exists():
        raise FileNotFoundError(f"{f} not found. Train the models first: python -m scripts.train_models")
    return joblib.load(f)


def artifacts_available(path: Path | None = None) -> bool:
    """True when the shared metadata and every file both systems need to answer exist."""
    if not (artifacts_dir(path) / METADATA_FILE).exists():
        return False
    return all((artifacts_dir(path, m) / f).exists() for m in MARKETS 
               for f in (CLASSIFIER_FILE, REGRESSOR_FILE, CLS_METRICS_FILE, REG_METRICS_FILE))


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)

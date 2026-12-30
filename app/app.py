"""RetentionLab — Streamlit entry point.

Run from the repository root:
    streamlit run app/app.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
# `streamlit run app/app.py` puts app/ itself on sys.path, where "app" would resolve to this
# file instead of the app/ package. Put the repository root first and drop the script folder.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != APP_DIR]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
if getattr(sys.modules.get("app"), "__file__", "") and not str(sys.modules["app"].__file__).endswith("__init__.py"):
    del sys.modules["app"]

import streamlit as st  # noqa: E402

st.set_page_config(page_title="RetentionLab", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

from app.ui import about, analyzer, dataset, performance, styles  # noqa: E402
from app.ui import components as ui  # noqa: E402
from src.data.taxonomy import CODEBOOK_VERSION  # noqa: E402
from src.models import artifacts as art  # noqa: E402
from src.models.predict import RetentionLabPredictor  # noqa: E402


@st.cache_resource(show_spinner="Loading models…")
def load_predictor() -> RetentionLabPredictor:
    return RetentionLabPredictor.load()


def setup_instructions(message: str) -> None:
    st.error(message)
    st.markdown(
        "Run these commands from the repository root (see README):\n\n"
        "```bash\n"
        "python -m scripts.import_research_data --source \"<path to research folder>\"\n"
        "python -m scripts.prepare_data\n"
        "python -m scripts.compute_agreement\n"
        "python -m scripts.train_models\n"
        "```"
    )


def main() -> None:
    styles.inject()
    if not art.artifacts_available():
        ui.header(CODEBOOK_VERSION, None)
        setup_instructions("Trained models were not found in `models/artifacts/`, or some files are missing.")
        return
    try:
        predictor = load_predictor()
    except Exception:  # corrupt file or incompatible library version: unpickling can raise anything
        logging.getLogger(__name__).exception("Could not load the trained models")
        ui.header(CODEBOOK_VERSION, None)
        setup_instructions("The trained models could not be loaded. They may be damaged or made with different "
                           "library versions; retraining replaces them.")
        return
    ui.header(predictor.metadata.get("codebook_version", CODEBOOK_VERSION), predictor.metadata.get("trained_at"))

    t1, t2, t3, t4 = st.tabs(["🎯  Hook Analyzer", "📊  Model Performance", "🗂️  Dataset & Validation", "ℹ️  About & Limitations"])
    with t1:
        analyzer.render(predictor)
    with t2:
        performance.render(predictor)
    with t3:
        dataset.render(predictor.summary)
    with t4:
        about.render(predictor.metadata, predictor.summary)


main()

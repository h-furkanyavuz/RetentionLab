"""Shared fixtures. Tests that need the private research data or trained models
are skipped automatically when those local files are absent (e.g. on a fresh clone)."""
import pytest

from src import config
from src.models import artifacts as art

RAW_FILES = [config.raw_path(n) for n in config.SOURCE_FILES]
HAS_RAW_DATA = all(p.exists() for p in RAW_FILES)
HAS_ARTIFACTS = art.artifacts_available()

needs_data = pytest.mark.skipif(not HAS_RAW_DATA, reason="private research data not imported (data/raw)")
needs_artifacts = pytest.mark.skipif(not HAS_ARTIFACTS, reason="models not trained (models/artifacts)")


@pytest.fixture(scope="session")
def predictor():
    from src.models.predict import RetentionLabPredictor
    return RetentionLabPredictor.load()

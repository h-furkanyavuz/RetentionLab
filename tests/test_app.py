"""Streamlit smoke test: the app renders every tab and returns a prediction."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import needs_artifacts


@pytest.fixture
def app():
    return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=180).run()


@needs_artifacts
def test_app_renders_without_exceptions(app):
    assert not app.exception
    assert len(app.tabs) >= 4


@needs_artifacts
def test_empty_hook_shows_validation_error(app):
    app.button[0].click().run()
    assert any("hook text" in e.value for e in app.error)


@needs_artifacts
@pytest.mark.parametrize("market,hook,system", [
    ("EN", "This is why you should never leave your phone charging on your bed.", "English / Global audience"),
    ("TR", "Eğer telefonunuz suya düşerse sakın onu pirincin içine koymayın.", "Turkish / Turkish audience"),
])
def test_analyze_hook_end_to_end(app, market, hook, system):
    app.session_state["market"] = market
    app.run()
    app.text_area(key="hook_text").set_value(hook)
    app.slider(key="duration").set_value(24)
    app.button[0].click().run()
    assert not app.exception
    html = " ".join(m.value for m in app.markdown)
    assert "Estimated APV" in html and "Predicted hook category" in html
    assert f"Predicted by the {system} models" in html

"""Streamlit cold start, controls, reset and empty-state checks."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_app_opens_populated_without_exception() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Sentiment Analysis Engine"
    assert len(app.metric) == 4
    assert app.session_state["seed"] == 42
    assert app.session_state["threshold_a"] == 0.55
    labels = [button.label for button in app.button]
    assert "View Case Study" in labels
    assert "Reset to default scenario" in labels


def test_controls_and_reset_restore_default_scenario() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    initial_selection = app.session_state["selected_review"]
    app.slider(key="threshold_a").set_value(0.65).run()
    assert app.session_state["threshold_a"] == 0.65
    assert not app.exception
    app.number_input(key="seed").set_value(43)
    app.selectbox(key="dataset_scale").set_value("Small · 600 reviews / 60 families").run()
    assert app.session_state["seed"] == 43
    assert app.session_state["dataset_scale"] == "Small · 600 reviews / 60 families"
    assert len(app.metric) == 4
    assert not app.exception
    app.button(key="default_scenario_main").click().run()
    assert app.session_state["seed"] == 42
    assert app.session_state["dataset_scale"] == "Default · 1,200 reviews / 60 families"
    assert app.session_state["threshold_a"] == 0.55
    assert app.session_state["threshold_b"] == 0.80
    assert app.session_state["selected_review"] == initial_selection
    assert not app.exception


def test_empty_topic_filter_has_helpful_state() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    app.multiselect(key="topics").set_value([]).run()
    assert not app.exception
    assert any("No reviews match" in warning.value for warning in app.warning)

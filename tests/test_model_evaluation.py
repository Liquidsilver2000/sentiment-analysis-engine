"""Model, routing, independent metric and export checks."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

from data.generate_data import LABELS
from src.evaluation import (
    build_results,
    compare_thresholds,
    confusion_frame,
    filter_results,
    results_to_csv,
    route_probabilities,
    routing_metrics,
    sentiment_metrics,
    settings_to_json,
    topic_sentiment_counts,
)
from src.model import review_influential_terms


def test_review_influential_terms_match_tfidf_coefficient_product(
    default_run: dict[str, object],
) -> None:
    model = default_run["model"]
    text = default_run["parts"]["test"].iloc[0]["text"]
    predicted = default_run["raw_predicted"][0]
    terms = review_influential_terms(model, text, predicted)
    assert not terms.empty
    assert len(terms) <= 8
    np.testing.assert_allclose(
        terms["contribution"],
        terms["tfidf_value"] * terms["coefficient"],
        atol=1e-12,
    )


def test_tfidf_validation_tuning_and_probabilities(default_run: dict[str, object]) -> None:
    model = default_run["model"]
    assert list(model.validation_scores["C"]) == [0.5, 2.0]
    assert model.selected_c in {0.5, 2.0}
    probabilities = default_run["probabilities"].to_numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)
    assert (probabilities >= 0).all() and (probabilities <= 1).all()


def test_model_handles_direct_negation_examples(default_run: dict[str, object]) -> None:
    model = default_run["model"]
    texts = [
        "The interface is not bad; it is excellent.",
        "The interface is not good; it is unreliable.",
        "There were no problems with the helpful support.",
    ]
    predicted = model.pipeline.predict(texts)
    assert predicted.tolist() == ["positive", "negative", "positive"]


def test_metrics_match_independent_macro_f1(default_run: dict[str, object]) -> None:
    labels = default_run["labels"]
    for condition in ["raw_predicted", "baseline"]:
        predicted = default_run[condition]
        metrics = sentiment_metrics(labels, predicted, condition=condition)
        f1_values = []
        for label in LABELS:
            tp = int(np.sum((labels == label) & (predicted == label)))
            fp = int(np.sum((labels != label) & (predicted == label)))
            fn = int(np.sum((labels == label) & (predicted != label)))
            f1_values.append(2 * tp / max(2 * tp + fp + fn, 1))
        assert metrics.macro_f1 == pytest.approx(float(np.mean(f1_values)), abs=1e-12)
        assert metrics.accuracy == pytest.approx(float(np.mean(labels == predicted)))
        assert metrics.errors == int(np.sum(labels != predicted))


def test_routing_reconciles_accepted_plus_review(default_run: dict[str, object]) -> None:
    labels = default_run["labels"]
    probabilities = default_run["probabilities"]
    for threshold in [0.55, 0.80]:
        routed = route_probabilities(probabilities, threshold=threshold)
        metrics = routing_metrics(labels, probabilities, threshold=threshold)
        assert metrics.accepted + metrics.review == metrics.total_predictions == len(labels)
        assert int(routed["accepted"].sum()) == metrics.accepted
        assert int(routed["needs_review"].sum()) == metrics.review
        assert set(routed["routed_label"]) <= {"negative", "neutral", "positive", "review"}
        assert metrics.macro_f1_before_routing == pytest.approx(
            sentiment_metrics(labels, default_run["raw_predicted"], condition="raw").macro_f1
        )


def test_higher_threshold_reduces_coverage_without_changing_raw_predictions(
    default_run: dict[str, object],
) -> None:
    comparison = compare_thresholds(default_run["labels"], default_run["probabilities"], 0.55, 0.80)
    assert comparison.iloc[1]["accepted"] <= comparison.iloc[0]["accepted"]
    assert comparison.iloc[1]["review"] >= comparison.iloc[0]["review"]
    assert comparison["macro_f1_before_routing"].nunique() == 1
    assert comparison.iloc[0]["coverage"] == pytest.approx(143 / 180)
    assert comparison.iloc[1]["coverage"] == pytest.approx(51 / 180)


def test_neutral_predictions_are_not_automatically_review(default_run: dict[str, object]) -> None:
    routed = route_probabilities(default_run["probabilities"], threshold=0.55)
    neutral = routed["predicted_label"] == "neutral"
    assert (routed.loc[neutral & routed["accepted"], "routed_label"] == "neutral").all()
    assert (routed.loc[neutral & ~routed["accepted"], "routed_label"] == "review").all()
    assert (neutral & routed["accepted"]).any()


def test_confusion_topics_filters_and_exports(default_run: dict[str, object]) -> None:
    results = build_results(
        default_run["parts"]["test"],
        default_run["probabilities"],
        threshold_a=0.55,
        threshold_b=0.80,
    )
    assert (
        confusion_frame(default_run["labels"], default_run["raw_predicted"]).to_numpy().sum() == 180
    )
    assert topic_sentiment_counts(results)["reviews"].sum() == 180
    errors = filter_results(results, view="Model errors")
    assert not errors["model_correct"].any()
    negation = filter_results(results, topics=["battery"], view="Negation examples")
    assert negation["negation"].all() and set(negation["topic"]) == {"battery"}
    restored = pd.read_csv(io.StringIO(results_to_csv(errors)))
    assert len(restored) == len(errors)
    assert set(restored["phrase_family"]).issubset(
        set(default_run["parts"]["test"]["phrase_family"])
    )
    settings = json.loads(settings_to_json({"seed": 42, "threshold_a": 0.55}))
    assert settings == {"seed": 42, "threshold_a": 0.55}

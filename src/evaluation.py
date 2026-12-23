"""Sentiment metrics, confidence routing, explorer filters and exports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data.generate_data import LABELS
from src.model import lexicon_predict


@dataclass(frozen=True)
class SentimentMetrics:
    condition: str
    samples: int
    accuracy: float
    macro_f1: float
    errors: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoutingMetrics:
    threshold: float
    total_predictions: int
    accepted: int
    review: int
    coverage: float
    macro_f1_before_routing: float
    accepted_macro_f1: float
    accepted_accuracy: float
    neutral_accepted: int
    neutral_routed_to_review: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sentiment_metrics(
    labels: np.ndarray, predicted: np.ndarray, *, condition: str
) -> SentimentMetrics:
    return SentimentMetrics(
        condition=condition,
        samples=len(labels),
        accuracy=float(accuracy_score(labels, predicted)),
        macro_f1=float(f1_score(labels, predicted, average="macro", zero_division=0)),
        errors=int(np.sum(labels != predicted)),
    )


def route_probabilities(
    probabilities: pd.DataFrame,
    *,
    threshold: float,
) -> pd.DataFrame:
    """Route low-confidence predictions to review, distinct from true neutral."""

    if not 0.30 <= threshold <= 0.95:
        raise ValueError("threshold must be between 0.30 and 0.95")
    values = probabilities.to_numpy(dtype=float)
    class_names = [column.removeprefix("prob_") for column in probabilities.columns]
    best = values.argmax(axis=1)
    predicted = np.array(class_names, dtype=str)[best]
    confidence = values.max(axis=1)
    accepted = confidence >= threshold
    routed = np.where(accepted, predicted, "review")
    return pd.DataFrame(
        {
            "predicted_label": predicted,
            "confidence": confidence,
            "accepted": accepted,
            "routed_label": routed,
            "needs_review": ~accepted,
        }
    )


def routing_metrics(
    labels: np.ndarray,
    probabilities: pd.DataFrame,
    *,
    threshold: float,
) -> RoutingMetrics:
    routed = route_probabilities(probabilities, threshold=threshold)
    predicted = routed["predicted_label"].to_numpy()
    accepted = routed["accepted"].to_numpy(dtype=bool)
    accepted_f1 = (
        float(f1_score(labels[accepted], predicted[accepted], average="macro", zero_division=0))
        if accepted.any()
        else 0.0
    )
    accepted_accuracy = (
        float(accuracy_score(labels[accepted], predicted[accepted])) if accepted.any() else 0.0
    )
    return RoutingMetrics(
        threshold=float(threshold),
        total_predictions=len(labels),
        accepted=int(accepted.sum()),
        review=int((~accepted).sum()),
        coverage=float(accepted.mean()),
        macro_f1_before_routing=float(
            f1_score(labels, predicted, average="macro", zero_division=0)
        ),
        accepted_macro_f1=accepted_f1,
        accepted_accuracy=accepted_accuracy,
        neutral_accepted=int(((predicted == "neutral") & accepted).sum()),
        neutral_routed_to_review=int(((predicted == "neutral") & ~accepted).sum()),
    )


def compare_thresholds(
    labels: np.ndarray,
    probabilities: pd.DataFrame,
    threshold_a: float,
    threshold_b: float,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            routing_metrics(labels, probabilities, threshold=threshold_a).to_dict(),
            routing_metrics(labels, probabilities, threshold=threshold_b).to_dict(),
        ]
    )


def build_results(
    test: pd.DataFrame,
    probabilities: pd.DataFrame,
    *,
    threshold_a: float,
    threshold_b: float,
) -> pd.DataFrame:
    route_a = route_probabilities(probabilities, threshold=threshold_a)
    route_b = route_probabilities(probabilities, threshold=threshold_b)
    output = pd.concat([test.reset_index(drop=True), probabilities.reset_index(drop=True)], axis=1)
    output["predicted_label"] = route_a["predicted_label"]
    output["confidence"] = route_a["confidence"]
    output["routed_a"] = route_a["routed_label"]
    output["routed_b"] = route_b["routed_label"]
    output["accepted_a"] = route_a["accepted"]
    output["accepted_b"] = route_b["accepted"]
    output["model_correct"] = output["true_label"] == output["predicted_label"]
    output["lexicon_predicted"] = lexicon_predict(test["text"])
    output["lexicon_correct"] = output["true_label"] == output["lexicon_predicted"]
    return output


def confusion_frame(labels: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    matrix = confusion_matrix(labels, predicted, labels=LABELS)
    return pd.DataFrame(matrix, index=pd.Index(LABELS, name="true_label"), columns=LABELS)


def topic_sentiment_counts(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame(columns=["topic", "predicted_label", "reviews"])
    return results.groupby(["topic", "predicted_label"]).size().rename("reviews").reset_index()


def filter_results(
    results: pd.DataFrame,
    *,
    topics: list[str] | None = None,
    view: str = "All test reviews",
    search: str = "",
) -> pd.DataFrame:
    output = results
    if topics is not None:
        output = output[output["topic"].isin(topics)]
    if view == "Review queue · A":
        output = output[output["routed_a"] == "review"]
    elif view == "Accepted · A":
        output = output[output["accepted_a"]]
    elif view == "Model errors":
        output = output[~output["model_correct"]]
    elif view == "Neutral predictions":
        output = output[output["predicted_label"] == "neutral"]
    elif view == "Negation examples":
        output = output[output["negation"]]
    elif view != "All test reviews":
        raise ValueError("Unknown review explorer view")
    if search.strip():
        output = output[output["text"].str.contains(search.strip(), case=False, regex=False)]
    return output.sort_values(["topic", "review_id"]).reset_index(drop=True)


def results_to_csv(results: pd.DataFrame) -> str:
    columns = [
        "review_id",
        "text",
        "topic",
        "true_label",
        "phrase_family",
        "typo_noise",
        "negation",
        "mixed",
        "predicted_label",
        "confidence",
        "routed_a",
        "routed_b",
        "model_correct",
        "lexicon_predicted",
        "lexicon_correct",
        "prob_negative",
        "prob_neutral",
        "prob_positive",
    ]
    output = results[columns].copy()
    probability_columns = [column for column in output if column.startswith("prob_")]
    output[probability_columns] = output[probability_columns].round(8)
    output["confidence"] = output["confidence"].round(8)
    return output.to_csv(index=False)


def settings_to_json(settings: dict[str, Any]) -> str:
    return json.dumps(settings, indent=2, sort_keys=True) + "\n"

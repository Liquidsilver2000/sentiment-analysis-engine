"""Shared default sentiment pipeline fixture."""

from __future__ import annotations

import pytest

from data.generate_data import generate_reviews
from src.model import lexicon_predict, predict_probabilities, train_tfidf_classifier
from src.preprocessing import split_reviews


@pytest.fixture(scope="session")
def default_run() -> dict[str, object]:
    reviews = generate_reviews()
    parts = split_reviews(reviews)
    model = train_tfidf_classifier(parts["train"], parts["validation"], seed=42)
    classes, probabilities = predict_probabilities(model, parts["test"]["text"])
    raw_predicted = classes[probabilities.to_numpy().argmax(axis=1)]
    baseline = lexicon_predict(parts["test"]["text"])
    return {
        "reviews": reviews,
        "parts": parts,
        "model": model,
        "classes": classes,
        "probabilities": probabilities,
        "raw_predicted": raw_predicted,
        "baseline": baseline,
        "labels": parts["test"]["true_label"].to_numpy(),
    }

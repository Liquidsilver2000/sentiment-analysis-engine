"""Corpus, leakage and negation correctness checks."""

from __future__ import annotations

import pandas as pd
import pytest

from data.generate_data import LABELS, TOPICS, ReviewConfig, generate_reviews
from src.model import lexicon_predict_one
from src.preprocessing import quality_report


def test_default_schema_topics_classes_and_edge_cases(default_run: dict[str, object]) -> None:
    reviews = default_run["reviews"]
    assert len(reviews) == 1200
    assert reviews["phrase_family"].nunique() == 60
    assert set(reviews["topic"]) == set(TOPICS)
    assert set(reviews["true_label"]) == set(LABELS)
    assert reviews["negation"].sum() == 200
    assert reviews["mixed"].sum() == 180
    assert (reviews["true_label"] == "neutral").sum() == 400
    assert reviews["typo_noise"].sum() > 0
    assert not reviews.isna().any().any()


def test_generation_reproducibility_and_seed_sensitivity() -> None:
    first = generate_reviews(ReviewConfig(n_reviews=600, seed=42))
    second = generate_reviews(ReviewConfig(n_reviews=600, seed=42))
    changed = generate_reviews(ReviewConfig(n_reviews=600, seed=43))
    pd.testing.assert_frame_equal(first, second)
    assert not first["text"].equals(changed["text"])
    with pytest.raises(ValueError, match="n_reviews"):
        generate_reviews(ReviewConfig(n_reviews=100))


def test_no_phrase_family_or_exact_text_leakage(default_run: dict[str, object]) -> None:
    parts = default_run["parts"]
    train_families = set(parts["train"]["phrase_family"])
    validation_families = set(parts["validation"]["phrase_family"])
    test_families = set(parts["test"]["phrase_family"])
    assert train_families.isdisjoint(validation_families)
    assert train_families.isdisjoint(test_families)
    assert validation_families.isdisjoint(test_families)
    assert set(parts["train"]["text"]).isdisjoint(set(parts["test"]["text"]))
    assert set(parts["validation"]["text"]).isdisjoint(set(parts["test"]["text"]))
    assert len(test_families) == 9


def test_split_sizes_and_class_balance(default_run: dict[str, object]) -> None:
    parts = default_run["parts"]
    assert {name: len(frame) for name, frame in parts.items()} == {
        "train": 840,
        "validation": 180,
        "test": 180,
    }
    for frame in parts.values():
        assert set(frame["true_label"].value_counts()) == {len(frame) // 3}


def test_negation_and_neutral_lexicon_examples() -> None:
    assert lexicon_predict_one("The interface is not bad; it is excellent.") == "positive"
    assert lexicon_predict_one("The interface is not good; it is unreliable.") == "negative"
    assert lexicon_predict_one("There were no problems with the reliable battery.") == "positive"
    assert lexicon_predict_one("I am not rating the support yet.") == "neutral"
    assert (
        lexicon_predict_one("The delivery was slow at first, but now it is reliable.") == "positive"
    )


def test_quality_report_has_zero_leakage_and_missingness(default_run: dict[str, object]) -> None:
    report = quality_report(default_run["reviews"])
    values = dict(zip(report["Check"], report["Value"]))
    assert values["Families crossing splits"] == 0
    assert values["Duplicate exact texts"] == 0
    assert values["Missing metadata fields"] == 0

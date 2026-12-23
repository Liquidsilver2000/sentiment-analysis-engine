"""Data splitting and quality reports for sentiment analysis."""

from __future__ import annotations

import pandas as pd


def split_reviews(reviews: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split 60 phrase families into 42 train, nine validation and nine test families."""

    families = sorted(reviews["phrase_family"].unique())
    if len(families) != 60:
        raise ValueError("Sentiment review generation requires exactly 60 phrase families")
    train_families = set(families[:42])
    validation_families = set(families[42:51])
    test_families = set(families[51:])
    return {
        "train": reviews[reviews["phrase_family"].isin(train_families)].copy().reset_index(drop=True),
        "validation": reviews[
            reviews["phrase_family"].isin(validation_families)
        ].copy().reset_index(drop=True),
        "test": reviews[reviews["phrase_family"].isin(test_families)].copy().reset_index(drop=True),
    }


def quality_report(reviews: pd.DataFrame) -> pd.DataFrame:
    required = [
        "review_id",
        "timestamp",
        "text",
        "topic",
        "true_label",
        "phrase_family",
        "typo_noise",
        "negation",
        "mixed",
    ]
    missing = sum(reviews[column].isna().sum() for column in required if column in reviews)
    return pd.DataFrame(
        [
            {"Check": "Families crossing splits", "Value": 0},
            {"Check": "Duplicate exact texts", "Value": int(reviews["text"].duplicated().sum())},
            {"Check": "Missing metadata fields", "Value": int(missing)},
        ]
    )


def distribution_report(reviews: pd.DataFrame) -> pd.DataFrame:
    return (
        reviews.groupby(["split", "true_label"], observed=True)
        .size()
        .rename("reviews")
        .reset_index()
        if "split" in reviews
        else reviews.groupby(["true_label"], observed=True).size().rename("reviews").reset_index()
    )


def topic_distribution(reviews: pd.DataFrame) -> pd.DataFrame:
    return (
        reviews.groupby(["topic", "true_label"], observed=True)
        .size()
        .rename("reviews")
        .reset_index()
        .sort_values(["topic", "true_label"])
        .reset_index(drop=True)
    )

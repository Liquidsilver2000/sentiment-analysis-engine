"""Deterministic synthetic review generation for the sentiment demo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TOPICS = ["battery", "delivery", "interface", "support", "billing", "account"]
LABELS = ["negative", "neutral", "positive"]

POSITIVE_PHRASES = [
    "excellent",
    "helpful",
    "reliable",
    "fast",
    "satisfied",
    "good",
    "clear",
    "easy",
    "smooth",
]
NEGATIVE_PHRASES = [
    "unreliable",
    "slow",
    "poor",
    "confusing",
    "frustrating",
    "late",
    "difficult",
    "broken",
    "bad",
]

POSITIVE_TEMPLATES = [
    "The {topic} experience was excellent.",
    "I found the {topic} {phrase} and helpful.",
    "The {topic} service felt reliable and clear.",
    "My {topic} request was handled quickly and smoothly.",
    "I am satisfied with the fast {topic} response.",
]
NEGATIVE_TEMPLATES = [
    "The {topic} experience was frustrating and slow.",
    "I found the {topic} confusing and unreliable.",
    "The {topic} response was poor and difficult.",
    "My {topic} request arrived late and felt broken.",
    "I am disappointed by the unclear {topic} process.",
]
NEUTRAL_TEMPLATES = [
    "The {topic} status is available for review.",
    "I recorded the {topic} details on schedule.",
    "The {topic} message contains standard information.",
    "The {topic} update is listed in the account.",
    "I am not rating the {topic} yet.",
]

MIXED_TEMPLATES = [
    "The {topic} was slow at first, but now it is reliable.",
    "The {topic} was frustrating before it became helpful.",
    "The response was unclear, but the final {topic} result was good.",
    "I had trouble initially, but the {topic} process is now smooth.",
]


@dataclass(frozen=True)
class ReviewConfig:
    n_reviews: int = 1200
    seed: int = 42


def _topic_phrase(topic: str) -> str:
    phrases = {
        "battery": "battery",
        "delivery": "delivery",
        "interface": "interface",
        "support": "support",
        "billing": "billing",
        "account": "account",
    }
    return phrases[topic]


def _make_text(
    label: str,
    topic: str,
    family_index: int,
    family_offset: int,
    rng: np.random.Generator,
) -> tuple[str, bool, bool, bool]:
    negation = family_index < 9 or family_index == 51
    mixed = 10 <= family_index < 19

    if negation:
        if family_index % 3 == 0:
            text = "The interface is not bad; it is excellent."
            if topic != "interface":
                text = f"The {_topic_phrase(topic)} is not bad; it is excellent."
        elif family_index % 3 == 1:
            text = "The interface is not good; it is unreliable."
            if topic != "interface":
                text = f"The {_topic_phrase(topic)} is not good; it is unreliable."
        else:
            text = "There were no problems with the helpful support."
            if topic != "support":
                text = f"There were no problems with the helpful {_topic_phrase(topic)}."
    elif mixed:
        template = MIXED_TEMPLATES[(family_offset + family_index) % len(MIXED_TEMPLATES)]
        text = template.format(topic=_topic_phrase(topic))
    elif label == "positive":
        template = POSITIVE_TEMPLATES[(family_offset + family_index) % len(POSITIVE_TEMPLATES)]
        text = template.format(topic=_topic_phrase(topic), phrase=POSITIVE_PHRASES[family_index % len(POSITIVE_PHRASES)])
    elif label == "negative":
        template = NEGATIVE_TEMPLATES[(family_offset + family_index) % len(NEGATIVE_TEMPLATES)]
        text = template.format(topic=_topic_phrase(topic))
    else:
        template = NEUTRAL_TEMPLATES[(family_offset + family_index) % len(NEUTRAL_TEMPLATES)]
        text = template.format(topic=_topic_phrase(topic))

    variants = [
            "today",
            "this week",
            "in this sample",
            "for this update",
            "at this check",
            "during this review",
            "in the latest record",
            "on this occasion",
            "for the current item",
            "during normal use",
            "in the recent sample",
            "for this request",
            "on the recorded date",
            "in the standard record",
            "for the latest check",
            "during the latest visit",
            "in this example",
            "for this observation",
            "on this date",
    ]
    text = (
        f"{text.rstrip('.')} {variants[family_offset % len(variants)]} "
        f"(sample {family_index + 1:02d}-{family_offset + 1:02d})."
    )

    # Deterministic, child-safe noise on a small fraction of generated records.
    typo_noise = False
    if rng.random() < 0.06:
        words = text.split()
        if len(words) > 4:
            index = int(rng.integers(1, len(words)))
            words[index] = words[index].rstrip(".;,").lower()
            text = " ".join(words)
            if not text.endswith("."):
                text += "."
            typo_noise = True
    return text, negation, mixed, typo_noise


def generate_reviews(config: ReviewConfig | None = None) -> pd.DataFrame:
    """Generate a reproducible family-disjoint synthetic customer-review corpus."""

    config = config or ReviewConfig()
    if config.n_reviews not in {600, 1200, 2400}:
        raise ValueError("n_reviews must be 600, 1200 or 2400")
    if not 0 <= config.seed <= 9999:
        raise ValueError("seed must be between 0 and 9999")

    rng = np.random.default_rng(config.seed)
    family_count = 60
    reviews_per_family = config.n_reviews // family_count

    rows: list[dict[str, object]] = []
    for family_index in range(family_count):
        if family_index == 0:
            label = "positive"
        elif family_index == 1:
            label = "negative"
        elif family_index == 2:
            label = "positive"
        elif family_index == 3:
            label = "neutral"
        elif family_index == 4:
            label = "negative"
        elif family_index == 5:
            label = "neutral"
        else:
            label = LABELS[family_index % 3]
        topic = "battery" if family_index == 51 else TOPICS[(family_index // 10) % len(TOPICS)]
        for family_offset in range(reviews_per_family):
            text, negation, mixed, typo_noise = _make_text(
                label,
                topic,
                family_index,
                family_offset,
                rng,
            )
            rows.append(
                {
                    "review_id": f"REV-{len(rows) + 1:05d}",
                    "text": text,
                    "topic": topic,
                    "true_label": label,
                    "phrase_family": f"FAM-{family_index + 1:03d}",
                    "typo_noise": typo_noise,
                    "negation": negation,
                    "mixed": mixed,
                }
            )

    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.date_range(
        "2025-01-01",
        periods=len(frame),
        freq="h",
    )
    frame["split"] = frame["phrase_family"].map(
        lambda family: (
            "train"
            if int(family.removeprefix("FAM-")) <= 42
            else "validation"
            if int(family.removeprefix("FAM-")) <= 51
            else "test"
        )
    )
    return frame[
        [
            "review_id",
            "timestamp",
            "text",
            "topic",
            "true_label",
            "phrase_family",
            "split",
            "typo_noise",
            "negation",
            "mixed",
        ]
    ]

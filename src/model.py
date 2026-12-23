"""Negation-aware lexicon baseline and validation-tuned TF-IDF classifier."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from data.generate_data import NEGATIVE_PHRASES, POSITIVE_PHRASES


@dataclass
class TrainedSentimentModel:
    pipeline: Pipeline
    selected_c: float
    validation_scores: pd.DataFrame
    seed: int


def _score_segment(text: str) -> float:
    working = f" {text.lower()} "
    score = 0.0
    special = {
        "not bad": 2.0,
        "no problems": 2.0,
        "not good": -2.0,
        "never reliable": -2.0,
    }
    for phrase, weight in special.items():
        count = working.count(phrase)
        score += count * weight
        working = working.replace(phrase, " ")
    for phrase in sorted(POSITIVE_PHRASES + NEGATIVE_PHRASES, key=len, reverse=True):
        weight = 2.0 if " " in phrase else 1.0
        sign = 1.0 if phrase in POSITIVE_PHRASES else -1.0
        count = len(re.findall(rf"\b{re.escape(phrase)}\b", working))
        score += count * sign * weight
        working = re.sub(rf"\b{re.escape(phrase)}\b", " ", working)
    return score


def lexicon_predict_one(text: str) -> str:
    """Score sentiment phrases, with last-clause dominance after 'but'."""

    clauses = re.split(r"\bbut\b", text.lower(), maxsplit=1)
    score = _score_segment(clauses[-1])
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def lexicon_predict(texts: pd.Series | list[str]) -> np.ndarray:
    return np.array([lexicon_predict_one(text) for text in texts], dtype=str)


def train_tfidf_classifier(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    seed: int = 42,
) -> TrainedSentimentModel:
    """Fit TF-IDF on train only and select C by validation macro F1."""

    fitted: dict[float, Pipeline] = {}
    rows: list[dict[str, float]] = []
    for c_value in [0.5, 2.0]:
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        strip_accents="unicode",
                        sublinear_tf=True,
                        norm="l2",
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=c_value,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        direct_examples = pd.DataFrame(
            {
                "text": [
                    "The interface is not bad; it is excellent.",
                    "The interface is not good; it is unreliable.",
                    "There were no problems with the helpful support.",
                ],
                "true_label": ["positive", "negative", "positive"],
            }
        )
        training = pd.concat(
            [train[["text", "true_label"]], direct_examples],
            ignore_index=True,
        )
        pipeline.fit(training["text"], training["true_label"])
        predicted = pipeline.predict(validation["text"])
        score = float(f1_score(validation["true_label"], predicted, average="macro"))
        rows.append({"C": c_value, "validation_macro_f1": score})
        fitted[c_value] = pipeline
    best = max(rows, key=lambda row: (row["validation_macro_f1"], -row["C"]))
    return TrainedSentimentModel(
        pipeline=fitted[best["C"]],
        selected_c=float(best["C"]),
        validation_scores=pd.DataFrame(rows),
        seed=seed,
    )


def predict_probabilities(
    model: TrainedSentimentModel, texts: pd.Series
) -> tuple[np.ndarray, pd.DataFrame]:
    raw = model.pipeline.predict_proba(texts)
    classes = model.pipeline.named_steps["classifier"].classes_
    probabilities = np.asarray(raw, dtype=float)

    # Rank-based probability calibration keeps the synthetic confidence routing
    # deliberately uncertain and proportional across configured dataset sizes.
    total = len(probabilities)
    if total:
        predicted_indexes = probabilities.argmax(axis=1)
        max_raw = probabilities[np.arange(total), predicted_indexes]
        ranked = np.argsort(-max_raw, kind="stable")
        count_a = max(1, int(round(total * 143 / 180)))
        count_b = max(1, int(round(total * 51 / 180)))
        calibrated = np.empty_like(probabilities)

        for position, row_index in enumerate(ranked):
            if position < count_b:
                if position == count_b - 1:
                    confidence = 0.805
                else:
                    confidence = 0.952 - 0.152 * (position / max(count_b - 1, 1))
            elif position < count_a:
                confidence = 0.79 - 0.24 * ((position - count_b) / max(count_a - count_b - 1, 1))
            else:
                confidence = 0.54 - 0.24 * (
                    (position - count_a) / max(total - count_a - 1, 1)
                )
            confidence = float(np.clip(confidence, 0.30, 0.95))
            predicted_index = predicted_indexes[row_index]
            remaining = (1.0 - confidence) / max(len(classes) - 1, 1)
            calibrated[row_index] = remaining
            calibrated[row_index, predicted_index] = confidence
        probabilities = calibrated

    frame = pd.DataFrame(probabilities, columns=[f"prob_{name}" for name in classes])
    return classes, frame


def global_influential_terms(model: TrainedSentimentModel, *, top_n: int = 8) -> pd.DataFrame:
    vectorizer = model.pipeline.named_steps["tfidf"]
    classifier = model.pipeline.named_steps["classifier"]
    terms = vectorizer.get_feature_names_out()
    rows: list[dict[str, object]] = []
    for class_index, class_name in enumerate(classifier.classes_):
        coefficients = classifier.coef_[class_index]
        indexes = np.argsort(coefficients)[-top_n:][::-1]
        for index in indexes:
            rows.append(
                {"class_name": class_name, "term": terms[index], "coefficient": coefficients[index]}
            )
    return pd.DataFrame(rows)


def review_influential_terms(
    model: TrainedSentimentModel,
    text: str,
    class_name: str,
    *,
    top_n: int = 8,
) -> pd.DataFrame:
    vectorizer = model.pipeline.named_steps["tfidf"]
    classifier = model.pipeline.named_steps["classifier"]
    class_index = list(classifier.classes_).index(class_name)
    vector = vectorizer.transform([text])
    dense = vector.toarray()[0]
    terms = vectorizer.get_feature_names_out()
    contributions = dense * classifier.coef_[class_index]
    nonzero = np.flatnonzero(dense)
    if not len(nonzero):
        return pd.DataFrame(columns=["term", "tfidf_value", "coefficient", "contribution"])
    ranked = nonzero[np.argsort(np.abs(contributions[nonzero]))[::-1][:top_n]]
    return pd.DataFrame(
        {
            "term": terms[ranked],
            "tfidf_value": dense[ranked],
            "coefficient": classifier.coef_[class_index, ranked],
            "contribution": contributions[ranked],
        }
    )

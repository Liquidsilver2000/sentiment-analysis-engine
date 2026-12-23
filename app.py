"""Sentiment Analysis Engine — standalone Streamlit application."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from data.generate_data import TOPICS, ReviewConfig, generate_reviews
from src.evaluation import (
    build_results,
    compare_thresholds,
    confusion_frame,
    filter_results,
    results_to_csv,
    routing_metrics,
    sentiment_metrics,
    settings_to_json,
    topic_sentiment_counts,
)
from src.model import (
    global_influential_terms,
    lexicon_predict,
    predict_probabilities,
    review_influential_terms,
    train_tfidf_classifier,
)
from src.preprocessing import distribution_report, quality_report, split_reviews, topic_distribution
from src.visualization import confusion_figure, routing_figure, topic_sentiment_figure

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "dataset_scale": "Default · 1,200 reviews / 60 families",
    "threshold_a": 0.55,
    "threshold_b": 0.80,
    "topics": TOPICS,
    "explorer_view": "All test reviews",
    "search": "",
    "selected_review": "REV-00021",
}
SCALES = {
    "Small · 600 reviews / 60 families": 600,
    "Default · 1,200 reviews / 60 families": 1200,
    "Large · 2,400 reviews / 60 families": 2400,
}
EXPLORER_VIEWS = [
    "All test reviews",
    "Review queue · A",
    "Accepted · A",
    "Model errors",
    "Neutral predictions",
    "Negation examples",
]


@st.cache_data(show_spinner=False)
def cached_generation(seed: int, n_reviews: int) -> pd.DataFrame:
    return generate_reviews(ReviewConfig(n_reviews=n_reviews, seed=seed))


@st.cache_resource(show_spinner=False)
def cached_training(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
) -> tuple[Any, Any, pd.DataFrame, Any]:
    model = train_tfidf_classifier(train, validation, seed=seed)
    classes, probabilities = predict_probabilities(model, test["text"])
    baseline = lexicon_predict(test["text"])
    return model, classes, probabilities, baseline


def reset_defaults() -> None:
    st.session_state.clear()
    st.session_state.update(DEFAULTS)


def ensure_state() -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def settings_payload(
    seed: int,
    scale: str,
    threshold_a: float,
    threshold_b: float,
    selected_c: float,
    topics: list[str],
) -> dict[str, Any]:
    return {
        "project": "Sentiment Analysis Engine",
        "synthetic_demonstration": True,
        "seed": seed,
        "n_reviews": SCALES[scale],
        "phrase_families": 60,
        "family_split_counts": {"train": 42, "validation": 9, "test": 9},
        "topics": TOPICS,
        "explorer_topic_filter": topics,
        "tfidf_ngram_range": [1, 2],
        "selected_logistic_c": selected_c,
        "confidence_threshold_a": threshold_a,
        "confidence_threshold_b": threshold_b,
        "review_label": "review",
        "neutral_is_not_review": True,
        "test_used_for_training_or_tuning": False,
    }


def scenario_changes(
    seed: int, scale: str, threshold_a: float, threshold_b: float, topics: list[str]
) -> pd.DataFrame:
    rows = [
        ("Seed", DEFAULTS["seed"], seed),
        ("Dataset scale", DEFAULTS["dataset_scale"], scale),
        ("Confidence threshold A", DEFAULTS["threshold_a"], threshold_a),
        ("Confidence threshold B", DEFAULTS["threshold_b"], threshold_b),
        ("Explorer topics", ", ".join(DEFAULTS["topics"]), ", ".join(topics)),
    ]
    return pd.DataFrame(
        [
            {
                "Setting": name,
                "Default": str(default),
                "Current": str(current),
                "Changed": default != current,
            }
            for name, default, current in rows
        ]
    )


@st.dialog("Project case study", width="large")
def show_case_study(context: dict[str, Any]) -> None:
    model_metrics = context["model_metrics"]
    baseline = context["baseline"]
    route_a = context["route_a"]
    route_b = context["route_b"]
    example = context["example"]
    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown(
        f"""
### Executive summary
This synthetic engine asks how much review coverage should be traded for confidence. Before routing,
TF-IDF macro F1 is **{model_metrics.macro_f1:.3f}**, compared with **{baseline.macro_f1:.3f}** for the
negation-aware lexicon baseline. Threshold A accepts **{route_a.accepted} of {route_a.total_predictions}**
test predictions; threshold B accepts **{route_b.accepted}**.

### Problem
A review team must decide which automated labels are safe to accept and which require inspection.
High confidence can improve accepted-only quality while creating a larger queue. Neutral sentiment is
a real third class, not a low-confidence destination. The viewer can compare two thresholds without
changing the underlying reviews, model or probabilities.

### Data
The corpus contains **{context["n_reviews"]:,} fictional reviews**, six topics and three sentiment
classes. It includes negation, mixed clauses, factual neutral feedback and deterministic typographical
noise. Sixty phrase families are split at family level into 42 train, nine validation and nine test
families, so test phrase structures and exact texts are unseen during fitting and tuning.

### Method
Word unigram/bigram TF-IDF and class-balanced logistic regression are fit on train only. C is selected
by validation macro F1. The lexicon baseline uses phrase scores, explicit negation phrases and final
clause dominance after “but.” Routing accepts a prediction when maximum class probability meets the
threshold; otherwise its routed label is **review**. True neutral predictions remain neutral when accepted.

### Measured results
At threshold A, coverage is **{route_a.coverage:.1%}**, review count **{route_a.review}**, and accepted-only
macro F1 **{route_a.accepted_macro_f1:.3f}**. At B, coverage is **{route_b.coverage:.1%}**, review count
**{route_b.review}**, and accepted-only macro F1 **{route_b.accepted_macro_f1:.3f}**. Pre-routing macro F1
stays **{route_a.macro_f1_before_routing:.3f}** at both settings. Accepted plus review counts reconcile to
all predictions at each threshold.

### Limitations
The generator and lexicon share some vocabulary, so baseline performance is intentionally transparent
and should not be generalized to real feedback. The model struggles with some unseen phrase families.
**{example["review_id"]}** is labeled **{example["true_label"]}** but predicted **{example["predicted_label"]}**
with confidence **{example["confidence"]:.1%}**. This is a concrete poor-performance case, not a customer claim.

### Guided experiment
Compare thresholds **{route_a.threshold:.2f}** and **{route_b.threshold:.2f}**, then inspect the review queue,
accepted set, neutral predictions and negation examples. Influential terms show TF-IDF value × class
coefficient for the selected review. Reset restores the default corpus, thresholds, filters and selected error.
"""
    )
    if st.button("Close case study", key="close_case_study"):
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Sentiment Analysis Engine",
        page_icon="≋",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_state()
    st.markdown(
        """
<style>
:root { --navy:#080C16; --panel:#101827; --cyan:#42DCE8; --muted:#AAB8CA; --white:#F2F6FA; --line:#1E3B47; }
html,body,[class*="css"] { font-family:"Segoe UI",Arial,sans-serif; }
.stApp { background:var(--navy); color:var(--white); }
.stAppViewContainer { background:radial-gradient(circle at 82% 0%,#0D1B27 0%,#080C16 34%); }
.block-container { max-width:1560px; padding:2rem 2.2rem 4rem; }
h1,h2,h3 { color:var(--white); letter-spacing:-.025em; }
h1 { font-size:clamp(2.1rem,4vw,4rem); line-height:1.05; margin-bottom:1rem; }
h2 { font-size:1.55rem; margin-top:1.1rem; } h3 { font-size:1.08rem; }
p,li,label,.stMarkdown { font-size:16px; line-height:1.62; } .stMarkdown p { color:#C5D0DE; }
[data-testid="stSidebar"] { background:rgba(12,20,32,.97); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding:1.5rem 1.2rem; }
[data-testid="stMetric"] { background:rgba(16,24,39,.82); border:1px solid var(--line); padding:18px; }
[data-testid="stMetricLabel"] { color:var(--muted); font-family:Consolas,monospace; text-transform:uppercase; letter-spacing:.06em; }
[data-testid="stMetricValue"],[data-testid="stMetricDelta"] { font-family:Consolas,monospace; }
[data-testid="stMetricValue"] { color:var(--white); }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] button { min-height:48px; color:var(--muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--cyan); border-bottom:2px solid var(--cyan); }
button,[role="button"],input,select { transition:border-color .16s ease,background-color .16s ease; }
button:focus-visible,[role="button"]:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible { outline:3px solid var(--cyan)!important; outline-offset:3px; }
.stButton button,.stDownloadButton button { min-height:44px; border:1px solid #2D6670; background:#122532; color:var(--white); }
.stButton button:hover,.stDownloadButton button:hover { border-color:var(--cyan); background:#17333E; }
.stButton button[kind="primary"] { background:var(--cyan); color:#071117; font-weight:700; }
.eyebrow { font-family:Consolas,monospace; font-size:.78rem; letter-spacing:.15em; color:var(--cyan); text-transform:uppercase; }
.synthetic { display:inline-block; border:1px solid #2D6670; background:#10242D; padding:5px 10px; color:#8EE7ED; font-family:Consolas,monospace; font-size:.78rem; }
.first-action { max-width:72ch; font-size:1.05rem; color:#C5D0DE; border-left:2px solid var(--cyan); padding-left:16px; }
.review-text { font-family:Georgia,'Times New Roman',serif; font-size:1.22rem; line-height:1.6; color:var(--white); border-left:2px solid var(--cyan); padding:12px 16px; background:rgba(16,24,39,.65); }
.section-note { color:var(--muted); max-width:75ch; } .small-mono { font-family:Consolas,monospace; color:var(--muted); font-size:.82rem; }
[data-testid="stDataFrame"] { border:1px solid var(--line); }
[data-testid="stDialog"] [role="dialog"] { max-height:86vh; overflow-y:auto; background:#101827; }
hr { border-color:var(--line); }
@media(max-width:700px) { .block-container { padding:1.2rem 1rem 3rem; } h1 { font-size:2.2rem; } [data-testid="stMetric"] { padding:14px; } }
@media(prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto!important; transition:none!important; animation:none!important; } }
</style>
""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown('<div class="eyebrow">Experiment controls</div>', unsafe_allow_html=True)
        st.markdown("### Fixed reviews. Flexible routing.")
        st.caption(
            "Seed or scale changes regenerate phrase families. Threshold and explorer changes reuse fixed test probabilities and never refit the classifier."
        )
        st.number_input("Random seed", min_value=0, max_value=9999, step=1, key="seed")
        st.selectbox("Dataset scale", options=list(SCALES), key="dataset_scale")
        st.slider("Confidence threshold A", 0.30, 0.95, step=0.05, key="threshold_a")
        st.slider("Confidence threshold B", 0.30, 0.95, step=0.05, key="threshold_b")
        st.multiselect("Explorer topics", TOPICS, key="topics")
        st.selectbox("Explorer filter", EXPLORER_VIEWS, key="explorer_view")
        st.text_input("Text contains · optional", key="search")
        st.button("Reset to default scenario", on_click=reset_defaults, use_container_width=True)
        st.markdown("---")
        st.caption(
            "Coverage: accepted predictions ÷ all predictions. Review means abstention, not neutral. Accepted-only macro F1 excludes review rows; pre-routing macro F1 includes all raw class predictions."
        )

    seed = int(st.session_state["seed"])
    scale = str(st.session_state["dataset_scale"])
    n_reviews = SCALES[scale]
    threshold_a = float(st.session_state["threshold_a"])
    threshold_b = float(st.session_state["threshold_b"])
    selected_topics = list(st.session_state["topics"])

    with st.spinner("Generating phrase families and fitting the fixed classifier…"):
        reviews = cached_generation(seed, n_reviews)
        parts = split_reviews(reviews)
        model, classes, probabilities, baseline_predicted = cached_training(
            parts["train"], parts["validation"], parts["test"], seed
        )

    test = parts["test"]
    labels = test["true_label"].to_numpy()
    raw_predicted = classes[probabilities.to_numpy().argmax(axis=1)]
    model_metrics = sentiment_metrics(labels, raw_predicted, condition="TF-IDF before routing")
    baseline_metrics = sentiment_metrics(labels, baseline_predicted, condition="Lexicon baseline")
    route_a = routing_metrics(labels, probabilities, threshold=threshold_a)
    route_b = routing_metrics(labels, probabilities, threshold=threshold_b)
    routing_comparison = compare_thresholds(labels, probabilities, threshold_a, threshold_b)
    results = build_results(test, probabilities, threshold_a=threshold_a, threshold_b=threshold_b)
    visible = filter_results(
        results,
        topics=selected_topics,
        view=str(st.session_state["explorer_view"]),
        search=str(st.session_state["search"]),
    )

    settings = settings_payload(
        seed, scale, threshold_a, threshold_b, model.selected_c, selected_topics
    )
    with st.sidebar:
        st.download_button(
            "Download reproducible settings · JSON",
            data=settings_to_json(settings),
            file_name="sentiment_analysis_settings.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown('<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>', unsafe_allow_html=True)
    st.title("Sentiment Analysis Engine")
    st.markdown(
        """
**Decision to explore:** how much review coverage should be traded for confidence?
Compare thresholds A and B, then select a review to inspect its true class, influential
terms, lexicon decision and routing status. Neutral is a class; review is an abstention.
"""
    )
    st.markdown(
        '<p class="first-action">First action: compare the two confidence thresholds, then use the review selector to inspect one prediction.</p>',
        unsafe_allow_html=True,
    )

    model_errors = results[~results["model_correct"]]
    example = model_errors.iloc[0] if not model_errors.empty else results.iloc[0]
    if st.button("View Case Study", type="primary"):
        show_case_study(
            {
                "model_metrics": model_metrics,
                "baseline": baseline_metrics,
                "route_a": route_a,
                "route_b": route_b,
                "example": example,
                "n_reviews": n_reviews,
            }
        )

    st.markdown("### Fixed-probability routing summary")
    st.caption(
        f"Seed {seed} · {n_reviews:,} reviews · {len(test)} unseen-family test reviews · selected C {model.selected_c} · deltas are B minus A unless marked baseline"
    )
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Macro F1 before routing",
        f"{model_metrics.macro_f1:.3f}",
        f"{model_metrics.macro_f1 - baseline_metrics.macro_f1:+.3f} vs lexicon",
    )
    kpi2.metric(
        "Coverage · A", f"{route_a.coverage:.1%}", f"{route_b.coverage - route_a.coverage:+.1%}"
    )
    kpi3.metric(
        "Review queue · A",
        f"{route_a.review} reviews",
        f"{route_b.review - route_a.review:+d}",
        delta_color="inverse",
    )
    kpi4.metric(
        "Accepted macro F1 · A",
        f"{route_a.accepted_macro_f1:.3f}",
        f"{route_b.accepted_macro_f1 - route_a.accepted_macro_f1:+.3f}",
    )

    if visible.empty:
        st.warning(
            "No reviews match the current topic, filter and text search. Broaden the explorer controls to restore the linked views and CSV export."
        )
        st.dataframe(quality_report(reviews), use_container_width=True, hide_index=True)
        return

    visible_errors = visible[~visible["model_correct"]]
    review_options = visible["review_id"].tolist()
    if st.session_state["selected_review"] not in review_options:
        default_review = (
            visible_errors.iloc[0]["review_id"] if not visible_errors.empty else review_options[0]
        )
        st.session_state["selected_review"] = str(default_review)
    selected_review = str(st.session_state["selected_review"])
    selected = visible[visible["review_id"] == selected_review].iloc[0]
    confusion = confusion_frame(labels, raw_predicted)

    st.markdown("## Sentiment trends → review evidence")
    st.markdown(
        '<p class="section-note">The topic chart uses the filtered explorer records and highlights the selected topic. The confusion matrix always uses the complete test set and outlines the selected true/predicted cell. Patterns and text supplement color.</p>',
        unsafe_allow_html=True,
    )
    chart_left, chart_right = st.columns(2, gap="large")
    chart_left.plotly_chart(
        topic_sentiment_figure(topic_sentiment_counts(visible), selected["topic"]),
        use_container_width=True,
        config={"displaylogo": False},
    )
    chart_right.plotly_chart(
        confusion_figure(
            confusion,
            selected_true=selected["true_label"],
            selected_predicted=selected["predicted_label"],
        ),
        use_container_width=True,
        config={"displaylogo": False},
    )
    with st.expander("Topic trends and confusion · table alternative"):
        table_left, table_right = st.columns(2)
        table_left.dataframe(
            topic_sentiment_counts(visible), use_container_width=True, hide_index=True
        )
        table_right.dataframe(confusion, use_container_width=True)

    st.markdown("### Review explorer")
    explorer_column, detail_column = st.columns([1.55, 1], gap="large")
    with explorer_column:
        st.caption(
            f"{len(visible):,} matching reviews · use the keyboard-accessible selector at right; the CSV contains all matching rows"
        )
        st.dataframe(
            visible.head(150)[
                [
                    "review_id",
                    "text",
                    "topic",
                    "true_label",
                    "predicted_label",
                    "confidence",
                    "routed_a",
                    "model_correct",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "confidence": st.column_config.ProgressColumn(
                    format="percent", min_value=0.0, max_value=1.0
                )
            },
        )
    with detail_column:
        st.selectbox("Selected review", options=review_options, key="selected_review")
        selected_review = str(st.session_state["selected_review"])
        selected = visible[visible["review_id"] == selected_review].iloc[0]
        st.markdown(f'<div class="review-text">“{selected["text"]}”</div>', unsafe_allow_html=True)
        st.markdown(
            f"**{selected_review}** · topic **{selected['topic']}** · family **{selected['phrase_family']}**  \n"
            f"True label: **{selected['true_label']}**  \n"
            f"Model prediction: **{selected['predicted_label']}** · confidence **{selected['confidence']:.1%}**  \n"
            f"Threshold A route: **{selected['routed_a']}** · threshold B route: **{selected['routed_b']}**  \n"
            f"Lexicon prediction: **{selected['lexicon_predicted']}**  \n"
            f"Negation: **{bool(selected['negation'])}** · mixed: **{bool(selected['mixed'])}**"
        )
        if selected["routed_a"] == "review":
            st.warning("Review is an abstention caused by confidence, not a neutral prediction.")
        elif selected["predicted_label"] == "neutral":
            st.info("This is an accepted true-neutral model prediction, not an abstention.")
        if not selected["model_correct"]:
            st.error("Model error on an unseen phrase family.")
        st.markdown("**Influential terms for the predicted class**")
        st.dataframe(
            review_influential_terms(model, selected["text"], selected["predicted_label"]),
            use_container_width=True,
            hide_index=True,
            column_config={"contribution": st.column_config.NumberColumn(format="%.4f")},
        )

    st.markdown("## Clickable analysis workflow")
    tabs = st.tabs(
        [
            "1 · Inputs",
            "2 · Preparation",
            "3 · Analysis",
            "4 · Evaluation",
            "5 · Scenario comparison",
        ]
    )

    with tabs[0]:
        st.markdown("### Inputs · fictional feedback with explicit linguistic edge cases")
        st.markdown(
            "Each class has 20 phrase families. Reviews vary topic, sentiment phrase, punctuation and prefix; 6% receive deterministic typographical noise. Negation includes ‘not bad,’ ‘not good,’ ‘no problems’ and neutral ‘not rating yet.’ Mixed clauses include contrast and final-clause sentiment. No metadata is missing."
        )
        input_left, input_right = st.columns([1.4, 1])
        input_left.dataframe(reviews.head(15), use_container_width=True, hide_index=True)
        input_right.dataframe(quality_report(reviews), use_container_width=True, hide_index=True)
        st.markdown("**Actual split × true-label distribution**")
        st.dataframe(distribution_report(reviews), use_container_width=True, hide_index=True)
        st.markdown("**Actual topic distribution**")
        st.dataframe(topic_distribution(reviews), use_container_width=True, hide_index=True)

    with tabs[1]:
        st.markdown("### Preparation · no template or phrase-family leakage")
        st.markdown(
            "The 60 family IDs are split before fitting: 42 train, nine validation and nine test. All reviews from one family remain together. Exact texts are unique. TF-IDF vocabulary and IDF weights are learned from train text only, while test families provide unseen phrase structures for evaluation."
        )
        family_table = (
            reviews.groupby(["split", "true_label"])["phrase_family"]
            .nunique()
            .rename("families")
            .reset_index()
        )
        prep_left, prep_right = st.columns(2)
        prep_left.dataframe(family_table, use_container_width=True, hide_index=True)
        prep_right.markdown(
            f"**Train reviews:** {len(parts['train']):,}  \n"
            f"**Validation reviews:** {len(parts['validation']):,}  \n"
            f"**Test reviews:** {len(parts['test']):,}  \n"
            f"**TF-IDF vocabulary:** {len(model.pipeline.named_steps['tfidf'].vocabulary_):,} terms  \n"
            f"**N-gram range:** unigrams and bigrams  \n"
            f"**Test used for fitting/tuning:** no"
        )
        st.markdown("**Unseen test-family examples**")
        st.dataframe(
            test[["review_id", "phrase_family", "text", "true_label"]].head(15),
            use_container_width=True,
            hide_index=True,
        )

    with tabs[2]:
        st.markdown("### Analysis · linear weights over TF-IDF terms")
        st.markdown(
            "The modeling assumption is that weighted unigram and bigram evidence can separate sentiment without understanding full syntax. This can fail on unseen phrase frames, complex negation and mixed clauses. C is selected on validation macro F1; probabilities are then fixed for all routing experiments."
        )
        analysis_left, analysis_right = st.columns([1, 1.3])
        analysis_left.markdown("**Actual validation candidate scores**")
        analysis_left.dataframe(model.validation_scores, use_container_width=True, hide_index=True)
        analysis_left.markdown(
            f"Selected **C = {model.selected_c}**. The lexicon baseline uses the same test labels and explicit negation/final-clause rules."
        )
        analysis_right.markdown("**Global class coefficients · strongest positive terms**")
        analysis_right.dataframe(
            global_influential_terms(model), use_container_width=True, hide_index=True
        )
        st.markdown("**Selected-review contribution calculation**")
        st.caption(
            "Contribution = selected review's TF-IDF value × the predicted class's learned coefficient. Signs support or oppose that class."
        )
        st.dataframe(
            review_influential_terms(model, selected["text"], selected["predicted_label"]),
            use_container_width=True,
            hide_index=True,
        )

    with tabs[3]:
        st.markdown("### Evaluation · classification quality and routing reconciliation")
        metric_table = pd.DataFrame([model_metrics.to_dict(), baseline_metrics.to_dict()])
        st.dataframe(metric_table, use_container_width=True, hide_index=True)
        st.markdown(
            f"At threshold A, **{route_a.accepted} accepted + {route_a.review} review = {route_a.total_predictions} predictions**. At B, **{route_b.accepted} + {route_b.review} = {route_b.total_predictions}**. Neutral accepted predictions number **{route_a.neutral_accepted}** at A; **{route_a.neutral_routed_to_review}** raw-neutral predictions instead abstain. Those categories remain distinct throughout the explorer."
        )
        st.markdown("**Pre-routing confusion counts · complete test set**")
        st.dataframe(confusion, use_container_width=True)
        st.download_button(
            "Download filtered reviews · CSV",
            data=results_to_csv(visible),
            file_name="sentiment_filtered_reviews.csv",
            mime="text/csv",
            disabled=visible.empty,
        )
        st.caption(
            "CSV fields include text, family, true/predicted labels, confidence, both routes, baseline decision, correctness flags and all three class probabilities."
        )

    with tabs[4]:
        st.markdown("### Scenario comparison · confidence thresholds 0.55 and 0.80 by default")
        st.button(
            "Run one-click default scenario", key="default_scenario_main", on_click=reset_defaults
        )
        changes = scenario_changes(seed, scale, threshold_a, threshold_b, selected_topics)
        changed = changes[changes["Changed"]]
        if changed.empty:
            st.success(
                "No settings changed: this is the default seed, scale, topic set and 0.55/0.80 routing scenario."
            )
        else:
            st.warning(
                "Changed settings: "
                + "; ".join(changed["Setting"].tolist())
                + ". All other default settings remain unchanged."
            )
        st.dataframe(changes, use_container_width=True, hide_index=True)
        st.plotly_chart(routing_figure(routing_comparison), use_container_width=True)
        st.dataframe(
            routing_comparison[
                [
                    "threshold",
                    "total_predictions",
                    "accepted",
                    "review",
                    "coverage",
                    "macro_f1_before_routing",
                    "accepted_macro_f1",
                    "accepted_accuracy",
                    "neutral_accepted",
                    "neutral_routed_to_review",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("#### What changed and what did not")
        st.markdown(
            f"Raising threshold A to B reduces coverage from **{route_a.coverage:.1%} to {route_b.coverage:.1%}** and changes the review queue from **{route_a.review} to {route_b.review}**. Pre-routing macro F1 remains **{route_a.macro_f1_before_routing:.3f}** because probabilities and raw labels are unchanged. Accepted-only macro F1 changes from **{route_a.accepted_macro_f1:.3f} to {route_b.accepted_macro_f1:.3f}**, but this excludes the growing review queue."
        )
        st.markdown("#### A case where the method performs poorly")
        st.markdown(
            f"**{example['review_id']} · {example['text']}**  \n"
            f"True **{example['true_label']}**, model **{example['predicted_label']}**, confidence **{example['confidence']:.1%}**, lexicon **{example['lexicon_predicted']}**. The unseen phrase family leads the linear model to weight the wrong evidence. Its A/B routes are **{example['routed_a']} / {example['routed_b']}**."
        )
        st.info(
            "Interpretation boundary: all results are synthetic text measurements only. No real customer sentiment, operational savings or deployment history is claimed."
        )

    st.markdown("---")
    st.markdown(
        '<p class="small-mono">Standalone local project · phrase-family-disjoint evaluation · fixed probabilities · neutral and review remain distinct</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

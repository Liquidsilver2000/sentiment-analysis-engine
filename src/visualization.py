"""Plotly visualization helpers for the sentiment application."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

COLORS = {
    "negative": "#FF718D",
    "neutral": "#AAB8CA",
    "positive": "#42DCE8",
    "review": "#F4C95D",
}


def topic_sentiment_figure(counts: pd.DataFrame, selected_topic: str) -> go.Figure:
    figure = go.Figure()
    for label in ["negative", "neutral", "positive"]:
        frame = counts[counts["predicted_label"] == label]
        figure.add_trace(
            go.Bar(
                x=frame["topic"],
                y=frame["reviews"],
                name=label,
                marker_color=COLORS[label],
                opacity=1.0 if not selected_topic else 0.72,
            )
        )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101827",
        plot_bgcolor="#101827",
        title="Filtered predicted sentiment by topic",
        barmode="group",
        legend_title_text="Predicted",
        margin={"l": 35, "r": 20, "t": 55, "b": 35},
    )
    return figure


def confusion_figure(
    confusion: pd.DataFrame,
    *,
    selected_true: str,
    selected_predicted: str,
) -> go.Figure:
    labels = list(confusion.index)
    figure = go.Figure(
        go.Heatmap(
            z=confusion.to_numpy(),
            x=list(confusion.columns),
            y=labels,
            colorscale=[[0, "#101827"], [1, "#42DCE8"]],
            text=confusion.to_numpy(),
            texttemplate="%{text}",
            hovertemplate="True %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>",
        )
    )
    if selected_true in labels and selected_predicted in list(confusion.columns):
        row = labels.index(selected_true)
        column = list(confusion.columns).index(selected_predicted)
        figure.add_shape(
            type="rect",
            x0=column - 0.5,
            x1=column + 0.5,
            y0=row - 0.5,
            y1=row + 0.5,
            line={"color": "#F4C95D", "width": 3},
        )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101827",
        plot_bgcolor="#101827",
        title="Confusion matrix · complete test set",
        xaxis_title="Predicted label",
        yaxis_title="True label",
        margin={"l": 45, "r": 20, "t": 55, "b": 45},
    )
    return figure


def routing_figure(comparison: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=comparison["threshold"].astype(str),
            y=comparison["accepted"],
            name="Accepted",
            marker_color=COLORS["positive"],
        )
    )
    figure.add_trace(
        go.Bar(
            x=comparison["threshold"].astype(str),
            y=comparison["review"],
            name="Review",
            marker_color=COLORS["review"],
        )
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101827",
        plot_bgcolor="#101827",
        title="Accepted versus review routing",
        barmode="group",
        xaxis_title="Confidence threshold",
        yaxis_title="Predictions",
        margin={"l": 45, "r": 20, "t": 55, "b": 45},
    )
    return figure

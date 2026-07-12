"""utils/visualizer.py — Plotly charts for the NLP summarizer."""
from __future__ import annotations
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Tuple


_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_family="Segoe UI, system-ui, sans-serif",
    margin=dict(l=30, r=20, t=40, b=30),
    height=280,
)


def plot_length_comparison(orig_words: int, summ_words: int):
    fig = go.Figure(go.Bar(
        x=["Original", "Summary"],
        y=[orig_words, summ_words],
        marker_color=["#94a3b8", "#6366f1"],
        text=[f"{orig_words:,}", f"{summ_words:,}"],
        textposition="outside",
        width=0.4,
    ))
    fig.update_layout(
        **_LAYOUT,
        title="Word Count Comparison",
        title_font_size=13,
        yaxis=dict(gridcolor="#f1f5f9", showline=False),
        xaxis=dict(showline=False),
        showlegend=False,
    )
    return fig


def plot_keyword_frequency(keywords: List[Tuple[str, float]]):
    words  = [k for k, _ in keywords]
    scores = [round(s * 1000, 2) for _, s in keywords]
    fig = go.Figure(go.Bar(
        x=scores, y=words,
        orientation="h",
        marker=dict(
            color=scores,
            colorscale="Purples",
            showscale=False,
        ),
        text=[f"{s:.2f}" for s in scores],
        textposition="outside",
    ))
    fig.update_layout(
        **_LAYOUT,
        height=max(280, len(keywords) * 26),
        title="Keyword Importance Scores",
        title_font_size=13,
        yaxis=dict(autorange="reversed", showline=False, gridcolor="#f8fafc"),
        xaxis=dict(showline=False, gridcolor="#f1f5f9"),
    )
    return fig


def plot_compression_gauge(compression: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=compression,
        delta={"reference": 50, "valueformat": ".1f", "suffix": "%"},
        number={"suffix": "%", "font": {"size": 28, "color": "#6366f1"}},
        title={"text": "Compression Rate", "font": {"size": 13, "color": "#374151"}},
        gauge={
            "axis":     {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
            "bar":      {"color": "#6366f1"},
            "bgcolor":  "#f1f5f9",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  30],  "color": "#dbeafe"},
                {"range": [30, 60],  "color": "#ede9fe"},
                {"range": [60, 100], "color": "#fce7f3"},
            ],
            "threshold": {
                "line":  {"color": "#10b981", "width": 2},
                "thickness": 0.75,
                "value": 75,
            },
        },
    ))
    fig.update_layout(**_LAYOUT, height=260)
    return fig


def plot_rouge_scores(r1: float, r2: float, rl: float):
    fig = go.Figure()

    categories = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    values     = [r1, r2, rl]
    colors     = ["#6366f1", "#8b5cf6", "#a78bfa"]

    fig.add_trace(go.Bar(
        x=categories, y=values,
        marker_color=colors,
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        width=0.45,
    ))

    # Reference lines
    for ref, label, color in [(0.4, "Good (0.4)", "#10b981"), (0.2, "Fair (0.2)", "#f59e0b")]:
        fig.add_hline(y=ref, line_dash="dash", line_color=color,
                      annotation_text=label, annotation_position="top right",
                      annotation_font_size=10)

    fig.update_layout(
        **_LAYOUT,
        title="ROUGE Evaluation Scores",
        title_font_size=13,
        yaxis=dict(range=[0, max(max(values) * 1.3, 0.5)],
                   gridcolor="#f1f5f9", showline=False),
        xaxis=dict(showline=False),
        showlegend=False,
    )
    return fig


def plot_method_comparison(results: dict):
    """Bar chart comparing ROUGE scores across methods."""
    methods = list(results.keys())
    r1 = [results[m]["metrics"].get("rouge1", 0) for m in methods]
    r2 = [results[m]["metrics"].get("rouge2", 0) for m in methods]
    rl = [results[m]["metrics"].get("rougeL", 0) for m in methods]

    fig = go.Figure()
    for vals, name, color in [(r1,"ROUGE-1","#6366f1"),(r2,"ROUGE-2","#8b5cf6"),(rl,"ROUGE-L","#a78bfa")]:
        fig.add_trace(go.Bar(name=name, x=methods, y=vals, marker_color=color,
                             text=[f"{v:.3f}" for v in vals], textposition="outside"))

    fig.update_layout(
        **_LAYOUT, height=340,
        barmode="group",
        title="Method Comparison — ROUGE Scores",
        title_font_size=13,
        yaxis=dict(gridcolor="#f1f5f9", showline=False),
        xaxis=dict(showline=False),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig

"""Streamlit web interface for the TechLine Bank fraud detection system."""

from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

FALLBACK_FEATURES = ["Time", "Amount", *[f"V{i}" for i in range(1, 29)]]
DEFAULT_THRESHOLD = 0.5

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600;700&display=swap');

:root {
    --neon-cyan: #00FFCC;
    --neon-pink: #FF00FF;
    --neon-red: #FF003C;
    --bg: #0B0C10;
    --panel: #1F2833;
    --text: #C5C6C7;
}

@keyframes gradientFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes gridDrift {
    0% { transform: translate3d(0, 0, 0); }
    100% { transform: translate3d(48px, 48px, 0); }
}

@keyframes uploaderPulse {
    0%, 100% {
        border-color: #FF00FF;
        box-shadow: 0 0 14px rgba(255, 0, 255, 0.35),
                    inset 0 0 24px rgba(255, 0, 255, 0.08);
    }
    50% {
        border-color: #00FFCC;
        box-shadow: 0 0 26px rgba(0, 255, 204, 0.55),
                    inset 0 0 30px rgba(0, 255, 204, 0.10);
    }
}

@keyframes laserScan {
    0% { top: -8%; opacity: 0; }
    8% { opacity: 1; }
    92% { opacity: 1; }
    100% { top: 106%; opacity: 0; }
}

@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.20; }
}

@keyframes statusPulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.65; }
}

@keyframes cardGlow {
    0%, 100% { box-shadow: 0 0 14px rgba(0, 255, 204, 0.30); }
    50% { box-shadow: 0 0 26px rgba(255, 0, 255, 0.35); }
}

html, body, [class*="css"] {
    font-family: 'Rajdhani', 'Segoe UI', sans-serif;
}

.stApp {
    background: linear-gradient(-45deg, #0B0C10, #150A20, #062A2A, #0B0C10);
    background-size: 400% 400%;
    animation: gradientFlow 24s ease infinite;
    color: var(--text);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        linear-gradient(rgba(0, 255, 204, 0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 0, 255, 0.045) 1px, transparent 1px);
    background-size: 48px 48px;
    animation: gridDrift 14s linear infinite;
    -webkit-mask-image: radial-gradient(circle at 50% 30%, #000 20%, transparent 85%);
    mask-image: radial-gradient(circle at 50% 30%, #000 20%, transparent 85%);
}

[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background: transparent !important;
    position: relative;
    z-index: 1;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Orbitron', sans-serif !important;
    color: #FFFFFF !important;
    letter-spacing: 0.03em;
    text-shadow: 0 0 10px rgba(0, 255, 204, 0.55),
                 0 0 24px rgba(255, 0, 255, 0.25);
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: var(--text);
}

button, [role="button"], input, select,
[data-baseweb="select"], [data-testid="stSlider"],
[data-testid="stMetric"], [data-testid="stFileUploader"],
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"],
[data-testid="stExpander"], .hero, .insight-card, .empty-card {
    transition: all 0.4s ease-in-out !important;
}

.hero {
    position: relative;
    background: linear-gradient(125deg, rgba(11, 12, 16, 0.96), rgba(21, 10, 32, 0.92), rgba(6, 42, 42, 0.90));
    border: 1px solid rgba(0, 255, 204, 0.60);
    border-radius: 18px;
    padding: 2.1rem 2.4rem;
    margin-bottom: 1.2rem;
    overflow: hidden;
    box-shadow:
        0 0 18px rgba(0, 255, 204, 0.32),
        0 0 48px rgba(255, 0, 255, 0.16),
        inset 0 0 50px rgba(255, 0, 255, 0.05);
    animation: cardGlow 6s ease-in-out infinite;
}

.hero:hover {
    transform: translateY(-3px);
    border-color: var(--neon-pink);
    box-shadow:
        0 0 28px rgba(255, 0, 255, 0.50),
        0 0 62px rgba(0, 255, 204, 0.22);
}

.hero::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 18px;
    pointer-events: none;
    border: 1px solid rgba(255, 0, 255, 0.30);
    transform: translate(4px, 4px);
}

.hero .kicker {
    text-transform: uppercase;
    letter-spacing: 0.26em;
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--neon-cyan);
    text-shadow: 0 0 10px rgba(0, 255, 204, 0.85);
    margin-bottom: 0.7rem;
}

.hero h1 {
    font-size: 2.05rem;
    line-height: 1.22;
    margin: 0 0 0.7rem 0;
    font-weight: 900;
    color: #FFFFFF !important;
    text-shadow:
        0 0 12px rgba(0, 255, 204, 0.80),
        0 0 32px rgba(255, 0, 255, 0.50);
}

.hero p {
    margin: 0;
    max-width: 820px;
    color: #B8C2CC !important;
    font-size: 1rem;
    line-height: 1.6;
}

.hero .pill-row {
    margin-top: 1.15rem;
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.hero .pill {
    background: rgba(0, 255, 204, 0.05);
    border: 1px solid var(--neon-cyan);
    color: var(--neon-cyan);
    border-radius: 999px;
    padding: 0.28rem 0.8rem;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    box-shadow: 0 0 10px rgba(0, 255, 204, 0.28);
    transition: all 0.4s ease-in-out;
}

.hero .pill:nth-child(even) {
    border-color: var(--neon-pink);
    color: #FF8BFF;
    box-shadow: 0 0 10px rgba(255, 0, 255, 0.28);
}

.hero .pill:hover {
    transform: translateY(-2px) scale(1.05);
    box-shadow: 0 0 20px currentColor;
}

.status-banner {
    font-family: 'Orbitron', sans-serif;
    letter-spacing: 0.14em;
    font-size: 0.76rem;
    padding: 0.72rem 1rem;
    margin-bottom: 1rem;
    border: 1px solid var(--neon-cyan);
    border-radius: 9px;
    color: var(--neon-cyan);
    background: rgba(0, 255, 204, 0.045);
    box-shadow:
        0 0 18px rgba(0, 255, 204, 0.30),
        inset 0 0 20px rgba(0, 255, 204, 0.06);
    animation: statusPulse 2.2s ease-in-out infinite;
}

.status-banner .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--neon-cyan);
    box-shadow: 0 0 12px var(--neon-cyan);
    margin-right: 10px;
    animation: blink 1.1s infinite;
}

.status-banner.scanning {
    border-color: var(--neon-pink);
    color: #FF8BFF;
    background: rgba(255, 0, 255, 0.05);
    box-shadow:
        0 0 20px rgba(255, 0, 255, 0.40),
        inset 0 0 20px rgba(255, 0, 255, 0.08);
}

.status-banner.scanning .dot {
    background: var(--neon-pink);
    box-shadow: 0 0 12px var(--neon-pink);
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(16, 22, 29, 0.95), rgba(31, 40, 51, 0.92));
    border: 1px solid var(--neon-cyan);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    min-height: 118px;
    box-shadow:
        0 0 14px rgba(0, 255, 204, 0.30),
        inset 0 0 20px rgba(255, 0, 255, 0.05);
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px) scale(1.01);
    border-color: var(--neon-pink);
    box-shadow:
        0 0 24px rgba(255, 0, 255, 0.45),
        0 0 42px rgba(0, 255, 204, 0.18);
}

div[data-testid="stMetricLabel"] p {
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.8rem;
    font-weight: 700;
    color: #9AA5B1 !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.3;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] * {
    overflow: visible !important;
    white-space: normal !important;
    text-overflow: clip !important;
}

div[data-testid="stMetricValue"] {
    font-family: 'Orbitron', sans-serif;
    color: var(--neon-cyan) !important;
    font-weight: 700;
    text-shadow: 0 0 14px rgba(0, 255, 204, 0.70);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(11, 12, 16, 0.98), rgba(16, 24, 32, 0.97));
    border-right: 1px solid rgba(255, 0, 255, 0.70);
    box-shadow:
        6px 0 30px rgba(255, 0, 255, 0.20),
        inset -10px 0 40px rgba(0, 255, 204, 0.03);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4 {
    color: var(--neon-cyan) !important;
    text-shadow: 0 0 10px rgba(0, 255, 204, 0.65);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
    color: var(--text) !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] p {
    color: #9AA5B1 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #151A21 !important;
    border: 1px solid rgba(0, 255, 204, 0.45) !important;
    color: var(--text) !important;
    box-shadow: 0 0 8px rgba(0, 255, 204, 0.18);
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] div {
    color: var(--text) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(255, 0, 255, 0.35);
}

section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.03);
    border-color: rgba(255, 0, 255, 0.55);
    box-shadow: 0 0 12px rgba(255, 0, 255, 0.20);
}

div[data-testid="stFileUploader"] {
    position: relative;
    overflow: hidden;
    background: rgba(31, 40, 51, 0.65);
    border: 2px dashed var(--neon-pink);
    border-radius: 14px;
    padding: 1rem;
    animation: uploaderPulse 3s ease-in-out infinite;
}

div[data-testid="stFileUploader"]::after {
    content: "";
    position: absolute;
    left: 0;
    top: -8%;
    width: 100%;
    height: 2px;
    pointer-events: none;
    background: linear-gradient(90deg, transparent, #00FFCC, #FF00FF, transparent);
    box-shadow:
        0 0 14px #00FFCC,
        0 0 28px rgba(255, 0, 255, 0.65);
    animation: laserScan 3.4s linear infinite;
}

div[data-testid="stFileUploader"]:hover {
    transform: translateY(-2px);
    box-shadow:
        0 0 26px rgba(255, 0, 255, 0.45),
        0 0 52px rgba(0, 255, 204, 0.18),
        inset 0 0 32px rgba(0, 255, 204, 0.08);
}

div[data-testid="stFileUploader"] > label,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--text) !important;
}

.stButton > button,
div[data-testid="stDownloadButton"] > button,
div[data-testid="stFileUploader"] button {
    background: transparent !important;
    color: var(--neon-cyan) !important;
    border: 1px solid var(--neon-cyan) !important;
    border-radius: 8px !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.06em;
    box-shadow: 0 0 12px rgba(0, 255, 204, 0.35);
    transition: all 0.4s ease-in-out !important;
}

.stButton > button:hover,
div[data-testid="stDownloadButton"] > button:hover,
div[data-testid="stFileUploader"] button:hover {
    background: var(--neon-cyan) !important;
    color: #0B0C10 !important;
    border-color: var(--neon-cyan) !important;
    box-shadow:
        0 0 24px rgba(0, 255, 204, 0.90),
        0 0 48px rgba(0, 255, 204, 0.40);
    transform: translateY(-2px) scale(1.02);
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(0, 255, 204, 0.40);
    border-radius: 12px;
    box-shadow: 0 0 16px rgba(0, 255, 204, 0.18);
}

div[data-testid="stDataFrame"]:hover {
    border-color: var(--neon-pink);
    box-shadow:
        0 0 22px rgba(255, 0, 255, 0.35),
        0 0 44px rgba(0, 255, 204, 0.12);
}

div[data-testid="stDataFrame"] [role="row"] {
    transition: all 0.4s ease-in-out !important;
}

div[data-testid="stDataFrame"] [role="row"]:hover {
    background: rgba(0, 255, 204, 0.12) !important;
    box-shadow:
        inset 0 0 18px rgba(0, 255, 204, 0.30),
        0 0 14px rgba(0, 255, 204, 0.25) !important;
}

div[data-testid="stPlotlyChart"] {
    border: 1px solid rgba(255, 0, 255, 0.35);
    border-radius: 14px;
    padding: 0.4rem;
    background: rgba(15, 20, 26, 0.40);
    box-shadow: 0 0 18px rgba(255, 0, 255, 0.14);
}

div[data-testid="stPlotlyChart"]:hover {
    transform: translateY(-3px);
    border-color: var(--neon-cyan);
    box-shadow:
        0 0 24px rgba(0, 255, 204, 0.35),
        0 0 48px rgba(255, 0, 255, 0.14);
}

div[data-testid="stExpander"] details {
    background: rgba(31, 40, 51, 0.45);
    border: 1px solid rgba(0, 255, 204, 0.35);
    border-radius: 12px;
    box-shadow: 0 0 12px rgba(0, 255, 204, 0.12);
}

div[data-testid="stExpander"] details:hover {
    border-color: var(--neon-pink);
    box-shadow: 0 0 18px rgba(255, 0, 255, 0.25);
}

div[data-testid="stAlert"] {
    background: rgba(31, 40, 51, 0.94) !important;
    border: 1px solid rgba(255, 0, 255, 0.60) !important;
    border-radius: 12px;
    color: var(--text) !important;
    box-shadow: 0 0 16px rgba(255, 0, 255, 0.20);
}

.insight-card {
    background: linear-gradient(145deg, rgba(16, 22, 29, 0.95), rgba(31, 40, 51, 0.92));
    border: 1px solid var(--neon-pink);
    border-left: 5px solid var(--neon-cyan);
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    box-shadow:
        0 0 16px rgba(255, 0, 255, 0.25),
        inset 0 0 26px rgba(0, 255, 204, 0.04);
    margin-bottom: 1rem;
}

.insight-card:hover {
    transform: translateY(-3px);
    box-shadow:
        0 0 24px rgba(255, 0, 255, 0.45),
        0 0 48px rgba(0, 255, 204, 0.15);
}

.insight-card h4 {
    margin: 0 0 0.55rem 0;
    font-size: 0.95rem;
    color: var(--neon-cyan) !important;
    text-shadow: 0 0 8px rgba(0, 255, 204, 0.65);
}

.insight-card p {
    margin: 0.28rem 0;
    color: #B8C2CC;
    font-size: 0.92rem;
    line-height: 1.55;
}

.insight-card strong {
    color: #FFFFFF;
}

.empty-card {
    background: linear-gradient(160deg, rgba(16, 22, 29, 0.95), rgba(31, 40, 51, 0.92));
    border: 1px solid rgba(0, 255, 204, 0.45);
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    min-height: 158px;
    box-shadow: 0 0 14px rgba(0, 255, 204, 0.14);
}

.empty-card:hover {
    transform: translateY(-4px) scale(1.015);
    border-color: var(--neon-pink);
    box-shadow:
        0 0 24px rgba(255, 0, 255, 0.40),
        0 0 40px rgba(0, 255, 204, 0.12);
}

.empty-card .step {
    color: var(--neon-pink);
    font-family: 'Orbitron', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    text-shadow: 0 0 8px rgba(255, 0, 255, 0.75);
}

.empty-card h4 {
    margin: 0.5rem 0 0.35rem 0;
    font-size: 0.98rem;
}

.empty-card p {
    margin: 0;
    color: #9AA5B1;
    font-size: 0.88rem;
    line-height: 1.55;
}

.footer-note {
    color: #5E6B77;
    font-family: 'Orbitron', sans-serif;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-align: center;
    margin-top: 2rem;
}

::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}

::-webkit-scrollbar-track {
    background: #0B0C10;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #00FFCC, #FF00FF);
    border-radius: 10px;
    box-shadow: 0 0 10px rgba(0, 255, 204, 0.65);
}

::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #FF00FF, #00FFCC);
    box-shadow: 0 0 14px rgba(255, 0, 255, 0.85);
}
</style>
"""


@st.cache_resource(show_spinner=False)
def load_artifacts(model_mtime: float, scaler_mtime: float):
    """Load the serialized model and scaler, invalidating cache on retraining."""
    del model_mtime, scaler_mtime
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


@st.cache_data(show_spinner=False)
def load_metadata(metadata_mtime: float) -> dict:
    """Load optional training metadata."""
    del metadata_mtime
    if not METADATA_PATH.exists():
        return {}
    try:
        with METADATA_PATH.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {}


@st.cache_data(show_spinner=False)
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Read a CSV upload, retrying with Latin-1 if UTF-8 decoding fails."""
    try:
        return pd.read_csv(io.BytesIO(raw))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(raw), encoding="latin-1")


def score_transactions(
    model,
    scaler,
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Scale features and append fraud probabilities without altering raw values."""
    scale_columns = list(getattr(scaler, "feature_names_in_", ["Time", "Amount"]))
    missing_scale = [column for column in scale_columns if column not in df.columns]
    if missing_scale:
        raise ValueError(f"Columns needed by the scaler are missing: {missing_scale}")

    data = df.copy()
    model_input = data[feature_columns].copy()
    model_input[scale_columns] = scaler.transform(model_input[scale_columns])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)[:, 1]
    else:
        probabilities = model.predict(model_input).astype(float)

    data["Fraud Probability"] = probabilities
    return data


def highlight_fraud_rows(row: pd.Series) -> list[str]:
    """Paint flagged rows in neon red."""
    if row.get("Prediction") == "Fraud":
        return [
            "background-color: #3A0A18; color: #FF6B8A; font-weight: 700;"
        ] * len(row)
    return [""] * len(row)


def status_banner(text: str, scanning: bool = False) -> str:
    """Return the HTML for an animated system-status banner."""
    css_class = "status-banner scanning" if scanning else "status-banner"
    return (
        f'<div class="{css_class}"><span class="dot"></span>{text}</div>'
    )


def render_donut_chart(normal_count: int, fraud_count: int) -> None:
    """Render an animated, transparent neon donut chart."""
    total = normal_count + fraud_count
    fig = go.Figure(
        go.Pie(
            labels=["Normal", "Fraud"],
            values=[normal_count, fraud_count],
            hole=0.58,
            sort=False,
            marker=dict(
                colors=["#00FFCC", "#FF003C"],
                line=dict(color="#0B0C10", width=3),
            ),
            textinfo="label+percent",
            textfont=dict(family="Rajdhani", size=14, color="#FFFFFF"),
            hovertemplate=(
                "%{label}<br>%{value:,} transactions"
                "<br>%{percent}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=370,
        showlegend=True,
        legend=dict(
            orientation="h",
            y=-0.08,
            font=dict(family="Rajdhani", color="#C5C6C7", size=13),
        ),
        annotations=[
            dict(
                text=(
                    f"<b>{total:,}</b><br>"
                    "<span style='font-size:11px;color:#9AA5B1'>SCANNED</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(family="Orbitron", size=18, color="#00FFCC"),
            )
        ],
        transition_duration=1000,
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
        key="fraud_donut",
    )


def render_flagged_amounts(fraud_df: pd.DataFrame) -> None:
    """Render a neon bar chart of the largest flagged transactions."""
    st.markdown("#### TOP FLAGGED AMOUNTS")

    if fraud_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="NO FRAUD FLAGGED AT THIS THRESHOLD",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(family="Orbitron", size=14, color="#FF00FF"),
        )
    else:
        top = fraud_df.nlargest(10, "Amount")
        labels = [f"#{index + 1}" for index in range(len(top))]
        fig = go.Figure(
            go.Bar(
                x=labels,
                y=top["Amount"],
                customdata=top["Time"],
                marker=dict(
                    color="#FF003C",
                    line=dict(color="#FF00FF", width=1.5),
                ),
                text=[f"${value:,.0f}" for value in top["Amount"]],
                textposition="outside",
                textfont=dict(family="Rajdhani", size=12, color="#FF9BFF"),
                hovertemplate=(
                    "Transaction %{x}<br>Time: %{customdata:,.0f}"
                    "<br>Amount: $%{y:,.2f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10),
        height=300,
        font=dict(family="Rajdhani", color="#C5C6C7"),
        xaxis=dict(
            showgrid=False,
            title="Flagged transaction rank",
            title_font=dict(family="Rajdhani", size=12),
            tickfont=dict(color="#9AA5B1"),
        ),
        yaxis=dict(
            gridcolor="rgba(0,255,204,0.12)",
            zerolinecolor="rgba(0,255,204,0.30)",
            tickfont=dict(color="#9AA5B1"),
            title="Amount (USD)",
            title_font=dict(family="Rajdhani", size=12),
        ),
        transition_duration=1000,
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
        key="flagged_amounts",
    )


def render_hero() -> None:
    """Render the cyberpunk page header."""
    st.markdown(
        """
        <div class="hero">
            <div class="kicker">TechLine Bank // Fraud Intelligence Unit</div>
            <h1>AI Fraud Detection System - TechLine Bank</h1>
            <p>
                Upload a transaction export and let the Random Forest engine rank
                every record by fraud probability. Neon alerts highlight suspicious
                activity, while live controls let analysts tune the risk threshold
                without retraining the model.
            </p>
            <div class="pill-row">
                <span class="pill">Random Forest</span>
                <span class="pill">Class-weighted AI</span>
                <span class="pill">Neon Risk Engine</span>
                <span class="pill">Batch CSV Scoring</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Show onboarding instructions when no file has been uploaded."""
    st.markdown("### START A SCREENING")

    columns = st.columns(3)
    steps = [
        (
            "Step 01",
            "Prepare the export",
            "Use a CSV with the columns Time, Amount, V1-V28 and, optionally, "
            "the ground-truth label Class.",
        ),
        (
            "Step 02",
            "Upload the batch",
            "Drop the file into the neon uplink below. Rows are validated before "
            "any prediction is made.",
        ),
        (
            "Step 03",
            "Review the alerts",
            "Inspect the red-highlighted rows, tune the threshold, and export "
            "flagged transactions for follow-up.",
        ),
    ]

    for column, (step, title, body) in zip(columns, steps):
        with column:
            st.markdown(
                f"""
                <div class="empty-card">
                    <div class="step">{step}</div>
                    <h4>{title}</h4>
                    <p>{body}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    with st.expander("EXPECTED FILE FORMAT"):
        st.write(
            "The uploader accepts the original dataset schema or any export "
            "that contains at least the 30 model features:"
        )
        st.code(
            "Time, V1, V2, ..., V28, Amount[, Class]\n"
            "0.0, -1.359807, -0.072781, ..., 149.62[, 0]",
            language="text",
        )
        st.caption(
            "Extra columns such as transaction IDs are preserved in the results "
            "table and in the downloadable alert file. The Class column is not "
            "required for scoring; if present, it enables an optional "
            "ground-truth check."
        )

    st.info(
        "No dataset is bundled with this project. Download creditcard.csv "
        "from Kaggle, train the model with `python train_model.py`, and upload "
        "a transaction CSV here."
    )


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="AI Fraud Detection System - TechLine Bank",
        page_icon="\U0001f6e1\ufe0f",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_hero()

    status_slot = st.empty()
    status_slot.markdown(
        status_banner("SYSTEM ONLINE // AWAITING TRANSACTION UPLINK"),
        unsafe_allow_html=True,
    )

    artifacts_ready = MODEL_PATH.exists() and SCALER_PATH.exists()

    with st.sidebar:
        st.markdown("### TECHLINE // OPS")
        st.caption("NEON FRAUD CONTROL PANEL")

        threshold = st.slider(
            "DECISION THRESHOLD",
            min_value=0.05,
            max_value=0.95,
            value=DEFAULT_THRESHOLD,
            step=0.05,
            help=(
                "A transaction is flagged when its fraud probability is greater "
                "than or equal to this value. Lower thresholds increase recall "
                "at the cost of more false positives."
            ),
        )
        display_limit = st.selectbox(
            "ROWS SHOWN IN THE TABLE",
            options=[100, 500, 1000, 5000, "All"],
            index=1,
        )
        only_fraud = st.checkbox("SHOW ONLY FRAUDULENT TRANSACTIONS", value=False)

        st.divider()
        st.markdown("#### WORKFLOW")
        st.caption(
            "01 // Train the model\n"
            "02 // Upload a CSV\n"
            "03 // Tune the threshold\n"
            "04 // Export flagged alerts"
        )

        if artifacts_ready:
            st.divider()
            st.markdown("#### MODEL STATUS")
            st.caption(f"MODEL: {MODEL_PATH.name}")
            st.caption(f"SCALER: {SCALER_PATH.name}")

            metadata = load_metadata(
                METADATA_PATH.stat().st_mtime if METADATA_PATH.exists() else 0.0
            )
            if metadata:
                metrics = metadata.get("metrics", {})
                st.caption(
                    f"TRAINED: {metadata.get('trained_at_utc', 'unknown')}\n"
                    f"RECALL: {metrics.get('recall', 0):.3f} // "
                    f"PRECISION: {metrics.get('precision', 0):.3f}"
                )

        st.divider()
        st.caption("CASE B1 // ALMATY 2026")

    if not artifacts_ready:
        st.error(
            "Model artifacts were not found. Train the model before using the "
            "web interface."
        )
        st.code("python train_model.py", language="bash")
        st.caption(
            "The training script creates model.pkl and scaler.pkl in the project "
            "directory. See README.md for the full setup instructions."
        )
        st.stop()

    model_mtime = MODEL_PATH.stat().st_mtime
    scaler_mtime = SCALER_PATH.stat().st_mtime
    metadata_mtime = METADATA_PATH.stat().st_mtime if METADATA_PATH.exists() else 0.0

    try:
        model, scaler = load_artifacts(model_mtime, scaler_mtime)
    except Exception as exc:
        st.error(f"The model artifacts could not be loaded: {exc}")
        st.caption("Retrain the model with `python train_model.py`.")
        st.stop()

    metadata = load_metadata(metadata_mtime)
    feature_columns = (
        list(getattr(model, "feature_names_in_", []))
        or list(metadata.get("feature_columns", []))
        or FALLBACK_FEATURES
    )

    uploaded_file = st.file_uploader(
        "UPLOAD A TRANSACTION CSV FILE",
        type=["csv"],
        help="The file must contain Time, Amount, and the V1-V28 features.",
    )

    if uploaded_file is None:
        render_empty_state()
        st.markdown(
            '<div class="footer-note">TECHLINE BANK // AI FRAUD DETECTION '
            "SYSTEM // CASE B1 // ALMATY 2026</div>",
            unsafe_allow_html=True,
        )
        return

    source_key = (
        f"{uploaded_file.name}:{uploaded_file.size}:{model_mtime}:{scaler_mtime}"
    )
    cached_scores = st.session_state.get("scored_key") == source_key
    invalid_count = st.session_state.get("invalid_count", 0)

    if cached_scores and "scored" in st.session_state:
        scored = st.session_state["scored"]
    else:
        status_slot.markdown(
            status_banner(
                "SCANNING TRANSACTIONS // DECRYPTING RISK SIGNALS",
                scanning=True,
            ),
            unsafe_allow_html=True,
        )

        try:
            df = read_csv_bytes(uploaded_file.getvalue())
        except pd.errors.EmptyDataError:
            st.error("The uploaded file is empty. Please select a valid CSV export.")
            st.stop()
        except Exception as exc:
            st.error(f"The uploaded file could not be parsed as CSV: {exc}")
            st.stop()

        if df.empty:
            st.error("The uploaded CSV contains a header but no transaction rows.")
            st.stop()

        missing_columns = [
            column for column in feature_columns if column not in df.columns
        ]
        if missing_columns:
            preview = ", ".join(missing_columns[:10])
            suffix = " ..." if len(missing_columns) > 10 else ""
            st.error(
                f"The uploaded file is missing {len(missing_columns)} required "
                f"column(s): {preview}{suffix}"
            )
            st.markdown(
                "**Required schema:** `Time`, `Amount`, and `V1` through `V28`. "
                "Column names are case-sensitive."
            )
            with st.expander("COLUMNS FOUND IN THE UPLOADED FILE"):
                st.write(list(df.columns))
            st.stop()

        cleaned = df.copy()
        for column in feature_columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

        invalid_mask = cleaned[feature_columns].isna().any(axis=1)
        invalid_count = int(invalid_mask.sum())
        valid = cleaned.loc[~invalid_mask].copy()

        if valid.empty:
            st.error(
                "None of the rows contain valid numeric values for the required "
                "features, so no transactions could be scored."
            )
            st.stop()

        try:
            with st.spinner("SCORING TRANSACTIONS WITH THE RANDOM FOREST ENGINE ..."):
                scored = score_transactions(
                    model=model,
                    scaler=scaler,
                    df=valid,
                    feature_columns=feature_columns,
                )
        except Exception as exc:
            st.error(f"Scoring failed: {exc}")
            st.caption(
                "Confirm that the file matches the training schema and that the "
                "model artifacts were generated from the same feature set."
            )
            st.stop()

        st.session_state["scored"] = scored
        st.session_state["scored_key"] = source_key
        st.session_state["invalid_count"] = invalid_count

    if invalid_count:
        st.warning(
            f"{invalid_count:,} row(s) with missing or non-numeric feature "
            "values were excluded from scoring. All other rows were processed."
        )

    scored["Prediction"] = np.where(
        scored["Fraud Probability"] >= threshold, "Fraud", "Normal"
    )
    scored = scored.sort_values(
        "Fraud Probability", ascending=False
    ).reset_index(drop=True)

    total = len(scored)
    fraud_df = scored.loc[scored["Prediction"] == "Fraud"]
    fraud_count = len(fraud_df)
    fraud_rate = (fraud_count / total * 100.0) if total else 0.0
    amount_flagged = (
        float(pd.to_numeric(fraud_df["Amount"], errors="coerce").fillna(0.0).sum())
        if "Amount" in fraud_df.columns
        else 0.0
    )

    status_slot.markdown(
        status_banner(
            f"SYSTEM ONLINE // {fraud_count:,} THREAT(S) FLAGGED"
        ),
        unsafe_allow_html=True,
    )

    st.caption(
        f"FILE: **{uploaded_file.name}** // "
        f"SCORED {total:,} TRANSACTION(S) // "
        f"THRESHOLD {threshold:.0%}"
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric("TOTAL TRANSACTIONS", f"{total:,}")
    metric_columns[1].metric(
        "FRAUDULENT TRANSACTIONS DETECTED",
        f"{fraud_count:,}",
        help="Rows whose fraud probability is at or above the selected threshold.",
    )
    metric_columns[2].metric("FRAUD RATE", f"{fraud_rate:.2f}%")

    chart_column, insight_column = st.columns([1, 1.35])

    with chart_column:
        st.markdown("#### TRANSACTION COMPOSITION")
        render_donut_chart(total - fraud_count, fraud_count)

    with insight_column:
        st.markdown("#### SCREENING SUMMARY")

        if fraud_count:
            top_probability = float(scored.iloc[0]["Fraud Probability"])
            recommendation = (
                "Prioritise the highest-probability alerts for manual review "
                "before settlement. Lowering the threshold surfaces more "
                "suspicious cases but increases analyst workload."
            )
        else:
            top_probability = 0.0
            recommendation = (
                "No transactions crossed the current threshold. If the batch is "
                "expected to contain fraud, lower the threshold or validate the "
                "input data."
            )

        st.markdown(
            f"""
            <div class="insight-card">
                <h4>BATCH RISK OVERVIEW</h4>
                <p><strong>{fraud_count:,}</strong> of <strong>{total:,}</strong>
                transactions are flagged as fraudulent
                (<strong>{fraud_rate:.2f}%</strong>).</p>
                <p>Highest fraud probability in the batch:
                <strong>{top_probability:.2%}</strong>.</p>
                <p>Amount flagged as fraud:
                <strong>${amount_flagged:,.2f}</strong>.</p>
                <p>{recommendation}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        render_flagged_amounts(fraud_df)

    if "Class" in scored.columns:
        with st.expander("GROUND-TRUTH EVALUATION (OPTIONAL)"):
            truth = pd.to_numeric(scored["Class"], errors="coerce")
            truth_mask = truth.isin([0, 1])
            if not truth_mask.any():
                st.info(
                    "The Class column is present but contains no binary labels, "
                    "so ground-truth metrics cannot be computed."
                )
            else:
                y_true = truth.loc[truth_mask].astype(int)
                y_pred = (
                    scored.loc[truth_mask, "Prediction"] == "Fraud"
                ).astype(int)

                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

                cols = st.columns(3)
                cols[0].metric("PRECISION", f"{precision:.3f}")
                cols[1].metric("RECALL", f"{recall:.3f}")
                cols[2].metric("F1-SCORE", f"{f1:.3f}")

                st.dataframe(
                    pd.DataFrame(
                        matrix,
                        index=["Actual normal", "Actual fraud"],
                        columns=["Predicted normal", "Predicted fraud"],
                    ),
                    use_container_width=True,
                )
                st.caption(
                    "Metrics are computed at the selected threshold using the "
                    "labels supplied in the uploaded file."
                )

    st.markdown("### TRANSACTION-LEVEL RESULTS")

    view = fraud_df if only_fraud else scored
    if view.empty:
        st.success(
            "No fraudulent transactions were detected at the current threshold."
        )
    else:
        limit = None if display_limit == "All" else int(display_limit)
        visible = view.head(limit) if limit is not None else view

        lead_columns = [
            column
            for column in ("Prediction", "Fraud Probability")
            if column in visible
        ]
        other_columns = [
            column for column in visible.columns if column not in lead_columns
        ]
        table = visible[lead_columns + other_columns]

        formatters = {"Fraud Probability": "{:.2%}", "Time": "{:,.0f}"}
        if "Amount" in table.columns:
            formatters["Amount"] = "${:,.2f}"
        for column in table.columns:
            if column.startswith("V") and column[1:].isdigit():
                formatters[column] = "{:,.3f}"

        styled = table.style.apply(highlight_fraud_rows, axis=1).format(
            formatters, na_rep="-"
        )
        st.dataframe(styled, use_container_width=True, height=470)

        shown = len(visible)
        st.caption(
            f"Showing {shown:,} of {len(view):,} row(s). Rows are sorted by "
            "fraud probability; flagged transactions glow red."
        )

        csv_bytes = fraud_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "DOWNLOAD FLAGGED TRANSACTIONS (CSV)",
            data=csv_bytes,
            file_name="flagged_transactions.csv",
            mime="text/csv",
            disabled=fraud_count == 0,
        )

    st.markdown(
        '<div class="footer-note">TECHLINE BANK // AI FRAUD DETECTION SYSTEM // '
        "CASE B1 // ALMATY 2026</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
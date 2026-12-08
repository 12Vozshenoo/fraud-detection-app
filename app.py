"""Streamlit web interface for the TechLine Bank fraud detection system."""

from __future__ import annotations

import html
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go```python
"""Streamlit web interface for the TechLine Bank fraud detection system."""

from __future__ import annotations

import html
import io
import json
import time
from datetime import datetime, timezone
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
MAX_TABLE_ROWS = 1000
MAX_CSV_ROWS = 15000
SAMPLE_MODE = "Sample (Fast, 15k rows)"
FULL_MODE = "Full Dataset (All rows)"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;600;700;900&family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&display=swap');

:root {
    --bg: #140C0E;
    --panel: #22181A;
    --panel-2: #2A1E20;
    --border: #3A3A3A;
    --border-soft: #2F2F2F;
    --text: #F0EDE6;
    --muted: #A9A29A;
    --crimson: #E53935;
    --crimson-dark: #D32F2F;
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
        border-color: var(--border);
        box-shadow: 0 0 12px rgba(0, 0, 0, 0.45);
    }
    50% {
        border-color: var(--text);
        box-shadow: 0 0 22px rgba(240, 237, 230, 0.12);
    }
}

@keyframes laserScan {
    0% { top: -8%; opacity: 0; }
    8% { opacity: 1; }
    92% { opacity: 1; }
    100% { top: 106%; opacity: 0; }
}

@keyframes dotPulse {
    0%, 100% {
        transform: scale(1);
        opacity: 1;
    }
    50% {
        transform: scale(1.7);
        opacity: 0.45;
    }
}

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

html, body, [class*="css"] {
    font-family: 'EB Garamond', Georgia, serif;
}

.stApp {
    background-color: var(--bg);
    background-image:
        radial-gradient(circle at 12% 0%, rgba(240, 237, 230, 0.04), transparent 45%),
        radial-gradient(circle at 88% 100%, rgba(229, 57, 53, 0.06), transparent 45%),
        linear-gradient(-45deg, #140C0E, #1B1012, #140C0E, #1A0F11);
    background-size: 100% 100%, 100% 100%, 400% 400%;
    animation: gradientFlow 28s ease infinite;
    color: var(--text);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        linear-gradient(rgba(240, 237, 230, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(240, 237, 230, 0.035) 1px, transparent 1px);
    background-size: 48px 48px;
    animation: gridDrift 18s linear infinite;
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
    font-family: 'Cinzel', serif !important;
    color: #F0EDE6 !important;
    letter-spacing: 0.04em;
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

.reveal-on-scroll,
.hero,
.insight-card,
.empty-card,
.terminal,
div[data-testid="stMetric"],
div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"],
div[data-testid="stExpander"] {
    animation: fadeUp 0.9s ease-out both;
}

@supports (animation-timeline: view()) {
    .reveal-on-scroll,
    .hero,
    .insight-card,
    .empty-card,
    .terminal,
    div[data-testid="stMetric"],
    div[data-testid="stPlotlyChart"],
    div[data-testid="stDataFrame"],
    div[data-testid="stExpander"] {
        animation: fadeUp 1s ease-out both;
        animation-timeline: view();
        animation-range: entry 10% cover 30%;
    }
}

.hero {
    position: relative;
    background: linear-gradient(125deg, rgba(34, 24, 26, 0.98), rgba(42, 30, 32, 0.94), rgba(26, 16, 18, 0.96));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.1rem 2.4rem;
    margin-bottom: 1.2rem;
    overflow: hidden;
    box-shadow:
        0 0 18px rgba(0, 0, 0, 0.55),
        inset 0 0 46px rgba(0, 0, 0, 0.35);
}

.hero:hover {
    border-color: var(--text);
    box-shadow:
        0 0 24px rgba(240, 237, 230, 0.10),
        0 0 52px rgba(229, 57, 53, 0.08);
}

.hero::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 16px;
    pointer-events: none;
    border: 1px solid var(--border-soft);
    transform: translate(4px, 4px);
}

.hero .kicker {
    text-transform: uppercase;
    letter-spacing: 0.28em;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--muted);
    margin-bottom: 0.7rem;
}

.hero h1 {
    font-size: 2.05rem;
    line-height: 1.22;
    margin: 0 0 0.7rem 0;
    font-weight: 900;
    color: #F0EDE6 !important;
}

.hero p {
    margin: 0;
    max-width: 820px;
    color: #CFC9C0 !important;
    font-size: 1.02rem;
    line-height: 1.6;
}

.hero .pill-row {
    margin-top: 1.15rem;
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.hero .pill {
    background: rgba(240, 237, 230, 0.03);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 999px;
    padding: 0.28rem 0.8rem;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    transition: all 0.4s ease-in-out;
}

.hero .pill:nth-child(even) {
    border-color: var(--border-soft);
    color: var(--text);
}

.hero .pill:hover {
    transform: translateY(-2px) scale(1.05);
    border-color: var(--text);
}

.status-banner {
    font-family: 'Cinzel', serif;
    letter-spacing: 0.12em;
    font-size: 0.78rem;
    padding: 0.72rem 1rem;
    margin-bottom: 1rem;
    border: 1px solid var(--border);
    border-radius: 9px;
    color: var(--text);
    background: rgba(240, 237, 230, 0.03);
    box-shadow: 0 0 14px rgba(0, 0, 0, 0.45);
}

.status-banner .dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #4CAF50;
    box-shadow: 0 0 10px #4CAF50;
    margin-right: 10px;
    animation: dotPulse 1.6s ease-in-out infinite;
}

.status-banner.scanning {
    border-color: var(--crimson);
    color: #FF9A95;
    background: rgba(229, 57, 53, 0.06);
    box-shadow: 0 0 16px rgba(229, 57, 53, 0.30);
}

.status-banner.scanning .dot {
    background: var(--crimson);
    box-shadow: 0 0 10px var(--crimson);
}

div[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    min-height: 118px;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

div[data-testid="stMetric"]:hover {
    border-color: var(--text);
    box-shadow: 0 0 20px rgba(240, 237, 230, 0.10);
}

div[data-testid="stMetricLabel"] p {
    font-family: 'EB Garamond', serif;
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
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
    font-family: 'Cinzel', serif;
    color: #F0EDE6 !important;
    font-weight: 700;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(20, 12, 14, 0.99), rgba(34, 24, 26, 0.98));
    border-right: 1px solid var(--border);
    box-shadow: 6px 0 28px rgba(0, 0, 0, 0.5);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4 {
    color: #F0EDE6 !important;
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
    color: var(--muted) !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #1B1214 !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] div {
    color: var(--text) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--border-soft);
}

section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.03);
    border-color: var(--border);
}

div[data-testid="stFileUploader"] {
    position: relative;
    overflow: hidden;
    background: rgba(34, 24, 26, 0.75);
    border: 2px dashed var(--border);
    border-radius: 14px;
    padding: 1rem;
    animation: uploaderPulse 3.4s ease-in-out infinite;
}

div[data-testid="stFileUploader"]::after {
    content: "";
    position: absolute;
    left: 0;
    top: -8%;
    width: 100%;
    height: 2px;
    pointer-events: none;
    background: linear-gradient(90deg, transparent, #6A6A6A, #3A3A3A, transparent);
    box-shadow: 0 0 12px rgba(240, 237, 230, 0.25);
    animation: laserScan 3.6s linear infinite;
}

div[data-testid="stFileUploader"]:hover {
    border-color: var(--text);
    box-shadow: 0 0 20px rgba(240, 237, 230, 0.10);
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
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: 'Cinzel', serif !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.06em;
    transition: all 0.4s ease-in-out !important;
}

.stButton > button:hover,
div[data-testid="stDownloadButton"] > button:hover,
div[data-testid="stFileUploader"] button:hover {
    background: var(--text) !important;
    color: #140C0E !important;
    border-color: var(--text) !important;
    transform: translateY(-2px) scale(1.02);
}

div[data-testid="stSlider"] [role="slider"],
div[data-baseweb="slider"] [role="slider"] {
    background: var(--text) !important;
    border: 2px solid #140C0E !important;
    box-shadow: 0 0 8px rgba(240, 237, 230, 0.6) !important;
}

div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {
    background: #6A6A6A !important;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: #1B1214 !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}

div[data-testid="stNumberInput"] button {
    background: #1B1214 !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}

div[data-testid="stProgress"] div[role="progressbar"] > div,
div[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #6A6A6A, #F0EDE6) !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

div[data-testid="stDataFrame"]:hover {
    border-color: var(--text);
}

div[data-testid="stDataFrame"] [role="row"] {
    transition: all 0.4s ease-in-out !important;
}

div[data-testid="stDataFrame"] [role="row"]:hover {
    background: rgba(240, 237, 230, 0.08) !important;
}

div[data-testid="stPlotlyChart"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.4rem;
    background: rgba(34, 24, 26, 0.55);
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

div[data-testid="stPlotlyChart"]:hover {
    border-color: var(--text);
}

div[data-testid="stExpander"] details {
    background: rgba(34, 24, 26, 0.65);
    border: 1px solid var(--border);
    border-radius: 12px;
}

div[data-testid="stExpander"] details:hover {
    border-color: var(--text);
}

div[data-testid="stNotification"],
div[data-testid="stAlert"] {
    background: #2B211D !important;
    border: 1px solid #4A3B36 !important;
    border-radius: 8px !important;
    color: #F0EDE6 !important;
}

div[data-testid="stNotification"] *,
div[data-testid="stAlert"] * {
    color: #F0EDE6 !important;
}

.insight-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 5px solid var(--border-soft);
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
    margin-bottom: 1rem;
}

.insight-card:hover {
    border-left-color: var(--text);
}

.insight-card h4 {
    margin: 0 0 0.55rem 0;
    font-size: 0.98rem;
    color: #F0EDE6 !important;
}

.insight-card p {
    margin: 0.28rem 0;
    color: #CFC9C0;
    font-size: 0.96rem;
    line-height: 1.55;
}

.insight-card strong {
    color: #FFFFFF;
}

.empty-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    min-height: 158px;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

.empty-card:hover {
    border-color: var(--text);
}

.empty-card .step {
    color: var(--muted);
    font-family: 'Cinzel', serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
}

.empty-card h4 {
    margin: 0.5rem 0 0.35rem 0;
    font-size: 1rem;
}

.empty-card p {
    margin: 0;
    color: var(--muted);
    font-size: 0.92rem;
    line-height: 1.55;
}

.stream-approved {
    font-family: 'Cinzel', serif;
    font-size: 1rem;
    letter-spacing: 0.05em;
    color: #C7D8A8;
    background: rgba(120, 140, 90, 0.12);
    border: 1px solid #6E7D4E;
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin: 0.3rem 0;
}

.stream-blocked {
    font-family: 'Cinzel', serif;
    font-size: 1rem;
    letter-spacing: 0.05em;
    color: #FF9A95;
    background: rgba(229, 57, 53, 0.12);
    border: 1px solid var(--crimson);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin: 0.3rem 0;
}

.terminal {
    background: #0A0507;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-family: 'Courier New', 'Consolas', monospace;
    font-size: 0.85rem;
    line-height: 1.8;
    color: #C9BFAE;
    box-shadow: inset 0 0 30px rgba(0, 0, 0, 0.85);
    white-space: pre-wrap;
}

.terminal .t-system { color: #8C8C8C; }
.terminal .t-info { color: #CFC9C0; }
.terminal .t-scan { color: #F0EDE6; }
.terminal .t-alert { color: #E53935; font-weight: 700; }
.terminal .t-success { color: #7BB661; }

.footer-note {
    color: #8C7A6E;
    font-family: 'Cinzel', serif;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-align: center;
    margin-top: 2rem;
}

::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}

::-webkit-scrollbar-track {
    background: #140C0E;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #6A6A6A, #3A3A3A);
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #8A8A8A, #4A4A4A);
}
</style>
"""


def _field(obj, key, default=None):
    """Read a key from a dict-like or attribute-based object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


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
def read_csv_bytes(raw: bytes, nrows: int | None = MAX_CSV_ROWS) -> pd.DataFrame:
    """Read a CSV upload, optionally capping the number of rows."""
    try:
        return pd.read_csv(io.BytesIO(raw), nrows=nrows)
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(raw), encoding="latin-1", nrows=nrows)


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
    """Paint flagged rows in deep crimson."""
    if row.get("Prediction") == "Fraud":
        return [
            "background-color: #3A1719; color: #FF9A95; font-weight: 700;"
        ] * len(row)
    return [""] * len(row)


def status_banner(text: str, scanning: bool = False) -> str:
    """Return the HTML for an animated system-status banner with a pulsing dot."""
    css_class = "status-banner scanning" if scanning else "status-banner"
    return f'<div class="{css_class}"><span class="dot"></span>{text}</div>'


def animate_counters(
    total_slot,
    fraud_slot,
    total: int,
    fraud_count: int,
    duration: float = 1.5,
) -> None:
    """Count the Total and Fraud metrics up from zero."""
    steps = 120
    delay = duration / steps
    for step in range(steps + 1):
        fraction = step / steps
        total_slot.metric("TOTAL TRANSACTIONS", f"{int(round(total * fraction)):,}")
        fraud_slot.metric(
            "FRAUDULENT TRANSACTIONS DETECTED",
            f"{int(round(fraud_count * fraction)):,}",
        )
        if step < steps:
            time.sleep(delay)


def render_donut_chart(
    normal_count: int,
    fraud_count: int,
    amount_at_risk: float,
    total: int,
    animate: bool = True,
) -> None:
    """Render the animated, clickable Transaction Composition donut."""
    chart_placeholder = st.empty()

    def build(values: list[int]) -> go.Figure:
        normal_value, fraud_value = values
        normal_hover = f"Normal Transactions: {normal_count:,}"
        fraud_hover = (
            "<b>CRITICAL: Fraud Detected</b><br>"
            f"Transactions: {fraud_count:,}<br>"
            f"Amount at Risk: ${amount_at_risk:,.2f}"
        )
        figure = go.Figure(
            go.Pie(
                labels=["Normal", "Fraud"],
                values=[normal_value, fraud_value],
                hole=0.55,
                sort=False,
                direction="clockwise",
                marker=dict(
                    colors=["#4A3B36", "#E53935"],
                    line=dict(color="#140C0E", width=2),
                ),
                textinfo="label+percent",
                textposition="outside",
                textfont=dict(family="EB Garamond", size=14, color="#F0EDE6"),
                customdata=[normal_hover, fraud_hover],
                hovertemplate="%{customdata}<extra></extra>",
                automargin=True,
            )
        )
        figure.update_traces(
            marker=dict(line=dict(color="#140C0E", width=2)),
        )
        figure.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=60, b=60, l=40, r=40),
            height=430,
            showlegend=True,
            legend=dict(
                orientation="h",
                y=-0.2,
                x=0.5,
                xanchor="center",
                font=dict(family="EB Garamond", color="#F0EDE6", size=13),
            ),
            annotations=[
                dict(
                    text=f"<b>SCANNED</b><br>{total:,}",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(family="Cinzel", size=15, color="#F0EDE6"),
                )
            ],
            transition_duration=2000,
        )
        return figure

    if animate:
        for step in range(1, 11):
            dummy_normal = int(normal_count * (step / 10))
            dummy_fraud = int(fraud_count * (step / 10))
            chart_placeholder.plotly_chart(
                build([dummy_normal, dummy_fraud]),
                use_container_width=True,
                config={"displayModeBar": False},
                key=f"fraud_donut_step_{step}",
            )
            time.sleep(0.1)

    event = None
    try:
        event = chart_placeholder.plotly_chart(
            build([normal_count, fraud_count]),
            use_container_width=True,
            config={"displayModeBar": False},
            on_select="rerun",
            selection_mode="points",
            key="fraud_donut",
        )
    except TypeError:
        event = chart_placeholder.plotly_chart(
            build([normal_count, fraud_count]),
            use_container_width=True,
            config={"displayModeBar": False},
            key="fraud_donut",
        )

    st.session_state["donut_animated"] = True

    selection = _field(event, "selection")
    points = _field(selection, "points", []) or []
    if points:
        point = points[0]
        label = _field(point, "label")
        if label not in ("Normal", "Fraud"):
            point_index = _field(point, "point_index", _field(point, "pointNumber"))
            label = {0: "Normal", 1: "Fraud"}.get(point_index)
        if label in ("Normal", "Fraud"):
            signature = f"chart::{label}"
            if (
                st.session_state.get("chart_ignore") != signature
                and st.session_state.get("chart_sig") != signature
            ):
                st.session_state["chart_sig"] = signature
                st.session_state["chart_filter"] = label


def render_flagged_amounts(fraud_df: pd.DataFrame) -> None:
    """Render a crimson alarm bar chart of the largest flagged transactions."""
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
            font=dict(family="Cinzel", size=14, color="#E53935"),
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
                    color="#E53935",
                    line=dict(color="#3A3A3A", width=1.5),
                ),
                text=[f"${value:,.0f}" for value in top["Amount"]],
                textposition="outside",
                textfont=dict(family="EB Garamond", size=13, color="#F0EDE6"),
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
        font=dict(family="EB Garamond", color="#F0EDE6"),
        xaxis=dict(
            showgrid=False,
            title="Flagged transaction rank",
            title_font=dict(family="EB Garamond", size=12),
            tickfont=dict(color="#A9A29A"),
        ),
        yaxis=dict(
            gridcolor="rgba(240,237,230,0.08)",
            zerolinecolor="rgba(240,237,230,0.2)",
            tickfont=dict(color="#A9A29A"),
            title="Amount (USD)",
            title_font=dict(family="EB Garamond", size=12),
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
    """Render the gothic page header."""
    st.markdown(
        """
        <div class="hero reveal-on-scroll">
            <div class="kicker">TechLine Bank // Fraud Intelligence Unit</div>
            <h1>AI Fraud Detection System - TechLine Bank</h1>
            <p>
                Upload a transaction export and let the Random Forest engine rank
                every record by fraud probability. Crisp monochrome controls let
                analysts tune the risk threshold without retraining the model,
                while crimson alerts mark every suspicious transaction.
            </p>
            <div class="pill-row">
                <span class="pill">Random Forest</span>
                <span class="pill">Class-weighted AI</span>
                <span class="pill">Explainable Alerts</span>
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
            "Drop the file into the scanner below. Rows are validated before "
            "any prediction is made.",
        ),
        (
            "Step 03",
            "Review the alerts",
            "Inspect the crimson-highlighted rows, tune the threshold, and export "
            "flagged transactions for follow-up.",
        ),
    ]

    for column, (step, title, body) in zip(columns, steps):
        with column:
            st.markdown(
                f"""
                <div class="empty-card reveal-on-scroll">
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


def render_explanation(row: pd.Series) -> None:
    """Render a per-transaction explanation panel (XAI drill-down)."""
    st.markdown("### TRANSACTION DETAILS & EXPLANATION")

    try:
        amount = float(
            pd.to_numeric(pd.Series([row.get("Amount")]), errors="coerce")
            .fillna(0.0)
            .iloc[0]
        )
    except Exception:
        amount = 0.0
    try:
        trans_time = float(
            pd.to_numeric(pd.Series([row.get("Time")]), errors="coerce")
            .fillna(0.0)
            .iloc[0]
        )
    except Exception:
        trans_time = 0.0
    probability = float(row.get("Fraud Probability", 0.0))
    verdict = row.get("Prediction", "Normal")

    details = st.columns(4)
    details[0].metric("AMOUNT", f"${amount:,.2f}")
    details[1].metric("TIME", f"{trans_time:,.0f}")
    details[2].metric("FRAUD PROBABILITY", f"{probability:.2%}")
    details[3].metric("VERDICT", verdict)

    feature_impacts: dict[str, float] = {}
    for column in row.index:
        if column.startswith("V") and column[1:].isdigit():
            try:
                value = abs(float(row[column]))
            except (TypeError, ValueError):
                continue
            if pd.notna(value):
                feature_impacts[column] = value

    top_features = sorted(
        feature_impacts.items(), key=lambda item: item[1], reverse=True
    )[:3]

    st.markdown("#### TOP 3 INFLUENTIAL FEATURES")
    if not top_features:
        st.info("No V1-V28 features are available for this transaction.")
    else:
        tallest = top_features[0][1] or 1.0
        for name, value in top_features:
            ratio = max(0.0, min(1.0, value / tallest))
            st.markdown(f"**{name}** &nbsp;—&nbsp; impact score `{value:.3f}`")
            st.progress(ratio)
        st.caption(
            "Feature impact is approximated from the transaction's strongest "
            "absolute standardized feature values (V1-V28)."
        )


def generate_report(
    total: int,
    fraud_count: int,
    amount_saved: float,
    net_savings: float,
    threshold: float,
) -> tuple[bytes, str, str]:
    """Generate a PDF report, falling back to a formatted text file."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "TechLine Bank - Fraud Detection Report",
        "",
        f"Generated: {generated}",
        f"Decision threshold: {threshold:.0%}",
        "",
        f"Total Transactions: {total:,}",
        f"Fraud Detected: {fraud_count:,}",
        f"Amount Saved: ${amount_saved:,.2f}",
        f"Net Savings: ${net_savings:,.2f}",
    ]
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 18)
        pdf.multi_cell(0, 10, "TechLine Bank - Fraud Detection Report")
        pdf.ln(4)
        pdf.set_font("Helvetica", size=12)
        for line in lines[1:]:
            pdf.multi_cell(0, 8, line)
        raw = pdf.output()
        if isinstance(raw, str):
            data = raw.encode("latin-1")
        else:
            data = bytes(raw)
        return data, "fraud_report.pdf", "application/pdf"
    except Exception:
        return ("\n".join(lines) + "\n").encode("utf-8"), "report.txt", "text/plain"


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
        st.caption("GOTHIC FRAUD CONTROL PANEL")

        processing_mode = st.radio(
            "Processing Mode",
            [SAMPLE_MODE, FULL_MODE],
            help=(
                "Sample mode reads the first 15,000 rows for speed. Full Dataset "
                "mode processes every uploaded row and may be slower."
            ),
        )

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
        st.markdown("#### BUSINESS IMPACT SETTINGS")
        avg_fraud_amount = st.number_input(
            "Average Fraud Amount ($)",
            min_value=0.0,
            value=122.0,
            step=1.0,
        )
        review_cost = st.number_input(
            "Cost per Manual Review ($)",
            min_value=0.0,
            value=15.0,
            step=1.0,
        )
        simulate_clicked = st.button(
            "Simulate Live Transactions",
            use_container_width=True,
        )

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

    if processing_mode == SAMPLE_MODE:
        st.caption("Processing a sample of 15,000 rows.")
    else:
        st.warning(
            "Processing full dataset. This may take a moment depending on file size."
        )

    source_key = (
        f"{uploaded_file.name}:{uploaded_file.size}:{model_mtime}:"
        f"{scaler_mtime}:{processing_mode}"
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

        nrows = MAX_CSV_ROWS if processing_mode == SAMPLE_MODE else None

        try:
            df = read_csv_bytes(uploaded_file.getvalue(), nrows=nrows)
        except pd.errors.EmptyDataError:
            st.error("The uploaded file is empty. Please select a valid CSV export.")
            st.stop()
        except Exception as exc:
            st.error(
                f"The uploaded file could not be parsed as CSV (file may be too "
                f"large or malformed): {exc}"
            )
            st.stop()

        if df.empty:
            st.error("The uploaded CSV contains a header but no transaction rows.")
            st.stop()

        st.session_state["debug_rows_loaded"] = int(len(df))
        if "Class" in df.columns:
            class_series = pd.to_numeric(df["Class"], errors="coerce")
            st.session_state["debug_has_class"] = True
            st.session_state["debug_actual_fraud"] = int((class_series == 1).sum())
            st.session_state["debug_actual_normal"] = int((class_series == 0).sum())
        else:
            st.session_state["debug_has_class"] = False
            st.session_state["debug_actual_fraud"] = 0
            st.session_state["debug_actual_normal"] = 0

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

        scan_total = len(valid)
        progress_bar = st.progress(0)
        progress_text = st.empty()
        scan_steps = 40
        for scan_step in range(scan_steps + 1):
            fraction = scan_step / scan_steps
            scanned = int(scan_total * fraction)
            progress_text.markdown(
                f"**SCANNING TRANSACTIONS... {scanned:,} / {scan_total:,}**"
            )
            progress_bar.progress(int(fraction * 100))
            if scan_step < scan_steps:
                time.sleep(2.0 / scan_steps)
        progress_text.empty()
        progress_bar.empty()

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
        st.session_state["donut_animated"] = False
        st.session_state.pop("counter_token", None)
        st.session_state["chart_filter"] = None
        st.session_state["chart_sig"] = None
        st.session_state["chart_ignore"] = None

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

    y_pred = (scored["Prediction"] == "Fraud").astype(int).to_numpy()

    has_class_column = "Class" in scored.columns
    if has_class_column:
        class_values = pd.to_numeric(scored["Class"], errors="coerce")
        chart_fraud_count = int((class_values == 1).sum())
        chart_normal_count = int((class_values == 0).sum())
    else:
        chart_fraud_count = int((y_pred == 1).sum())
        chart_normal_count = int((y_pred == 0).sum())

    chart_total = chart_fraud_count + chart_normal_count

    with st.expander("🔍 Debug: Data Verification"):
        rows_loaded = int(st.session_state.get("debug_rows_loaded", len(scored)))
        st.write(f"Total rows loaded: {rows_loaded:,}")
        debug_has_class = st.session_state.get("debug_has_class", has_class_column)
        if debug_has_class:
            st.write(
                "Actual Fraud in file (Class == 1): "
                f"{int(st.session_state.get('debug_actual_fraud', chart_fraud_count)):,}"
            )
            st.write(
                "Actual Normal in file (Class == 0): "
                f"{int(st.session_state.get('debug_actual_normal', chart_normal_count)):,}"
            )
        else:
            st.write("No Class column")
        st.write(f"Model Predicted Fraud: {int((y_pred == 1).sum()):,}")
        st.write(f"Model Predicted Normal: {int((y_pred == 0).sum()):,}")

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
        status_banner(f"SYSTEM ONLINE // {fraud_count:,} THREAT(S) FLAGGED"),
        unsafe_allow_html=True,
    )

    st.caption(
        f"FILE: **{uploaded_file.name}** // "
        f"SCORED {total:,} TRANSACTION(S) // "
        f"THRESHOLD {threshold:.0%}"
    )

    if "Class" in scored.columns:
        truth = pd.to_numeric(scored["Class"], errors="coerce")
        truth_mask = truth.isin([0, 1])
        if truth_mask.any():
            true_positive = int(
                (
                    (truth.loc[truth_mask] == 1)
                    & (scored.loc[truth_mask, "Prediction"] == "Fraud")
                ).sum()
            )
            false_positive = int(
                (
                    (truth.loc[truth_mask] == 0)
                    & (scored.loc[truth_mask, "Prediction"] == "Fraud")
                ).sum()
            )
            has_truth = True
        else:
            true_positive = fraud_count
            false_positive = 0
            has_truth = False
    else:
        true_positive = fraud_count
        false_positive = 0
        has_truth = False

    amount_saved = true_positive * avg_fraud_amount
    total_review_cost = false_positive * review_cost
    net_savings = amount_saved - total_review_cost

    st.markdown("### BUSINESS IMPACT SUMMARY")
    impact_columns = st.columns(3)
    impact_columns[0].metric("AMOUNT SAVED", f"${amount_saved:,.2f}")
    impact_columns[1].metric("REVIEW COST", f"${total_review_cost:,.2f}")
    impact_columns[2].metric("NET SAVINGS", f"${net_savings:,.2f}")
    if has_truth:
        st.caption(
            f"True positives: {true_positive:,} // False positives: "
            f"{false_positive:,} (from the Class column)."
        )
    else:
        st.caption(
            "Ground truth unavailable, so all flagged transactions are counted as "
            "true positives and review cost is estimated at $0."
        )

    report_bytes, report_name, report_mime = generate_report(
        total=total,
        fraud_count=fraud_count,
        amount_saved=amount_saved,
        net_savings=net_savings,
        threshold=threshold,
    )
    st.download_button(
        "DOWNLOAD PDF REPORT",
        data=report_bytes,
        file_name=report_name,
        mime=report_mime,
    )

    chart_column, insight_column = st.columns([1, 1.35])

    with chart_column:
        donut_title = (
            "GROUND TRUTH COMPOSITION"
            if has_class_column
            else "MODEL PREDICTION COMPOSITION"
        )
        st.markdown(f"#### {donut_title}")
        render_donut_chart(
            normal_count=chart_normal_count,
            fraud_count=chart_fraud_count,
            amount_at_risk=amount_flagged,
            total=chart_total,
            animate=not st.session_state.get("donut_animated", False),
        )
        if st.session_state.get("chart_filter"):
            st.caption(
                f"Donut drill-down active: showing only "
                f"**{st.session_state['chart_filter']}** transactions."
            )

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
            <div class="insight-card reveal-on-scroll">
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

    counter_token = f"counters::{source_key}"
    metric_columns = st.columns(3)
    total_slot = metric_columns[0].empty()
    fraud_slot = metric_columns[1].empty()
    metric_columns[2].metric("FRAUD RATE", f"{fraud_rate:.2f}%")

    if st.session_state.get("counter_token") == counter_token:
        total_slot.metric("TOTAL TRANSACTIONS", f"{total:,}")
        fraud_slot.metric("FRAUDULENT TRANSACTIONS DETECTED", f"{fraud_count:,}")
    else:
        time.sleep(1.5)
        animate_counters(total_slot, fraud_slot, total, fraud_count)
        st.session_state["counter_token"] = counter_token

    if simulate_clicked:
        st.markdown("### LIVE STREAM SIMULATION")
        stream_slot = st.empty()
        stream_sample = scored.sample(n=min(10, len(scored)))
        for _, stream_row in stream_sample.iterrows():
            try:
                stream_amount = float(
                    pd.to_numeric(
                        pd.Series([stream_row.get("Amount")]), errors="coerce"
                    )
                    .fillna(0.0)
                    .iloc[0]
                )
            except Exception:
                stream_amount = 0.0
            stream_probability = float(stream_row.get("Fraud Probability", 0.0))
            if stream_probability >= threshold:
                stream_slot.markdown(
                    f'<div class="stream-blocked">&#9679; BLOCKED: '
                    f"${stream_amount:,.2f} &mdash; FRAUD ALERT</div>",
                    unsafe_allow_html=True,
                )
            else:
                stream_slot.markdown(
                    f'<div class="stream-approved">&#9679; APPROVED: '
                    f"${stream_amount:,.2f}</div>",
                    unsafe_allow_html=True,
                )
            time.sleep(0.1)
        st.caption("Live stream simulation complete — 10 transactions inspected.")

    st.markdown("### TRANSACTION-LEVEL RESULTS")

    if st.session_state.get("chart_filter"):
        filter_info = st.columns([3, 1])
        filter_info[0].caption(
            f"Donut filter active → showing only "
            f"**{st.session_state['chart_filter']}** transactions."
        )
        if filter_info[1].button("Clear chart filter", use_container_width=True):
            st.session_state["chart_filter"] = None
            st.session_state["chart_ignore"] = st.session_state.get("chart_sig")

    amount_numeric = pd.to_numeric(scored["Amount"], errors="coerce")
    amount_min = float(amount_numeric.min()) if amount_numeric.notna().any() else 0.0
    amount_max = float(amount_numeric.max()) if amount_numeric.notna().any() else 1.0
    if amount_max <= amount_min:
        amount_max = amount_min + 1.0
    amount_step = max(1.0, round((amount_max - amount_min) / 100.0, 2))

    filter_columns = st.columns(2)
    filter_min = filter_columns[0].number_input(
        "Filter by Minimum Amount",
        min_value=0.0,
        max_value=amount_max,
        value=amount_min,
        step=amount_step,
    )
    filter_max = filter_columns[1].number_input(
        "Filter by Maximum Amount",
        min_value=0.0,
        max_value=amount_max,
        value=amount_max,
        step=amount_step,
    )

    if filter_min > filter_max:
        st.warning(
            "Minimum amount exceeds maximum amount; the filters were reset to the "
            "full range."
        )
        filter_min, filter_max = amount_min, amount_max

    view = fraud_df if only_fraud else scored
    view = view[(view["Amount"] >= filter_min) & (view["Amount"] <= filter_max)]

    chart_filter = st.session_state.get("chart_filter")
    if chart_filter == "Fraud":
        view = view[view["Prediction"] == "Fraud"]
    elif chart_filter == "Normal":
        view = view[view["Prediction"] == "Normal"]

    if view.empty:
        st.success("No transactions match the current filters and threshold.")
    else:
        total_view = len(view)
        limit = None if display_limit == "All" else int(display_limit)
        if limit is not None:
            view = view.head(limit)

        if total_view > MAX_TABLE_ROWS:
            st.caption(
                f"Showing first {MAX_TABLE_ROWS:,} rows out of {total:,} "
                "transactions."
            )
            display = view.head(MAX_TABLE_ROWS)
        else:
            display = view

        lead_columns = [
            column
            for column in ("Prediction", "Fraud Probability")
            if column in display
        ]
        other_columns = [
            column for column in display.columns if column not in lead_columns
        ]
        table = display[lead_columns + other_columns]

        formatters = {"Fraud Probability": "{:.2%}", "Time": "{:,.0f}"}
        if "Amount" in table.columns:
            formatters["Amount"] = "${:,.2f}"
        for column in table.columns:
            if column.startswith("V") and column[1:].isdigit():
                formatters[column] = "{:,.3f}"

        styled = table.style.apply(highlight_fraud_rows, axis=1).format(
            formatters, na_rep="-"
        )

        selected_position = None
        try:
            table_event = st.dataframe(
                styled,
                use_container_width=True,
                height=470,
                on_select="rerun",
                selection_mode="single-row",
                key="results_table",
            )
            selection = _field(table_event, "selection")
            rows = _field(selection, "rows", []) or []
            if rows:
                selected_position = rows[0]
        except TypeError:
            st.dataframe(styled, use_container_width=True, height=470)

        shown = len(display)
        st.caption(
            f"Displaying {shown:,} row(s). Rows are sorted by fraud probability; "
            "flagged transactions glow crimson. Click a row to inspect it."
        )

        picker_options = [None] + list(range(len(display)))
        picked_position = st.selectbox(
            "Inspect a transaction (fallback selector)",
            options=picker_options,
            format_func=lambda position: "Select a row..."
            if position is None
            else (
                f"Row {position + 1} — "
                f"${float(display.iloc[position]['Amount']):,.2f} — "
                f"{display.iloc[position]['Prediction']}"
            ),
            key="xai_picker",
        )

        if selected_position is None and picked_position is not None:
            selected_position = picked_position

        if selected_position is not None and selected_position < len(display):
            st.divider()
            render_explanation(display.iloc[selected_position])

        csv_bytes = fraud_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "DOWNLOAD FLAGGED TRANSACTIONS (CSV)",
            data=csv_bytes,
            file_name="flagged_transactions.csv",
            mime="text/csv",
            disabled=fraud_count == 0,
        )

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

    st.markdown("### SECURITY EVENT LOG")
    threat_level = "HIGH" if fraud_count else "LOW"
    log_entries = [
        ("system", "[SYSTEM] Initializing threat detection engine..."),
        ("info", f"[INFO] Batch uploaded: {html.escape(uploaded_file.name)}"),
        ("scan", f"[SCAN] Analyzing {total:,} records..."),
        ("alert", f"[ALERT] {fraud_count:,} anomalies detected."),
        ("success", f"[SUCCESS] Scan complete. Threat level: {threat_level}."),
    ]
    log_html = "".join(
        f'<div class="t-{css_class}">{message}</div>'
        for css_class, message in log_entries
    )
    st.markdown(
        f'<div class="terminal reveal-on-scroll">{log_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="footer-note">TECHLINE BANK // AI FRAUD DETECTION SYSTEM // '
        "CASE B1 // ALMATY 2026</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
```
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
MAX_TABLE_ROWS = 1000
MAX_CSV_ROWS = 15000
SAMPLE_MODE = "Sample (Fast, 15k rows)"
FULL_MODE = "Full Dataset (All rows)"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;600;700;900&family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&display=swap');

:root {
    --bg: #140C0E;
    --panel: #22181A;
    --panel-2: #2A1E20;
    --border: #3A3A3A;
    --border-soft: #2F2F2F;
    --text: #F0EDE6;
    --muted: #A9A29A;
    --crimson: #E53935;
    --crimson-dark: #D32F2F;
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
        border-color: var(--border);
        box-shadow: 0 0 12px rgba(0, 0, 0, 0.45);
    }
    50% {
        border-color: var(--text);
        box-shadow: 0 0 22px rgba(240, 237, 230, 0.12);
    }
}

@keyframes laserScan {
    0% { top: -8%; opacity: 0; }
    8% { opacity: 1; }
    92% { opacity: 1; }
    100% { top: 106%; opacity: 0; }
}

@keyframes dotPulse {
    0%, 100% {
        transform: scale(1);
        opacity: 1;
    }
    50% {
        transform: scale(1.7);
        opacity: 0.45;
    }
}

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

html, body, [class*="css"] {
    font-family: 'EB Garamond', Georgia, serif;
}

.stApp {
    background-color: var(--bg);
    background-image:
        radial-gradient(circle at 12% 0%, rgba(240, 237, 230, 0.04), transparent 45%),
        radial-gradient(circle at 88% 100%, rgba(229, 57, 53, 0.06), transparent 45%),
        linear-gradient(-45deg, #140C0E, #1B1012, #140C0E, #1A0F11);
    background-size: 100% 100%, 100% 100%, 400% 400%;
    animation: gradientFlow 28s ease infinite;
    color: var(--text);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        linear-gradient(rgba(240, 237, 230, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(240, 237, 230, 0.035) 1px, transparent 1px);
    background-size: 48px 48px;
    animation: gridDrift 18s linear infinite;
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
    font-family: 'Cinzel', serif !important;
    color: #F0EDE6 !important;
    letter-spacing: 0.04em;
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

.reveal-on-scroll,
.hero,
.insight-card,
.empty-card,
.terminal,
div[data-testid="stMetric"],
div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"],
div[data-testid="stExpander"] {
    animation: fadeUp 0.9s ease-out both;
}

@supports (animation-timeline: view()) {
    .reveal-on-scroll,
    .hero,
    .insight-card,
    .empty-card,
    .terminal,
    div[data-testid="stMetric"],
    div[data-testid="stPlotlyChart"],
    div[data-testid="stDataFrame"],
    div[data-testid="stExpander"] {
        animation: fadeUp 1s ease-out both;
        animation-timeline: view();
        animation-range: entry 10% cover 30%;
    }
}

.hero {
    position: relative;
    background: linear-gradient(125deg, rgba(34, 24, 26, 0.98), rgba(42, 30, 32, 0.94), rgba(26, 16, 18, 0.96));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.1rem 2.4rem;
    margin-bottom: 1.2rem;
    overflow: hidden;
    box-shadow:
        0 0 18px rgba(0, 0, 0, 0.55),
        inset 0 0 46px rgba(0, 0, 0, 0.35);
}

.hero:hover {
    border-color: var(--text);
    box-shadow:
        0 0 24px rgba(240, 237, 230, 0.10),
        0 0 52px rgba(229, 57, 53, 0.08);
}

.hero::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 16px;
    pointer-events: none;
    border: 1px solid var(--border-soft);
    transform: translate(4px, 4px);
}

.hero .kicker {
    text-transform: uppercase;
    letter-spacing: 0.28em;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--muted);
    margin-bottom: 0.7rem;
}

.hero h1 {
    font-size: 2.05rem;
    line-height: 1.22;
    margin: 0 0 0.7rem 0;
    font-weight: 900;
    color: #F0EDE6 !important;
}

.hero p {
    margin: 0;
    max-width: 820px;
    color: #CFC9C0 !important;
    font-size: 1.02rem;
    line-height: 1.6;
}

.hero .pill-row {
    margin-top: 1.15rem;
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.hero .pill {
    background: rgba(240, 237, 230, 0.03);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 999px;
    padding: 0.28rem 0.8rem;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    transition: all 0.4s ease-in-out;
}

.hero .pill:nth-child(even) {
    border-color: var(--border-soft);
    color: var(--text);
}

.hero .pill:hover {
    transform: translateY(-2px) scale(1.05);
    border-color: var(--text);
}

.status-banner {
    font-family: 'Cinzel', serif;
    letter-spacing: 0.12em;
    font-size: 0.78rem;
    padding: 0.72rem 1rem;
    margin-bottom: 1rem;
    border: 1px solid var(--border);
    border-radius: 9px;
    color: var(--text);
    background: rgba(240, 237, 230, 0.03);
    box-shadow: 0 0 14px rgba(0, 0, 0, 0.45);
}

.status-banner .dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #4CAF50;
    box-shadow: 0 0 10px #4CAF50;
    margin-right: 10px;
    animation: dotPulse 1.6s ease-in-out infinite;
}

.status-banner.scanning {
    border-color: var(--crimson);
    color: #FF9A95;
    background: rgba(229, 57, 53, 0.06);
    box-shadow: 0 0 16px rgba(229, 57, 53, 0.30);
}

.status-banner.scanning .dot {
    background: var(--crimson);
    box-shadow: 0 0 10px var(--crimson);
}

div[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    min-height: 118px;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

div[data-testid="stMetric"]:hover {
    border-color: var(--text);
    box-shadow: 0 0 20px rgba(240, 237, 230, 0.10);
}

div[data-testid="stMetricLabel"] p {
    font-family: 'EB Garamond', serif;
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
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
    font-family: 'Cinzel', serif;
    color: #F0EDE6 !important;
    font-weight: 700;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(20, 12, 14, 0.99), rgba(34, 24, 26, 0.98));
    border-right: 1px solid var(--border);
    box-shadow: 6px 0 28px rgba(0, 0, 0, 0.5);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4 {
    color: #F0EDE6 !important;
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
    color: var(--muted) !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #1B1214 !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] div {
    color: var(--text) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--border-soft);
}

section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.03);
    border-color: var(--border);
}

div[data-testid="stFileUploader"] {
    position: relative;
    overflow: hidden;
    background: rgba(34, 24, 26, 0.75);
    border: 2px dashed var(--border);
    border-radius: 14px;
    padding: 1rem;
    animation: uploaderPulse 3.4s ease-in-out infinite;
}

div[data-testid="stFileUploader"]::after {
    content: "";
    position: absolute;
    left: 0;
    top: -8%;
    width: 100%;
    height: 2px;
    pointer-events: none;
    background: linear-gradient(90deg, transparent, #6A6A6A, #3A3A3A, transparent);
    box-shadow: 0 0 12px rgba(240, 237, 230, 0.25);
    animation: laserScan 3.6s linear infinite;
}

div[data-testid="stFileUploader"]:hover {
    border-color: var(--text);
    box-shadow: 0 0 20px rgba(240, 237, 230, 0.10);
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
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: 'Cinzel', serif !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.06em;
    transition: all 0.4s ease-in-out !important;
}

.stButton > button:hover,
div[data-testid="stDownloadButton"] > button:hover,
div[data-testid="stFileUploader"] button:hover {
    background: var(--text) !important;
    color: #140C0E !important;
    border-color: var(--text) !important;
    transform: translateY(-2px) scale(1.02);
}

div[data-testid="stSlider"] [role="slider"],
div[data-baseweb="slider"] [role="slider"] {
    background: var(--text) !important;
    border: 2px solid #140C0E !important;
    box-shadow: 0 0 8px rgba(240, 237, 230, 0.6) !important;
}

div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {
    background: #6A6A6A !important;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: #1B1214 !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}

div[data-testid="stNumberInput"] button {
    background: #1B1214 !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}

div[data-testid="stProgress"] div[role="progressbar"] > div,
div[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #6A6A6A, #F0EDE6) !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

div[data-testid="stDataFrame"]:hover {
    border-color: var(--text);
}

div[data-testid="stDataFrame"] [role="row"] {
    transition: all 0.4s ease-in-out !important;
}

div[data-testid="stDataFrame"] [role="row"]:hover {
    background: rgba(240, 237, 230, 0.08) !important;
}

div[data-testid="stPlotlyChart"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.4rem;
    background: rgba(34, 24, 26, 0.55);
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

div[data-testid="stPlotlyChart"]:hover {
    border-color: var(--text);
}

div[data-testid="stExpander"] details {
    background: rgba(34, 24, 26, 0.65);
    border: 1px solid var(--border);
    border-radius: 12px;
}

div[data-testid="stExpander"] details:hover {
    border-color: var(--text);
}

div[data-testid="stAlert"] {
    background: rgba(34, 24, 26, 0.96) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px;
    color: var(--text) !important;
}

.insight-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 5px solid var(--border-soft);
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
    margin-bottom: 1rem;
}

.insight-card:hover {
    border-left-color: var(--text);
}

.insight-card h4 {
    margin: 0 0 0.55rem 0;
    font-size: 0.98rem;
    color: #F0EDE6 !important;
}

.insight-card p {
    margin: 0.28rem 0;
    color: #CFC9C0;
    font-size: 0.96rem;
    line-height: 1.55;
}

.insight-card strong {
    color: #FFFFFF;
}

.empty-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    min-height: 158px;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

.empty-card:hover {
    border-color: var(--text);
}

.empty-card .step {
    color: var(--muted);
    font-family: 'Cinzel', serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
}

.empty-card h4 {
    margin: 0.5rem 0 0.35rem 0;
    font-size: 1rem;
}

.empty-card p {
    margin: 0;
    color: var(--muted);
    font-size: 0.92rem;
    line-height: 1.55;
}

.stream-approved {
    font-family: 'Cinzel', serif;
    font-size: 1rem;
    letter-spacing: 0.05em;
    color: #C7D8A8;
    background: rgba(120, 140, 90, 0.12);
    border: 1px solid #6E7D4E;
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin: 0.3rem 0;
}

.stream-blocked {
    font-family: 'Cinzel', serif;
    font-size: 1rem;
    letter-spacing: 0.05em;
    color: #FF9A95;
    background: rgba(229, 57, 53, 0.12);
    border: 1px solid var(--crimson);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin: 0.3rem 0;
}

.terminal {
    background: #0A0507;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-family: 'Courier New', 'Consolas', monospace;
    font-size: 0.85rem;
    line-height: 1.8;
    color: #C9BFAE;
    box-shadow: inset 0 0 30px rgba(0, 0, 0, 0.85);
    white-space: pre-wrap;
}

.terminal .t-system { color: #8C8C8C; }
.terminal .t-info { color: #CFC9C0; }
.terminal .t-scan { color: #F0EDE6; }
.terminal .t-alert { color: #E53935; font-weight: 700; }
.terminal .t-success { color: #7BB661; }

.footer-note {
    color: #8C7A6E;
    font-family: 'Cinzel', serif;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-align: center;
    margin-top: 2rem;
}

::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}

::-webkit-scrollbar-track {
    background: #140C0E;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #6A6A6A, #3A3A3A);
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #8A8A8A, #4A4A4A);
}
</style>
"""


def _field(obj, key, default=None):
    """Read a key from a dict-like or attribute-based object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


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
def read_csv_bytes(raw: bytes, nrows: int | None = MAX_CSV_ROWS) -> pd.DataFrame:
    """Read a CSV upload, optionally capping the number of rows."""
    try:
        return pd.read_csv(io.BytesIO(raw), nrows=nrows)
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(raw), encoding="latin-1", nrows=nrows)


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
    """Paint flagged rows in deep crimson."""
    if row.get("Prediction") == "Fraud":
        return [
            "background-color: #3A1719; color: #FF9A95; font-weight: 700;"
        ] * len(row)
    return [""] * len(row)


def status_banner(text: str, scanning: bool = False) -> str:
    """Return the HTML for an animated system-status banner with a pulsing dot."""
    css_class = "status-banner scanning" if scanning else "status-banner"
    return f'<div class="{css_class}"><span class="dot"></span>{text}</div>'


def animate_counters(
    total_slot,
    fraud_slot,
    total: int,
    fraud_count: int,
    duration: float = 1.5,
) -> None:
    """Count the Total and Fraud metrics up from zero."""
    steps = 120
    delay = duration / steps
    for step in range(steps + 1):
        fraction = step / steps
        total_slot.metric("TOTAL TRANSACTIONS", f"{int(round(total * fraction)):,}")
        fraud_slot.metric(
            "FRAUDULENT TRANSACTIONS DETECTED",
            f"{int(round(fraud_count * fraction)):,}",
        )
        if step < steps:
            time.sleep(delay)


def render_donut_chart(
    normal_count: int,
    fraud_count: int,
    amount_at_risk: float,
    total: int,
    animate: bool = True,
) -> None:
    """Render the animated, clickable Transaction Composition donut."""
    chart_placeholder = st.empty()

    def build(values: list[int]) -> go.Figure:
        normal_value, fraud_value = values
        normal_hover = f"Normal Transactions: {normal_count:,}"
        fraud_hover = (
            "<b>CRITICAL: Fraud Detected</b><br>"
            f"Transactions: {fraud_count:,}<br>"
            f"Amount at Risk: ${amount_at_risk:,.2f}"
        )
        figure = go.Figure(
            go.Pie(
                labels=["Normal", "Fraud"],
                values=[normal_value, fraud_value],
                hole=0.55,
                sort=False,
                direction="clockwise",
                marker=dict(
                    colors=["#4A3B36", "#E53935"],
                    line=dict(color="#140C0E", width=2),
                ),
                textinfo="label+percent",
                textposition="outside",
                textfont=dict(family="EB Garamond", size=14, color="#F0EDE6"),
                customdata=[normal_hover, fraud_hover],
                hovertemplate="%{customdata}<extra></extra>",
                automargin=True,
            )
        )
        figure.update_traces(
            marker=dict(line=dict(color="#140C0E", width=2)),
        )
        figure.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=60, b=60, l=40, r=40),
            height=430,
            showlegend=True,
            legend=dict(
                orientation="h",
                y=-0.2,
                x=0.5,
                xanchor="center",
                font=dict(family="EB Garamond", color="#F0EDE6", size=13),
            ),
            annotations=[
                dict(
                    text=f"<b>SCANNED</b><br>{total:,}",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(family="Cinzel", size=15, color="#F0EDE6"),
                )
            ],
            transition_duration=2000,
        )
        return figure

    if animate:
        for step in range(1, 11):
            dummy_normal = int(normal_count * (step / 10))
            dummy_fraud = int(fraud_count * (step / 10))
            chart_placeholder.plotly_chart(
                build([dummy_normal, dummy_fraud]),
                use_container_width=True,
                config={"displayModeBar": False},
                key=f"fraud_donut_step_{step}",
            )
            time.sleep(0.1)

    event = None
    try:
        event = chart_placeholder.plotly_chart(
            build([normal_count, fraud_count]),
            use_container_width=True,
            config={"displayModeBar": False},
            on_select="rerun",
            selection_mode="points",
            key="fraud_donut",
        )
    except TypeError:
        event = chart_placeholder.plotly_chart(
            build([normal_count, fraud_count]),
            use_container_width=True,
            config={"displayModeBar": False},
            key="fraud_donut",
        )

    st.session_state["donut_animated"] = True

    selection = _field(event, "selection")
    points = _field(selection, "points", []) or []
    if points:
        point = points[0]
        label = _field(point, "label")
        if label not in ("Normal", "Fraud"):
            point_index = _field(point, "point_index", _field(point, "pointNumber"))
            label = {0: "Normal", 1: "Fraud"}.get(point_index)
        if label in ("Normal", "Fraud"):
            signature = f"chart::{label}"
            if (
                st.session_state.get("chart_ignore") != signature
                and st.session_state.get("chart_sig") != signature
            ):
                st.session_state["chart_sig"] = signature
                st.session_state["chart_filter"] = label


def render_flagged_amounts(fraud_df: pd.DataFrame) -> None:
    """Render a crimson alarm bar chart of the largest flagged transactions."""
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
            font=dict(family="Cinzel", size=14, color="#E53935"),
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
                    color="#E53935",
                    line=dict(color="#3A3A3A", width=1.5),
                ),
                text=[f"${value:,.0f}" for value in top["Amount"]],
                textposition="outside",
                textfont=dict(family="EB Garamond", size=13, color="#F0EDE6"),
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
        font=dict(family="EB Garamond", color="#F0EDE6"),
        xaxis=dict(
            showgrid=False,
            title="Flagged transaction rank",
            title_font=dict(family="EB Garamond", size=12),
            tickfont=dict(color="#A9A29A"),
        ),
        yaxis=dict(
            gridcolor="rgba(240,237,230,0.08)",
            zerolinecolor="rgba(240,237,230,0.2)",
            tickfont=dict(color="#A9A29A"),
            title="Amount (USD)",
            title_font=dict(family="EB Garamond", size=12),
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
    """Render the gothic page header."""
    st.markdown(
        """
        <div class="hero reveal-on-scroll">
            <div class="kicker">TechLine Bank // Fraud Intelligence Unit</div>
            <h1>AI Fraud Detection System - TechLine Bank</h1>
            <p>
                Upload a transaction export and let the Random Forest engine rank
                every record by fraud probability. Crisp monochrome controls let
                analysts tune the risk threshold without retraining the model,
                while crimson alerts mark every suspicious transaction.
            </p>
            <div class="pill-row">
                <span class="pill">Random Forest</span>
                <span class="pill">Class-weighted AI</span>
                <span class="pill">Explainable Alerts</span>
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
            "Drop the file into the scanner below. Rows are validated before "
            "any prediction is made.",
        ),
        (
            "Step 03",
            "Review the alerts",
            "Inspect the crimson-highlighted rows, tune the threshold, and export "
            "flagged transactions for follow-up.",
        ),
    ]

    for column, (step, title, body) in zip(columns, steps):
        with column:
            st.markdown(
                f"""
                <div class="empty-card reveal-on-scroll">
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


def render_explanation(row: pd.Series) -> None:
    """Render a per-transaction explanation panel (XAI drill-down)."""
    st.markdown("### TRANSACTION DETAILS & EXPLANATION")

    try:
        amount = float(
            pd.to_numeric(pd.Series([row.get("Amount")]), errors="coerce")
            .fillna(0.0)
            .iloc[0]
        )
    except Exception:
        amount = 0.0
    try:
        trans_time = float(
            pd.to_numeric(pd.Series([row.get("Time")]), errors="coerce")
            .fillna(0.0)
            .iloc[0]
        )
    except Exception:
        trans_time = 0.0
    probability = float(row.get("Fraud Probability", 0.0))
    verdict = row.get("Prediction", "Normal")

    details = st.columns(4)
    details[0].metric("AMOUNT", f"${amount:,.2f}")
    details[1].metric("TIME", f"{trans_time:,.0f}")
    details[2].metric("FRAUD PROBABILITY", f"{probability:.2%}")
    details[3].metric("VERDICT", verdict)

    feature_impacts: dict[str, float] = {}
    for column in row.index:
        if column.startswith("V") and column[1:].isdigit():
            try:
                value = abs(float(row[column]))
            except (TypeError, ValueError):
                continue
            if pd.notna(value):
                feature_impacts[column] = value

    top_features = sorted(
        feature_impacts.items(), key=lambda item: item[1], reverse=True
    )[:3]

    st.markdown("#### TOP 3 INFLUENTIAL FEATURES")
    if not top_features:
        st.info("No V1-V28 features are available for this transaction.")
    else:
        tallest = top_features[0][1] or 1.0
        for name, value in top_features:
            ratio = max(0.0, min(1.0, value / tallest))
            st.markdown(f"**{name}** &nbsp;—&nbsp; impact score `{value:.3f}`")
            st.progress(ratio)
        st.caption(
            "Feature impact is approximated from the transaction's strongest "
            "absolute standardized feature values (V1-V28)."
        )


def generate_report(
    total: int,
    fraud_count: int,
    amount_saved: float,
    net_savings: float,
    threshold: float,
) -> tuple[bytes, str, str]:
    """Generate a PDF report, falling back to a formatted text file."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "TechLine Bank - Fraud Detection Report",
        "",
        f"Generated: {generated}",
        f"Decision threshold: {threshold:.0%}",
        "",
        f"Total Transactions: {total:,}",
        f"Fraud Detected: {fraud_count:,}",
        f"Amount Saved: ${amount_saved:,.2f}",
        f"Net Savings: ${net_savings:,.2f}",
    ]
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 18)
        pdf.multi_cell(0, 10, "TechLine Bank - Fraud Detection Report")
        pdf.ln(4)
        pdf.set_font("Helvetica", size=12)
        for line in lines[1:]:
            pdf.multi_cell(0, 8, line)
        raw = pdf.output()
        if isinstance(raw, str):
            data = raw.encode("latin-1")
        else:
            data = bytes(raw)
        return data, "fraud_report.pdf", "application/pdf"
    except Exception:
        return ("\n".join(lines) + "\n").encode("utf-8"), "report.txt", "text/plain"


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
        st.caption("GOTHIC FRAUD CONTROL PANEL")

        processing_mode = st.radio(
            "Processing Mode",
            [SAMPLE_MODE, FULL_MODE],
            help=(
                "Sample mode reads the first 15,000 rows for speed. Full Dataset "
                "mode processes every uploaded row and may be slower."
            ),
        )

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
        st.markdown("#### BUSINESS IMPACT SETTINGS")
        avg_fraud_amount = st.number_input(
            "Average Fraud Amount ($)",
            min_value=0.0,
            value=122.0,
            step=1.0,
        )
        review_cost = st.number_input(
            "Cost per Manual Review ($)",
            min_value=0.0,
            value=15.0,
            step=1.0,
        )
        simulate_clicked = st.button(
            "Simulate Live Transactions",
            use_container_width=True,
        )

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

    if processing_mode == SAMPLE_MODE:
        st.caption("Processing a sample of 15,000 rows.")
    else:
        st.warning(
            "Processing full dataset. This may take a moment depending on file size."
        )

    source_key = (
        f"{uploaded_file.name}:{uploaded_file.size}:{model_mtime}:"
        f"{scaler_mtime}:{processing_mode}"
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

        nrows = MAX_CSV_ROWS if processing_mode == SAMPLE_MODE else None

        try:
            df = read_csv_bytes(uploaded_file.getvalue(), nrows=nrows)
        except pd.errors.EmptyDataError:
            st.error("The uploaded file is empty. Please select a valid CSV export.")
            st.stop()
        except Exception as exc:
            st.error(
                f"The uploaded file could not be parsed as CSV (file may be too "
                f"large or malformed): {exc}"
            )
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

        scan_total = len(valid)
        progress_bar = st.progress(0)
        progress_text = st.empty()
        scan_steps = 40
        for scan_step in range(scan_steps + 1):
            fraction = scan_step / scan_steps
            scanned = int(scan_total * fraction)
            progress_text.markdown(
                f"**SCANNING TRANSACTIONS... {scanned:,} / {scan_total:,}**"
            )
            progress_bar.progress(int(fraction * 100))
            if scan_step < scan_steps:
                time.sleep(2.0 / scan_steps)
        progress_text.empty()
        progress_bar.empty()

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
        st.session_state["donut_animated"] = False
        st.session_state.pop("counter_token", None)
        st.session_state["chart_filter"] = None
        st.session_state["chart_sig"] = None
        st.session_state["chart_ignore"] = None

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

    y_pred = (scored["Prediction"] == "Fraud").astype(int).to_numpy()

    if "Class" in scored.columns:
        class_values = pd.to_numeric(scored["Class"], errors="coerce")
        if class_values.isin([0, 1]).any():
            chart_fraud_count = int((class_values == 1).sum())
            chart_normal_count = int((class_values == 0).sum())
        else:
            chart_fraud_count = int((y_pred == 1).sum())
            chart_normal_count = int((y_pred == 0).sum())
    else:
        chart_fraud_count = int((y_pred == 1).sum())
        chart_normal_count = int((y_pred == 0).sum())

    chart_total = chart_fraud_count + chart_normal_count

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
        status_banner(f"SYSTEM ONLINE // {fraud_count:,} THREAT(S) FLAGGED"),
        unsafe_allow_html=True,
    )

    st.caption(
        f"FILE: **{uploaded_file.name}** // "
        f"SCORED {total:,} TRANSACTION(S) // "
        f"THRESHOLD {threshold:.0%}"
    )

    if "Class" in scored.columns:
        truth = pd.to_numeric(scored["Class"], errors="coerce")
        truth_mask = truth.isin([0, 1])
        if truth_mask.any():
            true_positive = int(
                (
                    (truth.loc[truth_mask] == 1)
                    & (scored.loc[truth_mask, "Prediction"] == "Fraud")
                ).sum()
            )
            false_positive = int(
                (
                    (truth.loc[truth_mask] == 0)
                    & (scored.loc[truth_mask, "Prediction"] == "Fraud")
                ).sum()
            )
            has_truth = True
        else:
            true_positive = fraud_count
            false_positive = 0
            has_truth = False
    else:
        true_positive = fraud_count
        false_positive = 0
        has_truth = False

    amount_saved = true_positive * avg_fraud_amount
    total_review_cost = false_positive * review_cost
    net_savings = amount_saved - total_review_cost

    st.markdown("### BUSINESS IMPACT SUMMARY")
    impact_columns = st.columns(3)
    impact_columns[0].metric("AMOUNT SAVED", f"${amount_saved:,.2f}")
    impact_columns[1].metric("REVIEW COST", f"${total_review_cost:,.2f}")
    impact_columns[2].metric("NET SAVINGS", f"${net_savings:,.2f}")
    if has_truth:
        st.caption(
            f"True positives: {true_positive:,} // False positives: "
            f"{false_positive:,} (from the Class column)."
        )
    else:
        st.caption(
            "Ground truth unavailable, so all flagged transactions are counted as "
            "true positives and review cost is estimated at $0."
        )

    report_bytes, report_name, report_mime = generate_report(
        total=total,
        fraud_count=fraud_count,
        amount_saved=amount_saved,
        net_savings=net_savings,
        threshold=threshold,
    )
    st.download_button(
        "DOWNLOAD PDF REPORT",
        data=report_bytes,
        file_name=report_name,
        mime=report_mime,
    )

    chart_column, insight_column = st.columns([1, 1.35])

    with chart_column:
        st.markdown("#### TRANSACTION COMPOSITION")
        render_donut_chart(
            normal_count=chart_normal_count,
            fraud_count=chart_fraud_count,
            amount_at_risk=amount_flagged,
            total=chart_total,
            animate=not st.session_state.get("donut_animated", False),
        )
        if st.session_state.get("chart_filter"):
            st.caption(
                f"Donut drill-down active: showing only "
                f"**{st.session_state['chart_filter']}** transactions."
            )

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
            <div class="insight-card reveal-on-scroll">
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

    counter_token = f"counters::{source_key}"
    metric_columns = st.columns(3)
    total_slot = metric_columns[0].empty()
    fraud_slot = metric_columns[1].empty()
    metric_columns[2].metric("FRAUD RATE", f"{fraud_rate:.2f}%")

    if st.session_state.get("counter_token") == counter_token:
        total_slot.metric("TOTAL TRANSACTIONS", f"{total:,}")
        fraud_slot.metric("FRAUDULENT TRANSACTIONS DETECTED", f"{fraud_count:,}")
    else:
        time.sleep(1.5)
        animate_counters(total_slot, fraud_slot, total, fraud_count)
        st.session_state["counter_token"] = counter_token

    if simulate_clicked:
        st.markdown("### LIVE STREAM SIMULATION")
        stream_slot = st.empty()
        stream_sample = scored.sample(n=min(10, len(scored)))
        for _, stream_row in stream_sample.iterrows():
            try:
                stream_amount = float(
                    pd.to_numeric(
                        pd.Series([stream_row.get("Amount")]), errors="coerce"
                    )
                    .fillna(0.0)
                    .iloc[0]
                )
            except Exception:
                stream_amount = 0.0
            stream_probability = float(stream_row.get("Fraud Probability", 0.0))
            if stream_probability >= threshold:
                stream_slot.markdown(
                    f'<div class="stream-blocked">&#9679; BLOCKED: '
                    f"${stream_amount:,.2f} &mdash; FRAUD ALERT</div>",
                    unsafe_allow_html=True,
                )
            else:
                stream_slot.markdown(
                    f'<div class="stream-approved">&#9679; APPROVED: '
                    f"${stream_amount:,.2f}</div>",
                    unsafe_allow_html=True,
                )
            time.sleep(0.1)
        st.caption("Live stream simulation complete — 10 transactions inspected.")

    st.markdown("### TRANSACTION-LEVEL RESULTS")

    if st.session_state.get("chart_filter"):
        filter_info = st.columns([3, 1])
        filter_info[0].caption(
            f"Donut filter active → showing only "
            f"**{st.session_state['chart_filter']}** transactions."
        )
        if filter_info[1].button("Clear chart filter", use_container_width=True):
            st.session_state["chart_filter"] = None
            st.session_state["chart_ignore"] = st.session_state.get("chart_sig")

    amount_numeric = pd.to_numeric(scored["Amount"], errors="coerce")
    amount_min = float(amount_numeric.min()) if amount_numeric.notna().any() else 0.0
    amount_max = float(amount_numeric.max()) if amount_numeric.notna().any() else 1.0
    if amount_max <= amount_min:
        amount_max = amount_min + 1.0
    amount_step = max(1.0, round((amount_max - amount_min) / 100.0, 2))

    filter_columns = st.columns(2)
    filter_min = filter_columns[0].number_input(
        "Filter by Minimum Amount",
        min_value=0.0,
        max_value=amount_max,
        value=amount_min,
        step=amount_step,
    )
    filter_max = filter_columns[1].number_input(
        "Filter by Maximum Amount",
        min_value=0.0,
        max_value=amount_max,
        value=amount_max,
        step=amount_step,
    )

    if filter_min > filter_max:
        st.warning(
            "Minimum amount exceeds maximum amount; the filters were reset to the "
            "full range."
        )
        filter_min, filter_max = amount_min, amount_max

    view = fraud_df if only_fraud else scored
    view = view[(view["Amount"] >= filter_min) & (view["Amount"] <= filter_max)]

    chart_filter = st.session_state.get("chart_filter")
    if chart_filter == "Fraud":
        view = view[view["Prediction"] == "Fraud"]
    elif chart_filter == "Normal":
        view = view[view["Prediction"] == "Normal"]

    if view.empty:
        st.success("No transactions match the current filters and threshold.")
    else:
        total_view = len(view)
        limit = None if display_limit == "All" else int(display_limit)
        if limit is not None:
            view = view.head(limit)

        if total_view > MAX_TABLE_ROWS:
            st.caption(
                f"Showing first {MAX_TABLE_ROWS:,} rows out of {total:,} "
                "transactions."
            )
            display = view.head(MAX_TABLE_ROWS)
        else:
            display = view

        lead_columns = [
            column
            for column in ("Prediction", "Fraud Probability")
            if column in display
        ]
        other_columns = [
            column for column in display.columns if column not in lead_columns
        ]
        table = display[lead_columns + other_columns]

        formatters = {"Fraud Probability": "{:.2%}", "Time": "{:,.0f}"}
        if "Amount" in table.columns:
            formatters["Amount"] = "${:,.2f}"
        for column in table.columns:
            if column.startswith("V") and column[1:].isdigit():
                formatters[column] = "{:,.3f}"

        styled = table.style.apply(highlight_fraud_rows, axis=1).format(
            formatters, na_rep="-"
        )

        selected_position = None
        try:
            table_event = st.dataframe(
                styled,
                use_container_width=True,
                height=470,
                on_select="rerun",
                selection_mode="single-row",
                key="results_table",
            )
            selection = _field(table_event, "selection")
            rows = _field(selection, "rows", []) or []
            if rows:
                selected_position = rows[0]
        except TypeError:
            st.dataframe(styled, use_container_width=True, height=470)

        shown = len(display)
        st.caption(
            f"Displaying {shown:,} row(s). Rows are sorted by fraud probability; "
            "flagged transactions glow crimson. Click a row to inspect it."
        )

        picker_options = [None] + list(range(len(display)))
        picked_position = st.selectbox(
            "Inspect a transaction (fallback selector)",
            options=picker_options,
            format_func=lambda position: "Select a row..."
            if position is None
            else (
                f"Row {position + 1} — "
                f"${float(display.iloc[position]['Amount']):,.2f} — "
                f"{display.iloc[position]['Prediction']}"
            ),
            key="xai_picker",
        )

        if selected_position is None and picked_position is not None:
            selected_position = picked_position

        if selected_position is not None and selected_position < len(display):
            st.divider()
            render_explanation(display.iloc[selected_position])

        csv_bytes = fraud_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "DOWNLOAD FLAGGED TRANSACTIONS (CSV)",
            data=csv_bytes,
            file_name="flagged_transactions.csv",
            mime="text/csv",
            disabled=fraud_count == 0,
        )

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

    st.markdown("### SECURITY EVENT LOG")
    threat_level = "HIGH" if fraud_count else "LOW"
    log_entries = [
        ("system", "[SYSTEM] Initializing threat detection engine..."),
        ("info", f"[INFO] Batch uploaded: {html.escape(uploaded_file.name)}"),
        ("scan", f"[SCAN] Analyzing {total:,} records..."),
        ("alert", f"[ALERT] {fraud_count:,} anomalies detected."),
        ("success", f"[SUCCESS] Scan complete. Threat level: {threat_level}."),
    ]
    log_html = "".join(
        f'<div class="t-{css_class}">{message}</div>'
        for css_class, message in log_entries
    )
    st.markdown(
        f'<div class="terminal reveal-on-scroll">{log_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="footer-note">TECHLINE BANK // AI FRAUD DETECTION SYSTEM // '
        "CASE B1 // ALMATY 2026</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

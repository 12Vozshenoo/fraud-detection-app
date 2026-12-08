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
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;500;600;700&family=Manrope:wght@400;500;600;700&family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&display=swap');

:root {
    --bg: #1A1114;
    --sidebar: #120A0C;
    --card: #211619;
    --card-inner: #1A1114;
    --border: #3E322C;
    --crimson: #681A21;
    --crimson-light: #8B1C2A;
    --text: #E0D8CD;
    --text-soft: #C9BDB0;
    --text-muted: #A8988A;
}

@keyframes quietPulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.55; }
}

html, body, [class*="css"] {
    font-family: 'EB Garamond', Georgia, serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 0%, rgba(104, 26, 33, 0.12) 0%, transparent 38%),
        #1A1114;
    color: var(--text);
}

[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3.2rem;
    max-width: 1280px;
}

h1 {
    font-family: 'Cinzel', 'Playfair Display', Georgia, serif !important;
    color: var(--text) !important;
    letter-spacing: 0.04em;
    font-weight: 600;
}

h2, h3, h4, h5, h6 {
    font-family: 'Manrope', 'Inter', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: 0.02em;
    font-weight: 600;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: var(--text-soft);
}

button, [role="button"], input, select,
[data-baseweb="select"], [data-testid="stSlider"],
[data-testid="stMetric"], [data-testid="stFileUploader"],
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"],
[data-testid="stExpander"], .hero, .insight-card, .empty-card {
    transition: transform 0.3s ease, border-color 0.3s ease,
                background-color 0.3s ease, box-shadow 0.3s ease !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 20px !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.30);
    transition: transform 0.3s ease, border-color 0.3s ease !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-2px);
    border-color: #5A4840 !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]
    div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card-inner) !important;
    box-shadow: none;
}

.hero {
    background: linear-gradient(135deg, #211619 0%, #251A1D 55%, #2B211D 100%);
    border: 1px solid var(--border);
    border-top: 3px solid var(--crimson);
    border-radius: 12px;
    padding: 26px 30px;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.30);
}

.hero:hover {
    transform: translateY(-2px);
    border-color: #5A4840;
    border-top-color: var(--crimson-light);
}

.hero .kicker {
    text-transform: uppercase;
    letter-spacing: 0.28em;
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--text-muted);
    margin-bottom: 0.8rem;
}

.hero h1 {
    font-size: 2.1rem;
    line-height: 1.28;
    margin: 0 0 0.75rem 0;
    font-weight: 600;
    color: var(--text) !important;
}

.hero p {
    margin: 0;
    max-width: 840px;
    color: var(--text-soft) !important;
    font-size: 1.05rem;
    line-height: 1.65;
}

.hero .pill-row {
    margin-top: 1.15rem;
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.hero .pill {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text-muted);
    border-radius: 999px;
    padding: 0.3rem 0.85rem;
    font-family: 'Manrope', sans-serif;
    font-size: 0.64rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    transition: all 0.3s ease;
}

.hero .pill:hover {
    border-color: var(--crimson-light);
    background: rgba(104, 26, 33, 0.20);
    color: var(--text);
}

.status-banner {
    font-family: 'Manrope', sans-serif;
    letter-spacing: 0.10em;
    font-size: 0.7rem;
    font-weight: 500;
    padding: 0.8rem 1.05rem;
    margin-bottom: 1.2rem;
    border: 1px solid var(--crimson-light);
    border-radius: 8px;
    color: var(--text-soft);
    background: #3D1217;
}

.status-banner .dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #D32F2F;
    margin-right: 10px;
    animation: quietPulse 2.8s ease-in-out infinite;
}

.status-banner.scanning {
    background: #2B1518;
    border-color: var(--crimson);
    color: var(--text);
}

.status-banner.scanning .dot {
    background: var(--text-muted);
}

div[data-testid="stMetric"] {
    background: var(--card-inner);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 18px;
    min-height: 118px;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.22);
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: #5A4840;
    background: #201619;
}

div[data-testid="stMetricLabel"] p {
    font-family: 'Manrope', sans-serif;
    font-size: 0.67rem;
    font-weight: 600;
    color: var(--text-muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.4;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] * {
    overflow: visible !important;
    white-space: normal !important;
    text-overflow: clip !important;
}

div[data-testid="stMetricValue"] {
    font-family: 'Cinzel', Georgia, serif;
    color: var(--text) !important;
    font-weight: 600;
}

section[data-testid="stSidebar"] {
    background: #120A0C;
    border-right: 1px solid var(--border);
    box-shadow: 4px 0 18px rgba(0, 0, 0, 0.35);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4 {
    color: var(--text) !important;
    letter-spacing: 0.05em;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
    color: var(--text-soft) !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] p {
    color: var(--text-muted) !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: var(--card-inner) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 6px !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within {
    border-color: var(--crimson-light) !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] div {
    color: var(--text) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--border);
}

section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card) !important;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.25);
}

div[data-testid="stSlider"] [role="slider"],
div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: var(--crimson-light) !important;
    border-color: var(--crimson-light) !important;
    box-shadow: none !important;
}

input[type="checkbox"] {
    accent-color: var(--crimson);
}

div[data-testid="stFileUploader"] {
    background: var(--card-inner);
    border: 1px dashed var(--crimson);
    border-radius: 10px;
    padding: 20px;
}

div[data-testid="stFileUploader"]:hover {
    border-color: var(--crimson-light);
    background: #1F1417;
}

div[data-testid="stFileUploader"] > label,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--text-soft) !important;
}

.stButton > button,
div[data-testid="stDownloadButton"] > button,
div[data-testid="stFileUploader"] button {
    background: var(--crimson) !important;
    color: var(--text) !important;
    border: 1px solid var(--crimson) !important;
    border-radius: 6px !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 0.68rem !important;
    font-weight: 600;
    letter-spacing: 0.06em;
    box-shadow: none !important;
    transition: all 0.3s ease !important;
}

.stButton > button:hover,
div[data-testid="stDownloadButton"] > button:hover,
div[data-testid="stFileUploader"] button:hover {
    background: var(--crimson-light) !important;
    border-color: var(--crimson-light) !important;
    color: #F2ECE4 !important;
    transform: translateY(-1px);
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 8px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);
}

div[data-testid="stDataFrame"]:hover {
    border-color: #5A4840;
}

div[data-testid="stDataFrame"] [role="row"] {
    transition: background-color 0.3s ease !important;
}

div[data-testid="stDataFrame"] [role="row"]:hover {
    background: rgba(139, 28, 42, 0.18) !important;
}

div[data-testid="stPlotlyChart"] {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.35rem;
    background: rgba(33, 22, 25, 0.55);
}

div[data-testid="stPlotlyChart"]:hover {
    border-color: #5A4840;
    background: rgba(33, 22, 25, 0.75);
}

div[data-testid="stExpander"] details {
    background: rgba(33, 22, 25, 0.55);
    border: 1px solid var(--border);
    border-radius: 8px;
}

div[data-testid="stExpander"] details:hover {
    border-color: #5A4840;
}

div[data-testid="stAlert"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-left: 3px solid var(--crimson) !important;
    border-radius: 8px;
    color: var(--text-soft) !important;
}

.insight-card {
    background: var(--card-inner);
    border: 1px solid var(--border);
    border-left: 4px solid var(--crimson);
    border-radius: 8px;
    padding: 20px;
    margin-bottom: 1rem;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);
}

.insight-card:hover {
    transform: translateY(-2px);
    border-color: #5A4840;
    border-left-color: var(--crimson-light);
}

.insight-card h4 {
    margin: 0 0 0.55rem 0;
    font-size: 0.82rem;
    letter-spacing: 0.08em;
    color: var(--text) !important;
}

.insight-card p {
    margin: 0.3rem 0;
    color: var(--text-soft);
    font-size: 1rem;
    line-height: 1.55;
}

.insight-card strong {
    color: var(--text);
    font-weight: 600;
}

.empty-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 2px solid var(--crimson);
    border-radius: 12px;
    padding: 20px;
    min-height: 158px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.30);
}

.empty-card:hover {
    transform: translateY(-2px);
    border-color: #5A4840;
    border-top-color: var(--crimson-light);
}

.empty-card .step {
    color: var(--crimson-light);
    font-family: 'Manrope', sans-serif;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
}

.empty-card h4 {
    margin: 0.55rem 0 0.4rem 0;
    font-size: 0.92rem;
}

.empty-card p {
    margin: 0;
    color: var(--text-muted);
    font-size: 0.98rem;
    line-height: 1.55;
}

.footer-note {
    color: #6E5E54;
    font-family: 'Manrope', sans-serif;
    font-size: 0.62rem;
    letter-spacing: 0.14em;
    text-align: center;
    margin-top: 2rem;
}

::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}

::-webkit-scrollbar-track {
    background: #120A0C;
}

::-webkit-scrollbar-thumb {
    background: var(--crimson);
    border-radius: 6px;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--crimson-light);
}

a {
    color: var(--crimson-light) !important;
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
    """Paint flagged rows in dark muted crimson with beige text."""
    if row.get("Prediction") == "Fraud":
        return [
            "background-color: #3D1217; color: #E0D8CD; font-weight: 600;"
        ] * len(row)
    return [""] * len(row)


def status_banner(text: str, scanning: bool = False) -> str:
    """Return the HTML for a premium system-status alert."""
    css_class = "status-banner scanning" if scanning else "status-banner"
    return f'<div class="{css_class}"><span class="dot"></span>{text}</div>'


def render_donut_chart(normal_count: int, fraud_count: int) -> None:
    """Render an animated, transparent, premium donut chart."""
    total = normal_count + fraud_count
    fig = go.Figure(
        go.Pie(
            labels=["Normal", "Fraud"],
            values=[normal_count, fraud_count],
            hole=0.58,
            sort=False,
            marker=dict(
                colors=["#E0D8CD", "#D32F2F"],
                line=dict(color="#211619", width=2),
            ),
            textinfo="label+percent",
            textfont=dict(family="Manrope", size=13, color="#E0D8CD"),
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
            font=dict(family="Manrope", color="#E0D8CD", size=12),
        ),
        annotations=[
            dict(
                text=(
                    f"<b>{total:,}</b><br>"
                    "<span style='font-size:11px;color:#C9BDB0'>SCANNED</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(family="Cinzel", size=18, color="#E0D8CD"),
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
    """Render a muted crimson and dark grey bar chart of flagged amounts."""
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
            font=dict(family="Manrope", size=12, color="#A8988A"),
        )
    else:
        top = fraud_df.nlargest(10, "Amount")
        labels = [f"#{index + 1}" for index in range(len(top))]
        colors = [
            "#8B1C2A" if index % 2 == 0 else "#3E322C"
            for index in range(len(top))
        ]
        fig = go.Figure(
            go.Bar(
                x=labels,
                y=top["Amount"],
                customdata=top["Time"],
                marker=dict(
                    color=colors,
                    line=dict(color="#6E5E54", width=1),
                ),
                text=[f"${value:,.0f}" for value in top["Amount"]],
                textposition="outside",
                textfont=dict(family="Manrope", size=11, color="#E0D8CD"),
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
        font=dict(family="Manrope", color="#C9BDB0"),
        xaxis=dict(
            showgrid=False,
            title="Flagged transaction rank",
            title_font=dict(family="Manrope", size=12),
            tickfont=dict(color="#A8988A"),
        ),
        yaxis=dict(
            gridcolor="rgba(201,189,176,0.10)",
            zerolinecolor="rgba(201,189,176,0.25)",
            tickfont=dict(color="#A8988A"),
            title="Amount (USD)",
            title_font=dict(family="Manrope", size=12),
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
    """Render the premium page header."""
    st.markdown(
        """
        <div class="hero">
            <div class="kicker">TechLine Bank &middot; Fraud Intelligence Archive</div>
            <h1>AI Fraud Detection System - TechLine Bank</h1>
            <p>
                Upload a transaction ledger and let the Random Forest engine rank
                every record by fraud probability. Suspicious activity is marked
                in crimson, while live controls let analysts adjust the risk
                threshold without retraining the model.
            </p>
            <div class="pill-row">
                <span class="pill">Random Forest</span>
                <span class="pill">Class-weighted AI</span>
                <span class="pill">Risk Archive</span>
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
            "Place the file in the uploader below. Rows are validated before "
            "any prediction is made.",
        ),
        (
            "Step 03",
            "Review the alerts",
            "Inspect the crimson-highlighted rows, tune the threshold, and "
            "export flagged transactions for follow-up.",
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
        status_banner("SYSTEM ONLINE // AWAITING TRANSACTION LEDGER"),
        unsafe_allow_html=True,
    )

    artifacts_ready = MODEL_PATH.exists() and SCALER_PATH.exists()

    with st.sidebar:
        st.markdown("### TECHLINE // OPS")
        st.caption("FRAUD CONTROL PANEL")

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
            with st.container(border=True):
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

        status_slot.markdown(
            status_banner(
                "SCANNING TRANSACTIONS // CONSULTING THE RISK ARCHIVE",
                scanning=True,
            ),
            unsafe_allow_html=True,
        )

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
        status_banner(f"SYSTEM ONLINE // {fraud_count:,} THREAT(S) FLAGGED"),
        unsafe_allow_html=True,
    )

    st.caption(
        f"FILE: **{uploaded_file.name}** // "
        f"SCORED {total:,} TRANSACTION(S) // "
        f"THRESHOLD {threshold:.0%}"
    )

    with st.container(border=True):
        st.markdown("##### SCREENING OVERVIEW")
        metric_columns = st.columns(3)
        metric_columns[0].metric("TOTAL TRANSACTIONS", f"{total:,}")
        metric_columns[1].metric(
            "FRAUDULENT TRANSACTIONS DETECTED",
            f"{fraud_count:,}",
            help=(
                "Rows whose fraud probability is at or above the selected "
                "threshold."
            ),
        )
        metric_columns[2].metric("FRAUD RATE", f"{fraud_rate:.2f}%")

    chart_column, insight_column = st.columns([1, 1.35])

    with chart_column:
        with st.container(border=True):
            st.markdown("#### TRANSACTION COMPOSITION")
            render_donut_chart(total - fraud_count, fraud_count)

    with insight_column:
        with st.container(border=True):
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
                    "No transactions crossed the current threshold. If the batch "
                    "is expected to contain fraud, lower the threshold or "
                    "validate the input data."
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

    with st.container(border=True):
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
                "fraud probability; flagged transactions are marked in crimson."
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

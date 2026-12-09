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

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;600;700;900&family=Inter:wght@300;400;500;600&display=swap');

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

/* Smooth scroll */
html {
    scroll-behavior: smooth;
}

/* Фоновые летающие шары */
.bg-orbs {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    z-index: -1;
    overflow: hidden;
    pointer-events: none;
}

.orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(80px);
    opacity: 0.4;
    animation: floatOrb 20s ease-in-out infinite alternate;
}

.orb-1 {
    width: 50vw;
    height: 50vw;
    background: radial-gradient(circle, rgba(229, 57, 53, 0.15) 0%, transparent 70%);
    top: -10%;
    left: -10%;
}

.orb-2 {
    width: 40vw;
    height: 40vw;
    background: radial-gradient(circle, rgba(240, 237, 230, 0.08) 0%, transparent 70%);
    bottom: -10%;
    right: -10%;
    animation-duration: 25s;
    animation-direction: alternate-reverse;
}

@keyframes floatOrb {
    0% { transform: translate(0, 0) scale(1); }
    100% { transform: translate(10vw, 10vh) scale(1.2); }
}

/* Анимация появления при загрузке */
@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: var(--bg);
    color: var(--text);
}

/* Наводим красоту на контейнеры */
[data-testid="stVerticalBlock"] > div {
    animation: fadeUp 0.8s ease-out forwards;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Cinzel', serif !important;
    color: #F0EDE6 !important;
    letter-spacing: 0.06em;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

/* Карточки и эффекты при наведении */
div[data-testid="stMetric"], .insight-card, .empty-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    transition: all 0.4s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
}

div[data-testid="stMetric"]:hover, .insight-card:hover, .empty-card:hover {
    transform: translateY(-8px) scale(1.02);
    box-shadow: 0 15px 35px rgba(229, 57, 53, 0.15), 0 5px 15px rgba(0,0,0,0.5) !important;
    border-color: var(--crimson) !important;
}

div[data-testid="stMetricLabel"] p {
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

div[data-testid="stMetricValue"] {
    font-family: 'Cinzel', serif;
    color: #F0EDE6 !important;
    font-weight: 700;
}

/* Hero-секция */
.hero {
    position: relative;
    background: linear-gradient(135deg, rgba(34, 24, 26, 0.95), rgba(42, 30, 32, 0.9));
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    backdrop-filter: blur(10px);
    transition: all 0.5s ease;
}

.hero:hover {
    box-shadow: 0 15px 40px rgba(229, 57, 53, 0.1);
    border-color: var(--border-soft);
}

.hero h1 {
    font-size: 2.2rem;
    font-weight: 900;
    margin-bottom: 1rem;
}

.hero p {
    color: #CFC9C0 !important;
    font-size: 1.05rem;
    line-height: 1.7;
}

.hero .pill {
    background: rgba(240, 237, 230, 0.05);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 30px;
    padding: 0.4rem 1rem;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    transition: all 0.3s ease;
    display: inline-block;
    margin-right: 0.5rem;
    margin-top: 0.5rem;
}

.hero .pill:hover {
    transform: scale(1.05) translateY(-2px);
    background: rgba(240, 237, 230, 0.1);
    border-color: var(--text);
}

/* Статус-бар */
.status-banner {
    font-family: 'Cinzel', serif;
    letter-spacing: 0.15em;
    font-size: 0.8rem;
    padding: 0.8rem 1.2rem;
    margin-bottom: 1.5rem;
    border: 1px solid var(--border);
    border-radius: 12px;
    color: var(--text);
    background: rgba(240, 237, 230, 0.02);
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
}

.status-banner .dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #4CAF50;
    box-shadow: 0 0 15px #4CAF50;
    margin-right: 12px;
    animation: dotPulse 1.8s ease-in-out infinite;
}

@keyframes dotPulse {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.5); opacity: 0.5; }
}

/* Сайдбар */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(20, 12, 14, 1), rgba(34, 24, 26, 0.98));
    border-right: 1px solid var(--border);
    box-shadow: 5px 0 25px rgba(0, 0, 0, 0.5);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small {
    color: var(--muted) !important;
    font-family: 'Inter', sans-serif;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #1B1214 !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px;
}

/* Кнопки */
.stButton > button, div[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-family: 'Cinzel', serif !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.08em;
    transition: all 0.4s ease !important;
}

.stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover {
    background: var(--text) !important;
    color: var(--bg) !important;
    border-color: var(--text) !important;
    transform: translateY(-3px) scale(1.02);
    box-shadow: 0 5px 15px rgba(240, 237, 230, 0.2);
}

/* Загрузчик файлов */
div[data-testid="stFileUploader"] {
    background: rgba(34, 24, 26, 0.6);
    border: 2px dashed var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    transition: all 0.4s ease;
}

div[data-testid="stFileUploader"]:hover {
    border-color: var(--text);
    background: rgba(34, 24, 26, 0.8);
}

/* Графики */
div[data-testid="stPlotlyChart"] {
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 0.5rem;
    background: rgba(34, 24, 26, 0.4);
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    transition: all 0.4s ease;
}

div[data-testid="stPlotlyChart"]:hover {
    transform: translateY(-5px);
    border-color: var(--border-soft);
    box-shadow: 0 15px 35px rgba(0, 0, 0, 0.5);
}

/* Терминал */
.terminal {
    background: #0A0507;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem;
    font-family: 'Courier New', monospace;
    font-size: 0.9rem;
    line-height: 1.8;
    color: #C9BFAE;
    box-shadow: inset 0 0 40px rgba(0, 0, 0, 0.9);
}

.terminal .t-alert { color: #E53935; font-weight: 700; }
.terminal .t-success { color: #7BB661; }

::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: #140C0E;
}
::-webkit-scrollbar-thumb {
    background: #3A3A3A;
    border-radius: 10px;
}
::-webkit-scrollbar-thumb:hover {
    background: #6A6A6A;
}
</style>
"""


def _field(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@st.cache_resource(show_spinner=False)
def load_artifacts(model_mtime: float, scaler_mtime: float):
    del model_mtime, scaler_mtime
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


@st.cache_data(show_spinner=False)
def load_metadata(metadata_mtime: float) -> dict:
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
    try:
        return pd.read_csv(io.BytesIO(raw))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(raw), encoding="latin-1")


def score_transactions(model, scaler, df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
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
    if row.get("Prediction") == "Fraud":
        return ["background-color: #3A1719; color: #FF9A95; font-weight: 700;"] * len(row)
    return [""] * len(row)


def status_banner(text: str, scanning: bool = False) -> str:
    css_class = "status-banner scanning" if scanning else "status-banner"
    return f'<div class="{css_class}"><span class="dot"></span>{text}</div>'


def render_donut_chart(normal_count: int, fraud_count: int, amount_at_risk: float, total: int) -> None:
    if total <= 0:
        st.info("No transactions are available to compose the chart.")
        return

    fraud_hover = (
        "<b>CRITICAL: Fraud Detected</b><br>"
        f"Transactions: {fraud_count:,}<br>"
        f"Amount at Risk: ${amount_at_risk:,.2f}"
    )
    normal_hover = f"Normal Transactions: {normal_count:,}"

    figure = go.Figure(
        go.Pie(
            labels=["Normal", "Fraud"],
            values=[normal_count, fraud_count],
            hole=0.55,
            sort=False,
            direction="clockwise",
            pull=[0, 0.15],
            marker=dict(colors=["#4A3B36", "#E53935"], line=dict(color="#140C0E", width=2)),
            textinfo="label+percent",
            textposition="outside",
            textfont=dict(family="Inter", size=14, color="#F0EDE6"),
            customdata=[normal_hover, fraud_hover],
            hovertemplate="%{customdata}<extra></extra>",
            automargin=True,
        )
    )
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=60, b=60, l=40, r=40),
        height=430,
        showlegend=True,
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center", font=dict(family="Inter", color="#F0EDE6", size=13)),
        annotations=[dict(text=f"<b>SCANNED</b><br>{total:,}", x=0.5, y=0.5, showarrow=False, font=dict(family="Cinzel", size=15, color="#F0EDE6"))],
        transition_duration=1000,
    )

    event = None
    try:
        event = st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False}, on_select="rerun", selection_mode="points", key="fraud_donut")
    except TypeError:
        event = st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False}, key="fraud_donut")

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
            if st.session_state.get("chart_ignore") != signature and st.session_state.get("chart_sig") != signature:
                st.session_state["chart_sig"] = signature
                st.session_state["chart_filter"] = label


def render_flagged_amounts(fraud_df: pd.DataFrame) -> None:
    st.markdown("#### TOP FLAGGED AMOUNTS")
    if fraud_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="NO FRAUD FLAGGED AT THIS THRESHOLD", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(family="Cinzel", size=14, color="#E53935"))
    else:
        top = fraud_df.nlargest(10, "Amount")
        labels = [f"#{index + 1}" for index in range(len(top))]
        fig = go.Figure(
            go.Bar(
                x=labels, y=top["Amount"], customdata=top["Time"],
                marker=dict(color="#E53935", line=dict(color="#3A3A3A", width=1.5)),
                text=[f"${value:,.0f}" for value in top["Amount"]], textposition="outside",
                textfont=dict(family="Inter", size=13, color="#F0EDE6"),
                hovertemplate="Transaction %{x}<br>Time: %{customdata:,.0f}<br>Amount: $%{y:,.2f}<extra></extra>",
            )
        )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20), height=300,
        font=dict(family="Inter", color="#F0EDE6"),
        xaxis=dict(showgrid=False, title="Flagged transaction rank", title_font=dict(family="Inter", size=12), tickfont=dict(color="#A9A29A")),
        yaxis=dict(gridcolor="rgba(240,237,230,0.08)", zerolinecolor="rgba(240,237,230,0.2)", tickfont=dict(color="#A9A29A"), title="Amount (USD)", title_font=dict(family="Inter", size=12)),
        transition_duration=1000,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="flagged_amounts")


def render_hero() -> None:
    st.markdown("""
        <div class="hero">
            <div class="kicker" style="text-transform: uppercase; letter-spacing: 0.3em; color: #A9A29A; font-size: 0.75rem; margin-bottom: 1rem;">TechLine Bank // Fraud Intelligence Unit</div>
            <h1>AI Fraud Detection System</h1>
            <p>Upload a transaction export and let the Random Forest engine rank every record by fraud probability. Crisp monochrome controls let analysts tune the risk threshold without retraining the model, while crimson alerts mark every suspicious transaction.</p>
            <div style="margin-top: 1.5rem;">
                <span class="pill">Random Forest</span>
                <span class="pill">Class-weighted AI</span>
                <span class="pill">Explainable Alerts</span>
                <span class="pill">Batch CSV Scoring</span>
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_empty_state() -> None:
    st.markdown("### START A SCREENING")
    columns = st.columns(3)
    steps = [
        ("Step 01", "Prepare the export", "Use a CSV with the columns Time, Amount, V1-V28 and, optionally, the ground-truth label Class."),
        ("Step 02", "Upload the batch", "Drop the file into the scanner below. Rows are validated before any prediction is made."),
        ("Step 03", "Review the alerts", "Inspect the crimson-highlighted rows, tune the threshold, and export flagged transactions for follow-up."),
    ]
    for column, (step, title, body) in zip(columns, steps):
        with column:
            st.markdown(f'<div class="empty-card"><div class="step">{step}</div><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)

    st.markdown("")
    with st.expander("EXPECTED FILE FORMAT"):
        st.write("The uploader accepts the original dataset schema or any export that contains at least the 30 model features:")
        st.code("Time, V1, V2, ..., V28, Amount[, Class]\n0.0, -1.359807, -0.072781, ..., 149.62[, 0]", language="text")
        st.caption("Extra columns such as transaction IDs are preserved in the results table and in the downloadable alert file. The Class column is not required for scoring; if present, it enables an optional ground-truth check.")
    st.info("No dataset is bundled with this project. Download creditcard.csv from Kaggle, train the model with `python train_model.py`, and upload a transaction CSV here.")


def render_explanation(row: pd.Series) -> None:
    st.markdown("### TRANSACTION DETAILS & EXPLANATION")
    try:
        amount = float(pd.to_numeric(pd.Series([row.get("Amount")]), errors="coerce").fillna(0.0).iloc[0])
    except Exception:
        amount = 0.0
    try:
        trans_time = float(pd.to_numeric(pd.Series([row.get("Time")]), errors="coerce").fillna(0.0).iloc[0])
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

    top_features = sorted(feature_impacts.items(), key=lambda item: item[1], reverse=True)[:3]
    st.markdown("#### TOP 3 INFLUENTIAL FEATURES")
    if not top_features:
        st.info("No V1-V28 features are available for this transaction.")
    else:
        tallest = top_features[0][1] or 1.0
        for name, value in top_features:
            ratio = max(0.0, min(1.0, value / tallest))
            st.markdown(f"**{name}** &nbsp;—&nbsp; impact score `{value:.3f}`")
            st.progress(ratio)
        st.caption("Feature impact is approximated from the transaction's strongest absolute standardized feature values (V1-V28).")


def generate_report(total: int, fraud_count: int, amount_saved: float, net_savings: float, threshold: float) -> tuple[bytes, str, str]:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["TechLine Bank - Fraud Detection Report", "", f"Generated: {generated}", f"Decision threshold: {threshold:.0%}", "", f"Total Transactions: {total:,}", f"Fraud Detected: {fraud_count:,}", f"Amount Saved: ${amount_saved:,.2f}", f"Net Savings: ${net_savings:,.2f}"]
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
        data = raw.encode("latin-1") if isinstance(raw, str) else bytes(raw)
        return data, "fraud_report.pdf", "application/pdf"
    except Exception:
        return ("\n".join(lines) + "\n").encode("utf-8"), "report.txt", "text/plain"


def main() -> None:
    st.set_page_config(page_title="AI Fraud Detection System - TechLine Bank", page_icon="\U0001f6e1\ufe0f", layout="wide", initial_sidebar_state="expanded")
    
    # Вставляем фоновые шары
    st.markdown('<div class="bg-orbs"><div class="orb orb-1"></div><div class="orb orb-2"></div></div>', unsafe_allow_html=True)
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_hero()

    status_slot = st.empty()
    status_slot.markdown(status_banner("SYSTEM ONLINE // AWAITING TRANSACTION UPLINK"), unsafe_allow_html=True)

    artifacts_ready = MODEL_PATH.exists() and SCALER_PATH.exists()

    with st.sidebar:
        st.markdown("### TECHLINE // OPS")
        st.caption("GOTHIC FRAUD CONTROL PANEL")
        threshold = st.slider("DECISION THRESHOLD", min_value=0.05, max_value=0.95, value=DEFAULT_THRESHOLD, step=0.05)
        display_limit = st.selectbox("ROWS SHOWN IN THE TABLE", options=[100, 500, 1000, 5000, "All"], index=1)
        sort_by = st.selectbox("SORT TABLE BY", ["Time (Original Order)", "Risk (Highest Fraud Probability)"])
        processing_mode = st.radio("PROCESSING MODE", options=["15k", "Full"], index=0, horizontal=True)
        processing_mode_key = "15k" if processing_mode == "15k" else "full"
        only_fraud = st.checkbox("SHOW ONLY FRAUDULENT TRANSACTIONS", value=False)

        st.divider()
        st.markdown("#### BUSINESS IMPACT SETTINGS")
        avg_fraud_amount = st.number_input("Average Fraud Amount ($)", min_value=0.0, value=122.0, step=1.0)
        review_cost = st.number_input("Cost per Manual Review ($)", min_value=0.0, value=15.0, step=1.0)
        simulate_clicked = st.button("Simulate Live Transactions", use_container_width=True)

        st.divider()
        st.markdown("#### WORKFLOW")
        st.caption("01 // Train the model\n02 // Upload a CSV\n03 // Tune the threshold\n04 // Export flagged alerts")

        if artifacts_ready:
            st.divider()
            st.markdown("#### MODEL STATUS")
            st.caption(f"MODEL: {MODEL_PATH.name}")
            st.caption(f"SCALER: {SCALER_PATH.name}")
            metadata = load_metadata(METADATA_PATH.stat().st_mtime if METADATA_PATH.exists() else 0.0)
            if metadata:
                metrics = metadata.get("metrics", {})
                st.caption(f"TRAINED: {metadata.get('trained_at_utc', 'unknown')}\nRECALL: {metrics.get('recall', 0):.3f} // PRECISION: {metrics.get('precision', 0):.3f}")
        st.divider()
        st.caption("CASE B1 // ALMATY 2026")

    if not artifacts_ready:
        st.error("Model artifacts were not found. Train the model before using the web interface.")
        st.code("python train_model.py", language="bash")
        st.stop()

    model_mtime = MODEL_PATH.stat().st_mtime
    scaler_mtime = SCALER_PATH.stat().st_mtime
    metadata_mtime = METADATA_PATH.stat().st_mtime if METADATA_PATH.exists() else 0.0

    try:
        model, scaler = load_artifacts(model_mtime, scaler_mtime)
    except Exception as exc:
        st.error(f"The model artifacts could not be loaded: {exc}")
        st.stop()

    metadata = load_metadata(metadata_mtime)
    feature_columns = list(getattr(model, "feature_names_in_", [])) or list(metadata.get("feature_columns", [])) or FALLBACK_FEATURES

    uploaded_file = st.file_uploader("UPLOAD A TRANSACTION CSV FILE", type=["csv"], help="The file must contain Time, Amount, and the V1-V28 features.")

    if uploaded_file is None:
        render_empty_state()
        st.markdown('<div class="footer-note">TECHLINE BANK // AI FRAUD DETECTION SYSTEM // CASE B1 // ALMATY 2026</div>', unsafe_allow_html=True)
        return

    st.markdown("<br><br>", unsafe_allow_html=True)
    source_key = f"{uploaded_file.name}:{uploaded_file.size}:{model_mtime}:{scaler_mtime}:{processing_mode_key}"
    cached_scores = st.session_state.get("scored_key") == source_key
    invalid_count = st.session_state.get("invalid_count", 0)

    if cached_scores and "scored" in st.session_state:
        scored = st.session_state["scored"]
    else:
        status_slot.markdown(status_banner("SCANNING TRANSACTIONS // DECRYPTING RISK SIGNALS", scanning=True), unsafe_allow_html=True)
        try:
            df = read_csv_bytes(uploaded_file.getvalue())
        except Exception as exc:
            st.error(f"The uploaded file could not be parsed as CSV: {exc}")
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

        missing_columns = [column for column in feature_columns if column not in df.columns]
        if missing_columns:
            st.error(f"The uploaded file is missing {len(missing_columns)} required column(s): {', '.join(missing_columns[:10])}")
            st.stop()

        cleaned = df.copy()
        for column in feature_columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

        invalid_mask = cleaned[feature_columns].isna().any(axis=1)
        invalid_count = int(invalid_mask.sum())
        valid = cleaned.loc[~invalid_mask].copy()

        if valid.empty:
            st.error("None of the rows contain valid numeric values for the required features.")
            st.stop()

        if processing_mode_key == "15k" and len(valid) > 15000:
            valid = valid.sample(n=15000, random_state=42).sort_index()

        scan_total = len(valid)
        progress_bar = st.progress(0)
        progress_text = st.empty()
        scan_steps = 40
        for scan_step in range(scan_steps + 1):
            fraction = scan_step / scan_steps
            scanned = int(scan_total * fraction)
            progress_text.markdown(f"**SCANNING TRANSACTIONS... {scanned:,} / {scan_total:,}**")
            progress_bar.progress(int(fraction * 100))
            if scan_step < scan_steps:
                time.sleep(1.6 / scan_steps)
        progress_text.empty()
        progress_bar.empty()

        try:
            with st.spinner("SCORING TRANSACTIONS WITH THE RANDOM FOREST ENGINE ..."):
                scored = score_transactions(model=model, scaler=scaler, df=valid, feature_columns=feature_columns)
        except Exception as exc:
            st.error(f"Scoring failed: {exc}")
            st.stop()

        st.session_state["scored"] = scored
        st.session_state["scored_key"] = source_key
        st.session_state["invalid_count"] = invalid_count
        st.session_state["chart_filter"] = None
        st.session_state["chart_sig"] = None
        st.session_state["chart_ignore"] = None

    if invalid_count:
        st.warning(f"{invalid_count:,} row(s) with missing or non-numeric feature values were excluded from scoring.")

    scored["Prediction"] = np.where(scored["Fraud Probability"] >= threshold, "Fraud", "Normal")
    if sort_by == "Risk (Highest Fraud Probability)":
        scored = scored.sort_values("Fraud Probability", ascending=False).reset_index(drop=True)
    else:
        scored = scored.sort_values("Time").reset_index(drop=True) if "Time" in scored.columns else scored.reset_index(drop=True)

    y_pred = (scored["Prediction"] == "Fraud").astype(int).to_numpy()
    chart_fraud_count = int((y_pred == 1).sum())
    chart_normal_count = int((y_pred == 0).sum())
    chart_total = chart_fraud_count + chart_normal_count

    with st.expander("🔍 Debug: Data Verification", expanded=True):
        rows_loaded = int(st.session_state.get("debug_rows_loaded", len(scored)))
        st.write(f"Total rows loaded: {rows_loaded:,}")
        st.write(f"Rows processed: {len(scored):,}")
        st.write(f"Processing mode: {processing_mode}")
        if st.session_state.get("debug_has_class", "Class" in scored.columns):
            st.write(f"Actual Fraud in file (Class == 1): {int(st.session_state.get('debug_actual_fraud', 0)):,}")
            st.write(f"Actual Normal in file (Class == 0): {int(st.session_state.get('debug_actual_normal', 0)):,}")
        else:
            st.write("No Class column")
        st.write(f"Model Predicted Fraud: {int((y_pred == 1).sum()):,}")
        st.write(f"Model Predicted Normal: {int((y_pred == 0).sum()):,}")

    total = len(scored)
    fraud_df = scored.loc[scored["Prediction"] == "Fraud"]
    fraud_count = len(fraud_df)
    fraud_rate = (fraud_count / total * 100.0) if total else 0.0
    amount_flagged = float(pd.to_numeric(fraud_df["Amount"], errors="coerce").fillna(0.0).sum()) if "Amount" in fraud_df.columns else 0.0

    status_slot.markdown(status_banner(f"SYSTEM ONLINE // {fraud_count:,} THREAT(S) FLAGGED"), unsafe_allow_html=True)
    st.caption(f"FILE: **{uploaded_file.name}** // SCORED {total:,} TRANSACTION(S) // MODE {processing_mode.upper()} // THRESHOLD {threshold:.0%}")

    st.markdown("### NUMERICAL METRICS")
    metric_row = st.columns([1, 1])
    metric_row[0].metric("TOTAL TRANSACTIONS", f"{total:,}")
    metric_row[1].metric("FRAUD RATE", f"{fraud_rate:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    prominent_metric = st.columns([1])
    prominent_metric[0].metric("FRAUDULENT TRANSACTIONS DETECTED", f"{fraud_count:,}", help="Rows whose fraud probability is at or above the selected threshold.")

    st.markdown("<br><br>", unsafe_allow_html=True)
    chart_column, insight_column = st.columns([1.5, 1])

    with chart_column:
        st.markdown("#### MODEL PREDICTION COMPOSITION")
        render_donut_chart(normal_count=chart_normal_count, fraud_count=chart_fraud_count, amount_at_risk=amount_flagged, total=chart_total)

    with insight_column:
        st.markdown("#### SCREENING SUMMARY")
        top_probability = float(scored["Fraud Probability"].max()) if fraud_count else 0.0
        recommendation = "Prioritise the highest-probability alerts for manual review before settlement." if fraud_count else "No transactions crossed the current threshold."
        st.markdown(f'<div class="insight-card"><h4>BATCH RISK OVERVIEW</h4><p><strong>{fraud_count:,}</strong> of <strong>{total:,}</strong> transactions are flagged as fraudulent (<strong>{fraud_rate:.2f}%</strong>).</p><p>Highest fraud probability: <strong>{top_probability:.2%}</strong>.</p><p>Amount flagged as fraud: <strong>${amount_flagged:,.2f}</strong>.</p><p>{recommendation}</p></div>', unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    with st.container():
        render_flagged_amounts(fraud_df)

    if "Class" in scored.columns:
        truth = pd.to_numeric(scored["Class"], errors="coerce")
        truth_mask = truth.isin([0, 1])
        if truth_mask.any():
            true_positive = int(((truth.loc[truth_mask] == 1) & (scored.loc[truth_mask, "Prediction"] == "Fraud")).sum())
            false_positive = int(((truth.loc[truth_mask] == 0) & (scored.loc[truth_mask, "Prediction"] == "Fraud")).sum())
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

    st.markdown("<br><br>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### BUSINESS IMPACT SUMMARY")
        impact_columns = st.columns(3)
        impact_columns[0].metric("AMOUNT SAVED", f"${amount_saved:,.2f}")
        impact_columns[1].metric("REVIEW COST", f"${total_review_cost:,.2f}")
        impact_columns[2].metric("NET SAVINGS", f"${net_savings:,.2f}")
        if has_truth:
            st.caption(f"True positives: {true_positive:,} // False positives: {false_positive:,} (from the Class column).")
        else:
            st.caption("Ground truth unavailable, so all flagged transactions are counted as true positives and review cost is estimated at $0.")

    st.markdown("<br>", unsafe_allow_html=True)
    report_bytes, report_name, report_mime = generate_report(total=total, fraud_count=fraud_count, amount_saved=amount_saved, net_savings=net_savings, threshold=threshold)
    st.download_button("DOWNLOAD PDF REPORT", data=report_bytes, file_name=report_name, mime=report_mime)

    if simulate_clicked:
        st.markdown("### LIVE STREAM SIMULATION")
        stream_slot = st.empty()
        stream_sample = scored.sample(n=min(10, len(scored)))
        for _, stream_row in stream_sample.iterrows():
            stream_amount = float(pd.to_numeric(pd.Series([stream_row.get("Amount")]), errors="coerce").fillna(0.0).iloc[0]) if pd.notna(stream_row.get("Amount")) else 0.0
            stream_probability = float(stream_row.get("Fraud Probability", 0.0))
            if stream_probability >= threshold:
                stream_slot.markdown(f'<div class="stream-blocked">&#9679; BLOCKED: ${stream_amount:,.2f} &mdash; FRAUD ALERT</div>', unsafe_allow_html=True)
            else:
                stream_slot.markdown(f'<div class="stream-approved">&#9679; APPROVED: ${stream_amount:,.2f}</div>', unsafe_allow_html=True)
            time.sleep(0.1)
        st.caption("Live stream simulation complete — 10 transactions inspected.")

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.divider()
    st.markdown("### TRANSACTION-LEVEL RESULTS")

    amount_numeric = pd.to_numeric(scored["Amount"], errors="coerce")
    amount_min = float(amount_numeric.min()) if amount_numeric.notna().any() else 0.0
    amount_max = float(amount_numeric.max()) if amount_numeric.notna().any() else 1.0
    if amount_max <= amount_min:
        amount_max = amount_min + 1.0
    amount_step = max(1.0, round((amount_max - amount_min) / 100.0, 2))

    filter_columns = st.columns(2)
    filter_min = filter_columns[0].number_input("Filter by Minimum Amount", min_value=0.0, max_value=amount_max, value=amount_min, step=amount_step)
    filter_max = filter_columns[1].number_input("Filter by Maximum Amount", min_value=0.0, max_value=amount_max, value=amount_max, step=amount_step)

    if filter_min > filter_max:
        st.warning("Minimum amount exceeds maximum amount; the filters were reset to the full range.")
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
            st.caption(f"Showing first {MAX_TABLE_ROWS:,} rows out of {total_view:,} transactions.")
            display = view.head(MAX_TABLE_ROWS)
        else:
            st.caption(f"Showing {len(view):,} row(s) out of {total_view:,} transactions.")
            display = view

        lead_columns = [column for column in ("Prediction", "Fraud Probability") if column in display]
        other_columns = [column for column in display.columns if column not in lead_columns]
        table = display[lead_columns + other_columns]

        formatters = {"Fraud Probability": "{:.4%}", "Time": "{:,.0f}"}
        if "Amount" in table.columns:
            formatters["Amount"] = "${:,.2f}"
        for column in table.columns:
            if column.startswith("V") and column[1:].isdigit():
                formatters[column] = "{:,.3f}"

        styled = table.style.apply(highlight_fraud_rows, axis=1).format(formatters, na_rep="-")

        selected_position = None
        try:
            table_event = st.dataframe(styled, use_container_width=True, height=470, on_select="rerun", selection_mode="single-row", key="results_table")
            selection = _field(table_event, "selection")
            rows = _field(selection, "rows", []) or []
            if rows:
                selected_position = rows[0]
        except TypeError:
            st.dataframe(styled, use_container_width=True, height=470)

        shown = len(display)
        st.caption(f"Rows follow the selected sort order; flagged transactions are highlighted in crimson. Click a row to inspect it ({shown:,} shown).")

        picker_options = [None] + list(range(len(display)))
        picked_position = st.selectbox("Inspect a transaction (fallback selector)", options=picker_options, format_func=lambda position: "Select a row..." if position is None else f"Row {position + 1} — ${float(display.iloc[position]['Amount']):,.2f} — {display.iloc[position]['Prediction']}", key="xai_picker")

        if selected_position is None and picked_position is not None:
            selected_position = picked_position

        if selected_position is not None and selected_position < len(display):
            st.divider()
            render_explanation(display.iloc[selected_position])

        csv_bytes = fraud_df.to_csv(index=False).encode("utf-8")
        st.download_button("DOWNLOAD FLAGGED TRANSACTIONS (CSV)", data=csv_bytes, file_name="flagged_transactions.csv", mime="text/csv", disabled=fraud_count == 0)

    if "Class" in scored.columns:
        with st.expander("GROUND-TRUTH EVALUATION (OPTIONAL)"):
            truth = pd.to_numeric(scored["Class"], errors="coerce")
            truth_mask = truth.isin([0, 1])
            if not truth_mask.any():
                st.info("The Class column is present but contains no binary labels, so ground-truth metrics cannot be computed.")
            else:
                y_true = truth.loc[truth_mask].astype(int)
                y_pred_truth = (scored.loc[truth_mask, "Prediction"] == "Fraud").astype(int)
                precision = precision_score(y_true, y_pred_truth, zero_division=0)
                recall = recall_score(y_true, y_pred_truth, zero_division=0)
                f1 = f1_score(y_true, y_pred_truth, zero_division=0)
                matrix = confusion_matrix(y_true, y_pred_truth, labels=[0, 1])
                cols = st.columns(3)
                cols[0].metric("PRECISION", f"{precision:.3f}")
                cols[1].metric("RECALL", f"{recall:.3f}")
                cols[2].metric("F1-SCORE", f"{f1:.3f}")
                st.dataframe(pd.DataFrame(matrix, index=["Actual normal", "Actual fraud"], columns=["Predicted normal", "Predicted fraud"]), use_container_width=True)
                st.caption("Metrics are computed at the selected threshold using the labels supplied in the uploaded file.")

    st.markdown("### SECURITY EVENT LOG")
    threat_level = "HIGH" if fraud_count else "LOW"
    log_entries = [
        ("system", "[SYSTEM] Initializing threat detection engine..."),
        ("info", f"[INFO] Batch uploaded: {html.escape(uploaded_file.name)}"),
        ("scan", f"[SCAN] Analyzing {total:,} records..."),
        ("alert", f"[ALERT] {fraud_count:,} anomalies detected."),
        ("success", f"[SUCCESS] Scan complete. Threat level: {threat_level}."),
    ]
    log_html = "".join(f'<div class="t-{css_class}">{message}</div>' for css_class, message in log_entries)
    st.markdown(f'<div class="terminal">{log_html}</div>', unsafe_allow_html=True)

    st.markdown('<div class="footer-note">TECHLINE BANK // AI FRAUD DETECTION SYSTEM // CASE B1 // ALMATY 2026</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()

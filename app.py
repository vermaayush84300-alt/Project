from __future__ import annotations

import base64
import hashlib
import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from hrpredict.data import prepare_dataset, read_employee_csv
from hrpredict.model import (
    ARTIFACT_SCHEMA_VERSION,
    load_artifact,
    metrics_at_threshold,
    predict_employee,
    save_artifact,
    train_models,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
MODEL_PATH = ROOT / "models" / "hrpredict_model.joblib"

st.set_page_config(
    page_title="HRPredict AI | Workforce Intelligence",
    page_icon=str(ROOT / "assets" / "hrpredict_favicon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

# A light, professional interface designed for an HR analytics / enterprise demo.
st.markdown(
    """
<style>
    :root {
        --ink: #142f35;
        --muted: #64777b;
        --teal: #287271;
        --teal-dark: #174c4b;
        --mint: #eaf4f1;
        --canvas: #f4f7f6;
        --line: #e2eae7;
        --amber: #c28b3c;
    }
    .stApp { background: var(--canvas); }
    [data-testid="stAppViewContainer"] { background: var(--canvas); }
    [data-testid="stHeader"] { background: rgba(244,247,246,.88); }
    .block-container { max-width: 1510px; padding-top: 1.35rem; padding-bottom: 2.8rem; }
    [data-testid="stSidebar"] { background: #edf3f1; border-right: 1px solid #e0e8e5; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #435d60; }
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid var(--line); border-radius: 15px;
        padding: 15px 17px; box-shadow: 0 2px 10px rgba(20,47,53,.035);
    }
    [data-testid="stMetricLabel"] p { color: #6a7d80; font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--ink); font-weight: 750; }
    div[data-testid="stForm"] { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 18px; }
    div.stButton > button, div.stDownloadButton > button, button[kind="primary"] {
        border-radius: 10px; font-weight: 650; min-height: 2.65rem;
    }
    div.stButton > button[kind="primary"], button[kind="primary"] {
        background: var(--teal); border-color: var(--teal); color: white;
    }
    div.stButton > button:hover { border-color: var(--teal-dark); color: var(--teal-dark); }

    /* Website-style sidebar navigation: native clickable buttons, not radio inputs. */
    [data-testid="stSidebar"] [class*="st-key-nav_"] button {
        width: 100%; min-height: 2.8rem; justify-content: flex-start;
        text-align: left; padding: .55rem .85rem; margin: .12rem 0;
        border-radius: 11px; border: 1px solid transparent;
        background: transparent; color: #405b5e; font-weight: 620;
        box-shadow: none; transition: background .15s ease, color .15s ease, border-color .15s ease;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button > div {
        width: 100%; justify-content: flex-start;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {
        background: #246c67 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border-color: #246c67 !important;
        box-shadow: 0 4px 12px rgba(36,108,103,.16);
    }
    /* Streamlit may apply a separate text color to the button's inner paragraph/span.
       Force readable contrast for every child so the active label never disappears. */
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] *,
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] p,
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"] {
        color: #294f50 !important;
        -webkit-text-fill-color: #294f50 !important;
        background: transparent !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"] *,
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"] p,
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"] span {
        color: #294f50 !important;
        -webkit-text-fill-color: #294f50 !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"]:hover,
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"]:hover * {
        background: #1f625d !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"]:hover {
        background: #e1eeea; color: #174c4b; border-color: #d2e3dd;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button:focus-visible {
        outline: 3px solid rgba(40,114,113,.25); outline-offset: 2px;
    }
    div[data-testid="stTabs"] button { font-weight: 650; }
    .brand-sub {
        color:#708487; font-size:10px; margin:4px 0 15px 62px;
        letter-spacing:.11em; font-weight:750; text-transform:uppercase;
    }
    .sidebar-section-label {
        display:flex; align-items:center; justify-content:space-between;
        margin: 16px 2px 9px; color:#718587; font-size:10px;
        letter-spacing:.13em; font-weight:800;
    }
    .sidebar-section-label span:last-child {
        letter-spacing:.04em; font-weight:650; color:#91a19f;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button [data-testid="stIconMaterial"] {
        font-size:19px; margin-right:7px;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] [data-testid="stIconMaterial"] {
        color:#ffffff;
    }
    [data-testid="stSidebar"] .st-key-brand_home button {
        min-height:62px; padding: .55rem .8rem .55rem 62px !important;
        justify-content:flex-start; text-align:left; background-color:#e3f0eb;
        background-repeat:no-repeat; background-position:12px center;
        background-size:40px 40px; border:1px solid #d5e6df;
        border-radius:15px; color:#142f35; font-size:17px; font-weight:850;
        box-shadow:0 3px 10px rgba(20,47,53,.035);
        transition:transform .15s ease, box-shadow .15s ease, background-color .15s ease;
    }
    [data-testid="stSidebar"] .st-key-brand_home button > div {
        width:100%; justify-content:flex-start !important;
    }
    [data-testid="stSidebar"] .st-key-brand_home button:hover {
        background-color:#d9ebe4; border-color:#bcd8cc; color:#174c4b;
        box-shadow:0 7px 16px rgba(20,47,53,.08); transform:translateY(-1px);
    }
    [data-testid="stSidebar"] .st-key-brand_home button:focus-visible {
        outline:3px solid rgba(40,114,113,.25); outline-offset:2px;
    }
    .hero {
        background: linear-gradient(112deg, #183c3d 0%, #236260 66%, #398178 100%);
        color:white; padding:25px 28px; border-radius:19px; margin: 2px 0 20px 0;
        box-shadow: 0 10px 26px rgba(26,75,72,.14);
    }
    .hero-kicker { color:#c5e2d9; text-transform:uppercase; letter-spacing:.13em; font-size:11px; font-weight:750; }
    .hero h1 { color:white; font-size:31px; line-height:1.2; margin:7px 0 8px 0; letter-spacing:-.025em; }
    .hero p { color:#e1efeb; margin:0; font-size:14px; max-width:780px; }
    .hero-meta { display:flex; gap:9px; flex-wrap:wrap; margin-top:16px; }
    .hero-chip { background:rgba(255,255,255,.13); color:#edf7f4; border:1px solid rgba(255,255,255,.13); border-radius:999px; padding:5px 10px; font-size:11px; }
    .page-intro { margin: 2px 0 18px 0; }
    .page-eyebrow { color:var(--teal); text-transform:uppercase; letter-spacing:.12em; font-size:10px; font-weight:800; margin-bottom:4px; }
    .page-intro h2 { color:var(--ink); font-size:25px; margin:0 0 4px 0; letter-spacing:-.02em; }
    .page-intro p { color:var(--muted); font-size:13px; margin:0; }
    .panel-title { color:var(--ink); font-size:15px; font-weight:750; margin:0 0 3px 0; }
    .panel-note { color:#75868a; font-size:11px; margin-bottom:10px; }
    .insight-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 16px; min-height:105px; }
    .insight-label { color:#75868a; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.07em; }
    .insight-value { color:var(--ink); font-size:18px; font-weight:800; margin:7px 0 3px 0; }
    .insight-copy { color:#64777b; font-size:12px; line-height:1.45; }
    .status-pill { display:inline-block; padding:5px 9px; border-radius:999px; background:#e8f4ef; color:#17634e; font-size:11px; font-weight:750; }
    .notice { border:1px solid #e4e9df; background:#fbfcf8; border-radius:12px; padding:12px 14px; color:#59696a; font-size:12px; line-height:1.55; }
    .prediction-wrap { background:white; border:1px solid var(--line); border-radius:17px; padding:18px; }
    .prediction-score { font-size:38px; font-weight:850; color:var(--ink); letter-spacing:-.035em; }
    .small-muted { color:#748588; font-size:11px; }
    hr { border-color:#e4ece8; }
    @media (max-width: 760px) {
        .hero { padding:20px; }
        .hero h1 { font-size:25px; }
        .page-intro h2 { font-size:22px; }
    }

    /* Readability pass: consistent, comfortable dashboard typography. */
    html, body, [class*="css"], .stApp {
        font-size: 15px;
    }
    .stMarkdown, .stMarkdown p, [data-testid="stMarkdownContainer"] p,
    [data-testid="stText"], [data-testid="stCaptionContainer"] {
        font-size: 15px;
        line-height: 1.55;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        font-size: 14px;
        line-height: 1.45;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button {
        font-size: 14.5px;
        min-height: 2.95rem;
    }
    [data-testid="stSidebar"] .st-key-brand_home button { font-size: 18px; }
    .brand-sub { font-size: 11px; }
    .sidebar-section-label { font-size: 11px; }
    .hero-kicker { font-size: 12px; }
    .hero h1 { font-size: 34px; }
    .hero p { font-size: 16px; line-height: 1.55; }
    .hero-chip { font-size: 12px; }
    .page-eyebrow { font-size: 11px; }
    .page-intro h2 { font-size: 28px; line-height: 1.25; }
    .page-intro p { font-size: 15px; line-height: 1.5; }
    .panel-title { font-size: 17px; }
    .panel-note { font-size: 13px; line-height: 1.45; }
    .insight-label { font-size: 12px; }
    .insight-value { font-size: 21px; }
    .insight-copy { font-size: 14px; line-height: 1.5; }
    .status-pill { font-size: 12px; }
    .notice { font-size: 14px; line-height: 1.6; }
    .small-muted { font-size: 12px; }
    .prediction-score { font-size: 42px; }
    div.stButton > button, div.stDownloadButton > button,
    button[kind="primary"], [data-testid="stFormSubmitButton"] button {
        font-size: 14.5px;
    }
    [data-testid="stMetricLabel"] p { font-size: 13px; }
    [data-testid="stMetricValue"] { font-size: 26px; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { font-size: 14px; }
    [data-testid="stWidgetLabel"] p, [data-testid="stSlider"] label,
    [data-testid="stSelectbox"] label, [data-testid="stMultiSelect"] label {
        font-size: 14px;
    }
    div[data-testid="stTabs"] button { font-size: 14px; }
</style>
""",
    unsafe_allow_html=True,
)

# Use the same transparent brand mark in the clickable sidebar home control.
LOGO_PATH = ROOT / "assets" / "hrpredict_logo.png"
if LOGO_PATH.exists():
    _logo_b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    st.markdown(
        f"""<style>
        [data-testid="stSidebar"] .st-key-brand_home button {{
            background-image: url("data:image/png;base64,{_logo_b64}") !important;
        }}
        </style>""",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_read_csv(payload: bytes) -> pd.DataFrame:
    return read_employee_csv(payload)


def attrition_flag(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.casefold().isin(
        ["yes", "y", "true", "1"]
    )


def money(value: float) -> str:
    return f"₹{value:,.0f}"


def page_intro(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-intro">
            <div class="page-eyebrow">{eyebrow}</div>
            <h2>{title}</h2>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_style(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", color="#435d60", size=11),
        margin=dict(l=12, r=12, t=24, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#173f40", font_color="#ffffff"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#edf1ef", zeroline=False, linecolor="#dbe5e1")
    fig.update_yaxes(showgrid=True, gridcolor="#edf1ef", zeroline=False, linecolor="#dbe5e1")
    return fig


def load_data_from_ui() -> tuple[pd.DataFrame | None, str | None, str | None]:
    uploaded = st.sidebar.file_uploader("Upload employee CSV", type=["csv"], help="The bundled HR dataset loads automatically. Upload another compatible file to replace it for this session.")
    try:
        if uploaded is not None:
            payload = uploaded.getvalue()
            return cached_read_csv(payload), hashlib.sha256(payload).hexdigest(), uploaded.name
        if DEFAULT_DATA.exists():
            payload = DEFAULT_DATA.read_bytes()
            return cached_read_csv(payload), hashlib.sha256(payload).hexdigest(), DEFAULT_DATA.name
    except Exception as exc:
        st.sidebar.error(f"Could not read the CSV: {exc}")
    return None, None, None


def load_matching_saved_result(file_hash: str) -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    try:
        artifact = load_artifact(MODEL_PATH)
        if artifact.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            return None
        if artifact.get("dataset_hash") != file_hash:
            return None
        importance = pd.DataFrame(artifact.get("feature_importance", []))
        return {
            "artifact": artifact,
            "metrics": artifact["metrics"],
            "feature_importance": importance,
            "probabilities_by_model": artifact.get("test_probabilities", {}),
        }
    except Exception:
        return None


def reset_dashboard_filters() -> None:
    for key in ["filter_department", "filter_jobrole", "filter_gender"]:
        st.session_state.pop(key, None)


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()
    with st.sidebar.expander("Dashboard filters", expanded=True):
        if "Department" in filtered.columns:
            values = sorted(filtered["Department"].dropna().astype(str).unique().tolist())
            chosen = st.multiselect("Department", values, default=values, key="filter_department")
            filtered = filtered[filtered["Department"].astype(str).isin(chosen)]
        if "JobRole" in filtered.columns:
            values = sorted(filtered["JobRole"].dropna().astype(str).unique().tolist())
            chosen = st.multiselect("Job role", values, default=values, key="filter_jobrole")
            filtered = filtered[filtered["JobRole"].astype(str).isin(chosen)]
        if "Gender" in filtered.columns:
            values = sorted(filtered["Gender"].dropna().astype(str).unique().tolist())
            chosen = st.multiselect("Gender", values, default=values, key="filter_gender")
            filtered = filtered[filtered["Gender"].astype(str).isin(chosen)]
        st.button("Reset filters", use_container_width=True, on_click=reset_dashboard_filters)
    return filtered


def kpi_row(df: pd.DataFrame, target: str) -> None:
    flags = attrition_flag(df[target])
    total = len(df)
    left = int(flags.sum())
    rate = left / total * 100 if total else 0.0
    avg_tenure = float(pd.to_numeric(df["YearsAtCompany"], errors="coerce").mean()) if "YearsAtCompany" in df else 0.0
    avg_income = float(pd.to_numeric(df["MonthlyIncome"], errors="coerce").median()) if "MonthlyIncome" in df else 0.0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employee records", f"{total:,}", help="Records currently included by the dashboard filters.")
    c2.metric("Attrition cases", f"{left:,}", help="Records with Attrition = Yes.")
    c3.metric("Attrition rate", f"{rate:.1f}%", help="Share of filtered employee records labelled Yes.")
    c4.metric("Median monthly income", money(avg_income) if pd.notna(avg_income) and avg_income else "—", help="Median income of filtered records in the dataset's currency units.")


def show_overview(df: pd.DataFrame, target: str, filename: str, total_rows: int) -> None:
    page_intro("Executive workspace", "Workforce overview", "A decision-support snapshot of employee attrition, workforce mix and tenure patterns.")
    kpi_row(df, target)
    if df.empty:
        st.warning("No employee rows match the current filters. Adjust the filters in the sidebar.")
        return

    flags = attrition_flag(df[target])
    left, right = st.columns([0.92, 1.35], gap="large")
    with left:
        st.markdown('<div class="panel-title">Attrition distribution</div><div class="panel-note">Employee records by current attrition label</div>', unsafe_allow_html=True)
        counts = pd.DataFrame({"Status": ["Stayed", "Left"], "Employees": [int((~flags).sum()), int(flags.sum())]})
        fig = px.pie(counts, names="Status", values="Employees", hole=0.70, color="Status", color_discrete_map={"Stayed": "#2e7771", "Left": "#dfa64e"})
        fig.update_traces(textposition="outside", textinfo="percent+label", marker=dict(line=dict(color="#ffffff", width=3)))
        fig.add_annotation(text=f"{len(df):,}<br><span style='font-size:10px;color:#77898a'>records</span>", x=0.5, y=0.5, showarrow=False, font=dict(size=22, color="#183b3d"))
        st.plotly_chart(plotly_style(fig, 320), use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown('<div class="panel-title">Attrition rate by department</div><div class="panel-note">Percentage of employees labelled as left in each department</div>', unsafe_allow_html=True)
        if "Department" in df.columns:
            dept = df.assign(_left=flags.astype(int)).groupby("Department", as_index=False).agg(employees=(target, "size"), attrition_rate=("_left", "mean"))
            dept["attrition_rate"] *= 100
            fig = px.bar(dept.sort_values("attrition_rate"), x="attrition_rate", y="Department", orientation="h", text=dept.sort_values("attrition_rate")["attrition_rate"].map(lambda x: f"{x:.1f}%"), color="attrition_rate", color_continuous_scale=["#b9d8cf", "#2d7770"], hover_data={"employees": True, "attrition_rate": ":.1f"})
            fig.update_layout(coloraxis_showscale=False, xaxis_title="Attrition rate (%)", yaxis_title="")
            st.plotly_chart(plotly_style(fig, 320), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Department field is not available in this dataset.")

    st.markdown("### Workforce signals")
    col_a, col_b, col_c = st.columns(3)
    if "OverTime" in df.columns:
        overtime = df.assign(_left=flags.astype(int)).groupby("OverTime", as_index=False).agg(employees=(target, "size"), attrition_rate=("_left", "mean"))
        overtime["attrition_rate"] *= 100
        with col_a:
            fig = px.bar(overtime, x="OverTime", y="attrition_rate", color="OverTime", text=overtime["attrition_rate"].map(lambda x: f"{x:.1f}%"), color_discrete_sequence=["#6caaa0", "#d6a04d"])
            fig.update_layout(showlegend=False, xaxis_title="Overtime", yaxis_title="Attrition rate (%)")
            st.plotly_chart(plotly_style(fig, 265), use_container_width=True, config={"displayModeBar": False})
            st.caption("Attrition rate by overtime category")
    if "YearsAtCompany" in df.columns:
        tenure = df.assign(_left=flags.astype(int), tenure_band=pd.cut(pd.to_numeric(df["YearsAtCompany"], errors="coerce"), bins=[-1, 1, 3, 5, 10, 100], labels=["0–1", "2–3", "4–5", "6–10", "10+"]))
        trend = tenure.groupby("tenure_band", observed=False, as_index=False).agg(employees=(target, "size"), attrition_rate=("_left", "mean"))
        trend["attrition_rate"] *= 100
        with col_b:
            fig = px.line(trend, x="tenure_band", y="attrition_rate", markers=True, text=trend["attrition_rate"].map(lambda x: f"{x:.1f}%"))
            fig.update_traces(line=dict(color="#2b7770", width=3), marker=dict(size=8), textposition="top center")
            fig.update_layout(xaxis_title="Years at company", yaxis_title="Attrition rate (%)")
            st.plotly_chart(plotly_style(fig, 265), use_container_width=True, config={"displayModeBar": False})
            st.caption("Attrition rate across tenure bands")
    if "JobSatisfaction" in df.columns:
        satisfaction = df.assign(_left=flags.astype(int)).groupby("JobSatisfaction", as_index=False).agg(employees=(target, "size"), attrition_rate=("_left", "mean"))
        satisfaction["attrition_rate"] *= 100
        with col_c:
            fig = px.bar(satisfaction, x="JobSatisfaction", y="attrition_rate", text=satisfaction["attrition_rate"].map(lambda x: f"{x:.1f}%"), color_discrete_sequence=["#c18a43"])
            fig.update_layout(showlegend=False, xaxis_title="Job satisfaction score", yaxis_title="Attrition rate (%)")
            st.plotly_chart(plotly_style(fig, 265), use_container_width=True, config={"displayModeBar": False})
            st.caption("Attrition rate by satisfaction score")

    st.markdown("### Dataset status")
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f'<div class="insight-card"><div class="insight-label">Active dataset</div><div class="insight-value">{html.escape(filename)}</div><div class="insight-copy">{len(df):,} filtered of {total_rows:,} source records</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="notice">These charts describe patterns in the supplied educational dataset. They show associations, not proof that any single factor causes an employee to leave. Use the dashboard for learning and aggregate analysis only.</div>', unsafe_allow_html=True)


def show_workforce_analytics(df: pd.DataFrame, target: str) -> None:
    page_intro("People analytics", "Workforce analytics", "Explore how attrition labels vary across teams, roles, tenure and employee experience fields.")
    if df.empty:
        st.warning("No data matches the current sidebar filters.")
        return
    flags = attrition_flag(df[target])
    t1, t2, t3 = st.tabs(["Department & role", "Experience & satisfaction", "Record explorer"])
    with t1:
        c1, c2 = st.columns(2)
        if "JobRole" in df.columns:
            role_data = df.assign(_left=flags.astype(int)).groupby("JobRole", as_index=False).agg(employees=(target, "size"), attrition_rate=("_left", "mean"))
            role_data["attrition_rate"] *= 100
            with c1:
                fig = px.bar(role_data.sort_values("attrition_rate"), x="attrition_rate", y="JobRole", orientation="h", color="attrition_rate", color_continuous_scale=["#b9d8cf", "#2d7770"], hover_data={"employees": True})
                fig.update_layout(coloraxis_showscale=False, xaxis_title="Attrition rate (%)", yaxis_title="")
                st.plotly_chart(plotly_style(fig, 410), use_container_width=True, config={"displayModeBar": False})
        if "Department" in df.columns:
            dept = df.assign(_left=flags.astype(int)).groupby("Department", as_index=False).agg(stayed=("_left", lambda s: int((s == 0).sum())), left=("_left", "sum"))
            dept_long = dept.melt(id_vars="Department", var_name="Status", value_name="Employees")
            with c2:
                fig = px.bar(dept_long, x="Department", y="Employees", color="Status", barmode="stack", color_discrete_map={"stayed": "#75aaa0", "left": "#d9a14e"})
                fig.update_layout(xaxis_title="Department", yaxis_title="Employees", legend_title="")
                st.plotly_chart(plotly_style(fig, 410), use_container_width=True, config={"displayModeBar": False})
        st.caption("Use the sidebar filters to focus the analysis on selected departments, roles or gender groups.")
    with t2:
        c1, c2 = st.columns(2)
        if "YearsAtCompany" in df.columns:
            temp = df.assign(_left=flags.astype(int), tenure=pd.cut(pd.to_numeric(df["YearsAtCompany"], errors="coerce"), bins=[-1, 1, 3, 5, 10, 100], labels=["0–1 years", "2–3 years", "4–5 years", "6–10 years", "10+ years"]))
            chart = temp.groupby("tenure", observed=False, as_index=False).agg(employees=(target, "size"), attrition_rate=("_left", "mean"))
            chart["attrition_rate"] *= 100
            with c1:
                fig = px.bar(chart, x="tenure", y="attrition_rate", color="attrition_rate", text=chart["attrition_rate"].map(lambda x: f"{x:.1f}%"), color_continuous_scale=["#c9dfd8", "#26746c"])
                fig.update_layout(coloraxis_showscale=False, xaxis_title="Years at company", yaxis_title="Attrition rate (%)")
                st.plotly_chart(plotly_style(fig, 350), use_container_width=True, config={"displayModeBar": False})
        if "MonthlyIncome" in df.columns:
            income = df.assign(_left=flags.astype(int), income_band=pd.qcut(pd.to_numeric(df["MonthlyIncome"], errors="coerce"), q=5, duplicates="drop"))
            chart = income.groupby("income_band", observed=False, as_index=False).agg(employees=(target, "size"), attrition_rate=("_left", "mean"))
            chart["attrition_rate"] *= 100
            chart["income_band"] = chart["income_band"].astype(str)
            with c2:
                fig = px.line(chart, x="income_band", y="attrition_rate", markers=True)
                fig.update_traces(line=dict(color="#c18a43", width=3), marker=dict(size=9))
                fig.update_layout(xaxis_title="Monthly income quantile", yaxis_title="Attrition rate (%)")
                st.plotly_chart(plotly_style(fig, 350), use_container_width=True, config={"displayModeBar": False})
        st.caption("Quantile groups are calculated from the currently filtered records; interpret small groups cautiously.")
    with t3:
        st.markdown("**Search and inspect the filtered employee records**")
        visible_cols = [c for c in ["Age", "Department", "JobRole", "YearsAtCompany", "MonthlyIncome", "OverTime", "JobSatisfaction", target] if c in df.columns]
        if not visible_cols:
            visible_cols = df.columns.tolist()
        search = st.text_input("Search visible fields", placeholder="Type a department, role or value…")
        table = df[visible_cols].copy()
        if search.strip():
            mask = table.astype(str).apply(lambda col: col.str.contains(search.strip(), case=False, na=False)).any(axis=1)
            table = table[mask]
        st.dataframe(table, use_container_width=True, height=420, hide_index=True)
        st.download_button("Download filtered CSV", data=table.to_csv(index=False).encode("utf-8-sig"), file_name="hrpredict_filtered_employees.csv", mime="text/csv")


def render_confusion_matrix(matrix: list[list[int]]) -> go.Figure:
    fig = px.imshow(
        matrix,
        text_auto=True,
        x=["Predicted stayed", "Predicted left"],
        y=["Actual stayed", "Actual left"],
        color_continuous_scale=[[0, "#edf5f1"], [1, "#287271"]],
        aspect="auto",
    )
    fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
    return plotly_style(fig, 300)


def train_section(X: pd.DataFrame, y: pd.Series, file_hash: str) -> dict[str, Any] | None:
    page_intro("Machine learning", "AI model lab", "Train lightweight classifiers, compare holdout performance and interactively tune the probability threshold.")
    st.markdown('<div class="notice"><b>Training design:</b> all models use a stratified 75/25 train/test split. Data preprocessing is learned inside each training pipeline to reduce leakage. Model choice is based on holdout average precision, not accuracy alone.</div>', unsafe_allow_html=True)
    st.write("")
    top_a, top_b = st.columns([1.15, 1])
    with top_a:
        st.markdown("**Models included**")
        st.write("Logistic Regression · Random Forest · Hist Gradient Boosting")
    with top_b:
        st.markdown("**Training data**")
        st.write(f"{len(X):,} employees · {X.shape[1]} usable features · {int((y == 1).sum()):,} attrition cases")

    current = st.session_state.get("training_result")
    is_current = st.session_state.get("training_hash") == file_hash and current is not None
    if st.button("Train / retrain models", type="primary", use_container_width=True):
        with st.spinner("Training three CPU-friendly models and calculating feature importance…"):
            try:
                result = train_models(X, y, dataset_hash=file_hash)
                save_artifact(result["artifact"], MODEL_PATH)
                st.session_state["training_result"] = result
                st.session_state["training_hash"] = file_hash
                st.session_state["decision_threshold"] = 0.50
                st.success("Training completed. The selected model and evaluation outputs were saved locally.")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                return None

    current = st.session_state.get("training_result")
    if current is None or st.session_state.get("training_hash") != file_hash:
        st.info("Train the models to unlock the comparison, threshold tuning and prediction workspace.")
        return None

    metrics = current["metrics"]
    artifact = current["artifact"]
    selected_name = metrics["selected_model"]
    probabilities = current.get("probabilities_by_model", artifact.get("test_probabilities", {}))
    y_test = artifact.get("test_target", [])
    st.markdown("---")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown('<div class="panel-title">Selected model</div>', unsafe_allow_html=True)
        st.markdown(f"### {selected_name}")
        st.markdown('<span class="status-pill">Best holdout average precision</span>', unsafe_allow_html=True)
        st.caption(f"Trained on {metrics['train_rows']:,} rows · Evaluated on {metrics['test_rows']:,} held-out rows · Seed 42")
    with right:
        st.markdown('<div class="panel-title">Decision threshold</div><div class="panel-note">Move the threshold to explore the precision–recall trade-off for the selected model.</div>', unsafe_allow_html=True)
        threshold = st.slider("Probability threshold", min_value=0.05, max_value=0.95, value=float(st.session_state.get("decision_threshold", 0.5)), step=0.01, key="decision_threshold", label_visibility="collapsed")

    selected_probs = np_array(probabilities.get(selected_name, []))
    if len(y_test) and len(selected_probs):
        chosen = metrics_at_threshold(y_test, selected_probs, threshold)
        metric_cols = st.columns(5)
        for col, label, key in zip(metric_cols, ["Accuracy", "Precision", "Recall", "F1 score", "ROC-AUC"], ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(label, f"{chosen[key]:.3f}")
        c1, c2 = st.columns([0.9, 1.1])
        with c1:
            st.markdown("**Confusion matrix at selected threshold**")
            st.plotly_chart(render_confusion_matrix(chosen["confusion_matrix"]), use_container_width=True, config={"displayModeBar": False})
        with c2:
            comparison_rows = []
            for name, values in metrics["models"].items():
                comparison_rows.append({"Model": name, "Average precision": values["average_precision"], "ROC-AUC": values["roc_auc"], "Precision @ 0.50": values["precision"], "Recall @ 0.50": values["recall"], "F1 @ 0.50": values["f1"]})
            comparison = pd.DataFrame(comparison_rows).sort_values("Average precision", ascending=False)
            st.markdown("**Model comparison · default threshold 0.50**")
            st.dataframe(comparison.style.format({c: "{:.3f}" for c in comparison.columns if c != "Model"}), use_container_width=True, hide_index=True)
            st.download_button("Download model comparison", data=comparison.to_csv(index=False).encode("utf-8-sig"), file_name="hrpredict_model_comparison.csv", mime="text/csv")
        st.caption("Changing the threshold changes the predicted class, precision, recall, F1 and confusion matrix. ROC-AUC and average precision measure ranking quality and do not change with this threshold.")

        st.markdown("### Ranking performance curves")
        curve_left, curve_right = st.columns(2)
        with curve_left:
            roc_fig = go.Figure()
            for name, probs in probabilities.items():
                fpr, tpr, _ = roc_curve(y_test, probs)
                roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=name))
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline", line=dict(dash="dash", color="#9aa8a7")))
            roc_fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", title="ROC curve")
            st.plotly_chart(plotly_style(roc_fig, 330), use_container_width=True, config={"displayModeBar": False})
        with curve_right:
            pr_fig = go.Figure()
            for name, probs in probabilities.items():
                precision_curve, recall_curve, _ = precision_recall_curve(y_test, probs)
                pr_fig.add_trace(go.Scatter(x=recall_curve, y=precision_curve, mode="lines", name=name))
            pr_fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", title="Precision–recall curve")
            st.plotly_chart(plotly_style(pr_fig, 330), use_container_width=True, config={"displayModeBar": False})
    else:
        st.warning("Saved model results do not contain holdout probabilities. Retrain this dataset to refresh the evaluation report.")
    return current


def np_array(values: Any):
    # Small helper keeps NumPy import out of the app's page-rendering layer.
    import numpy as np
    return np.asarray(values, dtype=float)


def profile_widget(col_name: str, series: pd.Series) -> Any:
    safe_key = "profile_" + "_".join(part for part in str(col_name).lower().split() if part)
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return st.text_input(col_name, value="")
        minimum, maximum = float(numeric.min()), float(numeric.max())
        median = float(numeric.median())
        integer_values = sorted(numeric.astype(int).unique().tolist()) if (numeric % 1 == 0).all() else []
        if len(integer_values) <= 10 and len(integer_values) > 1:
            return st.selectbox(col_name, integer_values, index=integer_values.index(int(round(median))) if int(round(median)) in integer_values else 0, key=safe_key)
        if minimum == maximum:
            return st.number_input(col_name, value=minimum, key=safe_key)
        default = min(max(median, minimum), maximum)
        if (numeric % 1 == 0).all():
            return st.number_input(col_name, min_value=int(minimum), max_value=int(maximum), value=int(round(default)), step=1, key=safe_key)
        return st.number_input(col_name, min_value=minimum, max_value=maximum, value=default, step=0.1, key=safe_key)

    choices = sorted(series.dropna().astype(str).unique().tolist())
    if not choices:
        choices = ["Unknown"]
    counts = series.astype(str).value_counts()
    default = str(counts.index[0]) if not counts.empty else choices[0]
    return st.selectbox(col_name, choices, index=choices.index(default) if default in choices else 0, key=safe_key)


def show_prediction(artifact: dict[str, Any], X: pd.DataFrame, global_threshold: float) -> None:
    page_intro("Prediction workspace", "Employee profile simulator", "Test how a hypothetical employee profile flows through the trained model. This is an educational demonstration, not an employment decision tool.")
    features = artifact["feature_columns"]
    groups = {
        "Role & organization": ["Department", "JobRole", "JobLevel", "BusinessTravel", "EducationField", "Gender", "MaritalStatus", "OverTime"],
        "Experience & mobility": ["Age", "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "NumCompaniesWorked", "DistanceFromHome"],
        "Compensation & growth": ["MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate", "PercentSalaryHike", "StockOptionLevel", "PerformanceRating"],
        "Engagement & experience": ["Education", "EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction", "RelationshipSatisfaction", "TrainingTimesLastYear", "WorkLifeBalance"],
    }
    grouped = {title: [c for c in columns if c in features] for title, columns in groups.items()}
    assigned = {column for values in grouped.values() for column in values}
    remaining = [c for c in features if c not in assigned]
    if remaining:
        grouped["Additional fields"] = remaining

    with st.form("profile_simulator_form"):
        st.markdown("**Build a hypothetical profile**")
        st.caption("Fields start with typical values from the dataset. Change the values and submit to run the model.")
        profile: dict[str, Any] = {}
        for group_name, columns in grouped.items():
            if not columns:
                continue
            st.markdown(f"**{group_name}**")
            grid = st.columns(3)
            for idx, column in enumerate(columns):
                with grid[idx % 3]:
                    profile[column] = profile_widget(column, X[column])
        submitted = st.form_submit_button("Run attrition prediction", type="primary", use_container_width=True)

    if submitted:
        try:
            row = pd.DataFrame([profile], columns=features)
            probability, _ = predict_employee(artifact, row)
            predicted = "Yes" if probability >= global_threshold else "No"
            level = "High" if probability >= 0.70 else "Moderate" if probability >= 0.35 else "Lower"
            color = {"High": "#b54735", "Moderate": "#bd8a3c", "Lower": "#28756c"}[level]
            st.markdown("---")
            st.markdown("### Prediction result")
            res1, res2 = st.columns([1, 1.2])
            with res1:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%", "font": {"size": 34, "color": "#173f40"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickfont": {"color": "#738487"}},
                        "bar": {"color": color, "thickness": 0.25},
                        "bgcolor": "#f0f4f2",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 35], "color": "#e4f1ec"},
                            {"range": [35, 70], "color": "#f7efdF"},
                            {"range": [70, 100], "color": "#f5e7e3"},
                        ],
                    },
                ))
                fig.update_layout(height=245, margin=dict(l=15, r=15, t=25, b=0), paper_bgcolor="rgba(255,255,255,0)")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            with res2:
                st.markdown(f'<div class="prediction-wrap"><div class="small-muted">Illustrative probability band</div><div class="prediction-score" style="color:{color}">{level} attention</div><p style="color:#65797c;font-size:13px;margin-top:5px">Model class at threshold {global_threshold:.2f}: <b>{predicted}</b></p><div class="notice">A probability is not certainty. The lower / moderate / high labels are illustrative display bands, not validated HR thresholds.</div></div>', unsafe_allow_html=True)
                prompts = []
                lookup = {str(k).casefold(): v for k, v in profile.items()}
                if str(lookup.get("overtime", "")).casefold() == "yes":
                    prompts.append("Review overtime patterns and workload distribution with the team.")
                for key, label in [("jobsatisfaction", "job satisfaction"), ("environmentsatisfaction", "work environment"), ("relationshipsatisfaction", "workplace relationships"), ("jobinvolvement", "job involvement")]:
                    try:
                        if float(lookup.get(key, 5)) <= 2:
                            prompts.append(f"Consider a supportive check-in about {label}.")
                    except (TypeError, ValueError):
                        pass
                try:
                    if float(lookup.get("yearsatcompany", 99)) <= 1:
                        prompts.append("Review onboarding, mentoring and role clarity for a newer employee.")
                except (TypeError, ValueError):
                    pass
                if prompts:
                    st.markdown("**Possible review prompts**")
                    for item in prompts:
                        st.write(f"• {item}")
                else:
                    st.markdown("**Possible review prompts**")
                    st.write("No rule-based review prompts were triggered. Interpret the model output alongside context and a respectful conversation.")
            export = row.copy()
            export["PredictedProbability"] = probability
            export["PredictedClassAtThreshold"] = predicted
            export["IllustrativeBand"] = level
            st.download_button("Download this hypothetical prediction", data=export.to_csv(index=False).encode("utf-8-sig"), file_name="hrpredict_hypothetical_prediction.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")


def show_model_insights(result: dict[str, Any]) -> None:
    page_intro("Model transparency", "Model explainability", "Review which fields were most useful to the selected model on its holdout data.")
    importance = result.get("feature_importance", pd.DataFrame())
    if importance.empty:
        st.info("Feature importance will appear after model training.")
        return
    top = importance.head(14).sort_values("importance", ascending=True)
    highest = importance.iloc[0]
    c1, c2 = st.columns([1.6, 1])
    with c1:
        fig = px.bar(top, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale=["#c6ded6", "#246f68"], hover_data={"importance": ":.4f"})
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Mean decrease in average precision when shuffled", yaxis_title="")
        st.plotly_chart(plotly_style(fig, 470), use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown('<div class="panel-title">Top predictive field</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="insight-card"><div class="insight-label">Highest permutation importance</div><div class="insight-value">{highest["feature"]}</div><div class="insight-copy">Importance: {float(highest["importance"]):.4f}</div></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="notice">Permutation importance measures how much holdout model performance changes when a field is shuffled. It is a global model diagnostic, not an explanation of one employee’s prediction and not proof of causation.</div>', unsafe_allow_html=True)
    st.markdown("**Full feature importance table**")
    st.dataframe(importance, use_container_width=True, hide_index=True)
    st.download_button("Download feature importance", data=importance.to_csv(index=False).encode("utf-8-sig"), file_name="hrpredict_feature_importance.csv", mime="text/csv")


def show_data_quality(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, info: dict[str, Any]) -> None:
    page_intro("Data management", "Data quality & guide", "Validate the source data, understand preparation decisions and export the model-ready dataset.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source rows", f"{info['original_rows']:,}")
    c2.metric("Rows used", f"{info['rows_used']:,}")
    c3.metric("Duplicates removed", f"{info['duplicate_rows_removed']:,}")
    c4.metric("Usable model features", f"{info['feature_count']:,}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Preparation summary**")
        st.json(info)
    with right:
        quality = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Data type": df.dtypes.astype(str).values,
            "Missing values": df.isna().sum().values,
            "Unique values": df.nunique(dropna=True).values,
        })
        st.markdown("**Column quality report**")
        st.dataframe(quality, use_container_width=True, height=430, hide_index=True)
    prepared = X.copy()
    prepared[info["target_column"]] = y.map({0: "No", 1: "Yes"}).values
    st.download_button("Download cleaned, model-ready dataset", data=prepared.to_csv(index=False).encode("utf-8-sig"), file_name="hrpredict_cleaned_dataset.csv", mime="text/csv")
    st.markdown('<div class="notice"><b>Responsible-use note:</b> the commonly used IBM HR dataset is fictional / educational. Model predictions and associations must not be used to hire, fire, promote, discipline or otherwise make decisions about real individuals.</div>', unsafe_allow_html=True)


def select_page(page_name: str) -> None:
    """Remember the requested page when a sidebar navigation button is clicked."""
    st.session_state["active_page"] = page_name


def main() -> None:
    with st.sidebar:
        st.button(
            "HRPredict AI",
            key="brand_home",
            help="Return to the Executive Overview",
            type="secondary",
            use_container_width=True,
            on_click=select_page,
            args=("Executive Overview",),
        )
        st.markdown('<div class="brand-sub">WORKFORCE INTELLIGENCE</div>', unsafe_allow_html=True)
    raw_df, file_hash, filename = load_data_from_ui()
    if raw_df is None or file_hash is None:
        st.markdown('<div class="hero"><div class="hero-kicker">HR intelligence platform</div><h1>Understand workforce patterns.<br>Explore attrition with AI.</h1><p>Upload an employee CSV with an Attrition column to open the analytics workspace.</p></div>', unsafe_allow_html=True)
        st.warning("No compatible employee dataset is loaded. The project ZIP normally includes the IBM HR Analytics sample in data/raw/.")
        st.stop()

    try:
        X, y, info = prepare_dataset(raw_df)
    except Exception as exc:
        st.error(f"Dataset validation failed: {exc}")
        st.stop()

    if st.session_state.get("active_file_hash") != file_hash:
        for key in ["training_result", "training_hash"]:
            st.session_state.pop(key, None)
        st.session_state["active_file_hash"] = file_hash
        st.session_state["decision_threshold"] = 0.50
        saved = load_matching_saved_result(file_hash)
        if saved is not None:
            st.session_state["training_result"] = saved
            st.session_state["training_hash"] = file_hash

    nav_items = [
        ("Executive Overview", "dashboard", "executive"),
        ("Workforce Analytics", "groups", "workforce"),
        ("AI Model Lab", "model_training", "model_lab"),
        ("Prediction Studio", "person_search", "prediction"),
        ("Model Explainability", "insights", "explainability"),
        ("Data Quality & Guide", "fact_check", "data_quality"),
    ]
    if st.session_state.get("active_page") not in [item[0] for item in nav_items]:
        st.session_state["active_page"] = nav_items[0][0]
    with st.sidebar:
        st.markdown(
            "<div class='sidebar-section-label'><span>WORKSPACE</span><span>6 MODULES</span></div>",
            unsafe_allow_html=True,
        )
        for page_name, icon, key in nav_items:
            is_active = st.session_state.get("active_page") == page_name
            st.button(
                page_name,
                icon=f":material/{icon}:",
                key=f"nav_{key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                on_click=select_page,
                args=(page_name,),
            )
        page = st.session_state.get("active_page", nav_items[0][0])
        st.markdown("---")
        st.markdown(
            "<div class='sidebar-section-label'><span>DATA CONNECTION</span><span>LOCAL</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(f'<span class="status-pill">● Dataset loaded</span>', unsafe_allow_html=True)
        st.caption(f"{filename}\n\n{len(raw_df):,} rows · {raw_df.shape[1]} columns")
        st.caption("Local processing · No external AI API")

    df_view = apply_sidebar_filters(raw_df) if page in ["Executive Overview", "Workforce Analytics"] else raw_df

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">People analytics · Machine learning</div>
            <h1>HRPredict AI</h1>
            <p>Explore workforce patterns, compare predictive models and test hypothetical employee profiles in one interactive workspace.</p>
            <div class="hero-meta">
                <span class="hero-chip">{len(raw_df):,} source records</span>
                <span class="hero-chip">{X.shape[1]} model features</span>
                <span class="hero-chip">CPU-friendly models</span>
                <span class="hero-chip">Dataset: {html.escape(filename)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    training_result = st.session_state.get("training_result")
    model_is_ready = training_result is not None and st.session_state.get("training_hash") == file_hash
    global_threshold = float(st.session_state.get("decision_threshold", 0.50))

    if page == "Executive Overview":
        show_overview(df_view, info["target_column"], filename, len(raw_df))
    elif page == "Workforce Analytics":
        show_workforce_analytics(df_view, info["target_column"])
    elif page == "AI Model Lab":
        train_section(X, y, file_hash)
    elif page == "Prediction Studio":
        if not model_is_ready:
            st.warning("Train the models in AI Model Lab first. The prediction simulator becomes available after training.")
            st.info("The full dataset is used for model training. Sidebar chart filters do not alter the training data.")
        else:
            show_prediction(training_result["artifact"], X, global_threshold)
    elif page == "Model Explainability":
        if not model_is_ready:
            st.warning("Train the models in AI Model Lab first to calculate feature importance.")
        else:
            show_model_insights(training_result)
    elif page == "Data Quality & Guide":
        show_data_quality(raw_df, X, y, info)

    st.markdown("---")
    st.caption("HRPredict AI · Academic decision-support prototype · Local dataset processing · Not for individual employment decisions")


if __name__ == "__main__":
    main()

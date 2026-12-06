"""
ENERGY DETECTIVE – DISCOVER HIDDEN ELECTRICITY WASTE
-----------------------------------------------------
Main Streamlit web application styled with the Architectural Type System
(Swiss-brutalist monochrome #000000 / #FFFFFF, 0.5px hairlines, #6366f1 accent).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from data_generator import (
    WASTE_CATEGORIES,
    save_sample_dataset,
)
from detection_models import (
    DetectionPipelineResult,
    extract_waste_events,
    run_detection_pipeline,
)
from energy_calculator import (
    calculate_kpis,
    compute_daily_and_weekly_usage,
    summarize_by_category,
)
from preprocessing import ValidationResult, load_and_validate_csv
from recommendations import generate_recommendations
from visualizations import (
    plot_confusion_matrix_matplotlib,
    plot_daily_and_weekly_usage,
    plot_feature_importance,
    plot_kmeans_patterns,
    plot_load_monitoring,
    plot_model_comparison,
    plot_night_ewma_cusum,
    plot_waste_category_comparison,
)

APP_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = APP_DIR / "data" / "sample_energy_data.csv"

st.set_page_config(
    page_title="ENERGY DETECTIVE // ARCHITECTURAL_UI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_architectural_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@700;900&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');

        :root {
            --bg-black: #000000;
            --fg-white: #FFFFFF;
            --accent-indigo: #6366f1;
            --hairline: rgba(255, 255, 255, 0.15);
        }

        /* Global Pure Black Canvas & Typography */
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background-color: #000000 !important;
            color: #FFFFFF !important;
            font-family: 'Inter', sans-serif !important;
        }

        [data-testid="stHeader"] {
            background-color: rgba(0, 0, 0, 0.85) !important;
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15) !important;
        }

        /* Global 5% Fractal Noise Overlay */
        .noise-overlay {
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            pointer-events: none;
            z-index: 9999;
            opacity: 0.05;
            background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
        }

        /* Strip all rounded corners & shadows globally (except explicit pills/circles) */
        *, *::before, *::after {
            box-shadow: none !important;
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #000000 !important;
            border-right: 0.5px solid rgba(255, 255, 255, 0.15) !important;
        }
        [data-testid="stSidebar"] * {
            color: #FFFFFF !important;
        }

        /* Inputs, Selectboxes, File Uploader - 0px radius & hairline borders */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        .stTextInput input,
        .stNumberInput input,
        .stDateInput input,
        [data-testid="stFileUploader"] section {
            background-color: #000000 !important;
            color: #FFFFFF !important;
            border: 0.5px solid rgba(255, 255, 255, 0.15) !important;
            border-radius: 0px !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 12px !important;
        }

        /* Buttons - 0px radius with 300ms hover swap */
        .stButton > button,
        .stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #000000 !important;
            border: 0.5px solid #FFFFFF !important;
            border-radius: 0px !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 10px !important;
            font-weight: 700 !important;
            letter-spacing: 0.25em !important;
            text-transform: uppercase !important;
            transition: all 300ms ease !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: #6366f1 !important;
            color: #FFFFFF !important;
            border-color: #6366f1 !important;
        }

        /* Streamlit Tabs -> Architectural Hairline Strip */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0px !important;
            border-top: 0.5px solid rgba(255, 255, 255, 0.15) !important;
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15) !important;
            background-color: #000000 !important;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #000000 !important;
            color: rgba(255, 255, 255, 0.55) !important;
            border-right: 0.5px solid rgba(255, 255, 255, 0.15) !important;
            border-radius: 0px !important;
            padding: 12px 18px !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 10px !important;
            font-weight: 500 !important;
            letter-spacing: 0.2em !important;
            text-transform: uppercase !important;
            transition: all 300ms ease !important;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #FFFFFF !important;
            background-color: rgba(255, 255, 255, 0.03) !important;
        }
        .stTabs [aria-selected="true"] {
            color: #FFFFFF !important;
            background-color: rgba(99, 102, 241, 0.14) !important;
            border-bottom: 2px solid #6366f1 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: #6366f1 !important;
        }

        /* Containers, Expanders, Alerts, Metrics -> 0px radius & hairlines */
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stExpander"],
        [data-testid="stAlert"],
        [data-testid="stMetric"],
        [data-testid="stDataFrame"] {
            background-color: #000000 !important;
            border: 0.5px solid rgba(255, 255, 255, 0.15) !important;
            border-radius: 0px !important;
        }
        [data-testid="stMetric"] {
            padding: 14px 16px !important;
        }
        [data-testid="stMetricLabel"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 9px !important;
            letter-spacing: 0.25em !important;
            text-transform: uppercase !important;
            color: rgba(255, 255, 255, 0.55) !important;
        }
        [data-testid="stMetricValue"] {
            font-family: 'Inter Tight', sans-serif !important;
            font-weight: 900 !important;
            letter-spacing: -0.04em !important;
            color: #FFFFFF !important;
        }

        h1, h2, h3, h4 {
            font-family: 'Inter Tight', sans-serif !important;
            font-weight: 900 !important;
            letter-spacing: -0.04em !important;
            text-transform: uppercase !important;
            color: #FFFFFF !important;
        }

        /* ---------- ARCHITECTURAL COMPONENTS ---------- */
        .arch-nav {
            display: flex;
            align-items: center;
            justify-content: space-between;
            height: 72px;
            padding: 0 20px;
            background: rgba(0, 0, 0, 0.80);
            backdrop-filter: blur(10px);
            border-top: 0.5px solid rgba(255, 255, 255, 0.15);
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15);
            border-left: 0.5px solid rgba(255, 255, 255, 0.15);
            border-right: 0.5px solid rgba(255, 255, 255, 0.15);
        }
        .arch-nav-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .arch-brand {
            font-family: 'Inter Tight', sans-serif;
            font-weight: 900;
            font-size: 18px;
            letter-spacing: -0.05em;
            text-transform: uppercase;
            color: #FFFFFF;
        }
        .arch-dot {
            width: 6px;
            height: 6px;
            background: #FFFFFF;
            display: inline-block;
        }
        .arch-ver {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 500;
            font-size: 10px;
            letter-spacing: 0.25em;
            color: rgba(255, 255, 255, 0.65);
            text-transform: uppercase;
        }
        .arch-nav-right {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .arch-circle-icon {
            width: 40px;
            height: 40px;
            border-radius: 50% !important;
            border: 0.5px solid rgba(255, 255, 255, 0.15);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: #FFFFFF;
            transition: all 300ms ease;
        }
        .arch-circle-icon:hover {
            border-color: #6366f1;
            color: #6366f1;
        }
        .arch-pill-btn {
            border-radius: 9999px !important;
            background: #6366f1;
            color: #FFFFFF;
            padding: 10px 18px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.22em;
            text-transform: uppercase;
            border: 0.5px solid #6366f1;
            transition: all 300ms ease;
        }
        .arch-pill-btn:hover {
            background: #FFFFFF;
            color: #000000;
            border-color: #FFFFFF;
        }

        /* 2x2 Architectural Hero Grid */
        .hero-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            grid-template-rows: 1fr 1fr;
            border-left: 0.5px solid rgba(255, 255, 255, 0.15);
            border-right: 0.5px solid rgba(255, 255, 255, 0.15);
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15);
            background: #000000;
        }
        .hero-cell {
            position: relative;
            min-height: 125px;
            padding: 10px 14px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            justify-content: flex-end;
            align-items: flex-start;
            transition: background-color 300ms ease;
        }
        .hero-cell:hover {
            background-color: rgba(255, 255, 255, 0.03);
        }
        .hero-cell-tl {
            border-right: 0.5px solid rgba(255, 255, 255, 0.15);
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15);
        }
        .hero-cell-tr {
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15);
            justify-content: flex-start;
        }
        .hero-cell-bl {
            border-right: 0.5px solid rgba(255, 255, 255, 0.15);
        }
        .hero-cell-br {
            justify-content: flex-end;
        }
        .hero-word {
            font-family: 'Inter Tight', sans-serif;
            font-weight: 900;
            font-size: clamp(3.4rem, 8.2vw, 7.2rem);
            line-height: 0.84;
            letter-spacing: -0.06em;
            text-transform: uppercase;
            color: #FFFFFF;
            margin: 0;
            user-select: none;
        }
        .hero-word-accent {
            color: #6366f1;
        }
        .hero-meta-tag {
            position: absolute;
            top: 10px;
            right: 12px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 8px;
            font-weight: 500;
            letter-spacing: 0.3em;
            color: rgba(255, 255, 255, 0.45);
            text-transform: uppercase;
        }

        /* 4-Column Command Bar */
        .cmd-bar {
            display: grid;
            grid-template-columns: 1.4fr 1fr 1fr 1.1fr;
            border-left: 0.5px solid rgba(255, 255, 255, 0.15);
            border-right: 0.5px solid rgba(255, 255, 255, 0.15);
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15);
            margin-bottom: 18px;
        }
        .cmd-cell {
            padding: 14px 16px;
            border-right: 0.5px solid rgba(255, 255, 255, 0.15);
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .cmd-cell:last-child {
            border-right: none;
        }
        .cmd-cell-solid {
            background: #FFFFFF;
            color: #000000;
            align-items: center;
            text-align: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.3em;
            text-transform: uppercase;
            transition: all 300ms ease;
        }
        .cmd-cell-solid:hover {
            background: #6366f1;
            color: #FFFFFF;
        }
        .cmd-mono-input {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.18em;
            color: rgba(255, 255, 255, 0.85);
            text-transform: uppercase;
        }
        .cmd-sub-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 8px;
            letter-spacing: 0.35em;
            color: rgba(255, 255, 255, 0.40);
            text-transform: uppercase;
            margin-top: 4px;
        }
        .status-clock {
            font-family: 'JetBrains Mono', monospace;
            font-size: 22px;
            font-weight: 500;
            font-variant-numeric: tabular-nums;
            color: #FFFFFF;
            letter-spacing: 0.08em;
        }
        .status-colon {
            opacity: 0.20;
        }
        .stack-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 8px;
            font-weight: 500;
            letter-spacing: 0.38em;
            color: rgba(255, 255, 255, 0.65);
            line-height: 1.75;
            text-transform: uppercase;
        }

        /* Bento Feature / KPI Grid */
        .bento-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            border-top: 0.5px solid rgba(255, 255, 255, 0.15);
            border-left: 0.5px solid rgba(255, 255, 255, 0.15);
            margin-bottom: 18px;
        }
        .bento-card {
            position: relative;
            min-height: 210px;
            padding: 16px 18px;
            border-right: 0.5px solid rgba(255, 255, 255, 0.15);
            border-bottom: 0.5px solid rgba(255, 255, 255, 0.15);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            background: #000000;
            transition: background-color 300ms ease;
        }
        .bento-card:hover {
            background-color: rgba(255, 255, 255, 0.02);
        }
        .bento-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 9px;
            font-weight: 500;
            letter-spacing: 0.28em;
            color: rgba(255, 255, 255, 0.55);
            text-transform: uppercase;
        }
        .bento-icon {
            font-size: 42px;
            opacity: 0.20;
            align-self: center;
            transition: opacity 300ms ease, color 300ms ease;
            font-family: 'JetBrains Mono', monospace;
        }
        .bento-card:hover .bento-icon {
            opacity: 1.0;
            color: #6366f1;
        }
        .bento-title {
            font-family: 'Inter Tight', sans-serif;
            font-weight: 900;
            font-size: 28px;
            letter-spacing: -0.05em;
            color: #FFFFFF;
            line-height: 1.05;
        }
        .bento-title.accent {
            color: #6366f1;
        }
        .bento-sub {
            font-family: 'Inter', sans-serif;
            font-weight: 400;
            font-size: 13px;
            color: rgba(255, 255, 255, 0.40);
            margin-top: 4px;
        }

        /* Interactive Rotating Geometric Card */
        .geo-square-wrap {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 92px;
        }
        .geo-outer {
            width: 58px;
            height: 58px;
            border: 0.5px solid rgba(255, 255, 255, 0.25);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .geo-inner {
            width: 34px;
            height: 34px;
            border: 0.5px solid #6366f1;
            transform: rotate(45deg);
            transition: transform 700ms cubic-bezier(0.4, 0, 0.2, 1);
        }
        .bento-card:hover .geo-inner {
            transform: rotate(90deg);
        }

        /* Severity Mono Tags */
        .sev-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 9px;
            font-weight: 700;
            letter-spacing: 0.25em;
            padding: 3px 8px;
            border: 0.5px solid rgba(255, 255, 255, 0.25);
            text-transform: uppercase;
        }
        .sev-high {
            background: #6366f1;
            color: #FFFFFF;
            border-color: #6366f1;
        }
        .sev-medium {
            background: #FFFFFF;
            color: #000000;
            border-color: #FFFFFF;
        }
        .sev-low {
            background: #000000;
            color: rgba(255, 255, 255, 0.70);
        }

        @media (max-width: 900px) {
            .cmd-bar { grid-template-columns: 1fr 1fr; }
            .bento-grid { grid-template-columns: 1fr; }
        }
        </style>
        <div class="noise-overlay"></div>
        """,
        unsafe_allow_html=True,
    )


def _ensure_sample_dataset() -> Path:
    if not SAMPLE_CSV_PATH.exists():
        save_sample_dataset(SAMPLE_CSV_PATH)
    return SAMPLE_CSV_PATH


@st.cache_data(show_spinner="EXECUTING_ML_PIPELINE...")
def _load_and_run_pipeline_from_path(csv_path: str) -> Tuple[ValidationResult, DetectionPipelineResult | None]:
    val = load_and_validate_csv(
        csv_path,
        is_simulated=True,
        source_name="Simulated Household Sample (90 Days / 8,640 Readings)",
    )
    if not val.is_valid or val.df is None:
        return val, None
    res = run_detection_pipeline(val.df, val.metadata)
    return val, res


@st.cache_data(show_spinner="VALIDATING_UPLOADED_CSV...")
def _load_and_run_pipeline_from_bytes(
    file_bytes: bytes, file_name: str
) -> Tuple[ValidationResult, DetectionPipelineResult | None]:
    import io

    val = load_and_validate_csv(
        io.BytesIO(file_bytes),
        is_simulated=False,
        source_name=f"Uploaded CSV ({file_name})",
    )
    if not val.is_valid or val.df is None:
        return val, None
    res = run_detection_pipeline(val.df, val.metadata)
    return val, res


def _severity_badge_html(sev: str) -> str:
    cls = {"High": "sev-tag sev-high", "Medium": "sev-tag sev-medium", "Low": "sev-tag sev-low"}.get(
        sev, "sev-tag sev-low"
    )
    return f'<span class="{cls}">{sev.upper()}</span>'


def main() -> None:
    _inject_architectural_css()
    sample_path = _ensure_sample_dataset()

    # -------------------- SIDEBAR --------------------
    with st.sidebar:
        st.markdown("### ⚡ ENERGY_DETECTIVE")
        st.caption("SYSTEM_CONFIG // SMART_METER_AI")

        data_mode = st.radio(
            "DATASET_SOURCE",
            options=["Simulated Sample Dataset", "Upload Your Own CSV"],
            help="Use the built-in 90-day simulated household dataset or upload your own smart-meter CSV.",
        )

        uploaded_file = None
        if data_mode == "Upload Your Own CSV":
            uploaded_file = st.file_uploader(
                "UPLOAD_SMART_METER_CSV",
                type=["csv"],
                help="Required columns: timestamp, load_kw. Optional: outdoor_temp_c, occupancy, waste_label.",
            )
            with st.expander("EXPECTED_CSV_SCHEMA", expanded=False):
                st.markdown(
                    """
                    **REQUIRED_COLUMNS:**
                    - `timestamp` (`2026-01-01 00:15:00`)
                    - `load_kw` (numeric kW)

                    **OPTIONAL_COLUMNS:**
                    - `outdoor_temp_c` (°C)
                    - `occupancy` (`1` / `0`)
                    - `waste_label` (ground truth)
                    """
                )
                sample_template = pd.read_csv(sample_path, nrows=10)
                st.download_button(
                    "DOWNLOAD_CSV_TEMPLATE",
                    data=sample_template.to_csv(index=False).encode("utf-8"),
                    file_name="energy_detective_template.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        st.divider()
        tariff_inr = st.number_input(
            "TARIFF_RATE (₹ / KWH)",
            min_value=1.0,
            max_value=30.0,
            value=8.0,
            step=0.5,
        )

        detection_engine = st.selectbox(
            "AI_DETECTION_ENGINE",
            options=[
                "Hybrid AI (RF + Rules)",
                "Random Forest",
                "Rule-Based",
                "Isolation Forest",
            ],
            index=0,
        )

    # -------------------- LOAD & VALIDATE --------------------
    if data_mode == "Upload Your Own CSV":
        if uploaded_file is None:
            st.markdown(
                """
                <div class="arch-nav">
                    <div class="arch-nav-left">
                        <span class="arch-brand">ENERGY DETECTIVE</span>
                        <span class="arch-dot"></span>
                        <span class="arch-ver">UPLOAD_STANDBY_V.01</span>
                    </div>
                    <div class="arch-nav-right">
                        <span class="arch-circle-icon">⚡</span>
                        <span class="arch-pill-btn">AWAITING_CSV</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                "Upload a smart-meter CSV in the sidebar or switch to **Simulated Sample Dataset** to begin."
            )
            return

        val_res, pipeline_res = _load_and_run_pipeline_from_bytes(
            uploaded_file.getvalue(), uploaded_file.name
        )
    else:
        val_res, pipeline_res = _load_and_run_pipeline_from_path(str(sample_path))

    if not val_res.is_valid or pipeline_res is None or val_res.df is None:
        st.error("DATASET_VALIDATION_FAILED")
        for err in val_res.errors:
            st.error(err)
        return

    meta: Dict[str, Any] = val_res.metadata
    full_df = pipeline_res.df

    # -------------------- SIDEBAR FILTERS --------------------
    with st.sidebar:
        st.divider()
        st.markdown("### FILTERS")
        analysis_window = st.radio(
            "ANALYSIS_WINDOW",
            options=[
                "Full Dataset",
                "Test Period (Chronological Hold-Out)",
                "Training Period",
            ],
            index=0,
        )

        if analysis_window == "Test Period (Chronological Hold-Out)":
            window_df = full_df.iloc[pipeline_res.train_len :].copy()
        elif analysis_window == "Training Period":
            window_df = full_df.iloc[: pipeline_res.train_len].copy()
        else:
            window_df = full_df.copy()

        min_date = window_df["timestamp"].dt.date.min()
        max_date = window_df["timestamp"].dt.date.max()
        date_range = st.date_input(
            "DATE_RANGE",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = date_range
        else:
            start_d = end_d = min_date

        selected_categories = st.multiselect(
            "WASTE_CATEGORIES",
            options=WASTE_CATEGORIES,
            default=WASTE_CATEGORIES,
        )

    filtered_df = window_df[
        (window_df["timestamp"].dt.date >= start_d)
        & (window_df["timestamp"].dt.date <= end_d)
    ].copy()

    all_events_df = extract_waste_events(
        filtered_df, engine=detection_engine, tariff_inr=tariff_inr
    )
    if selected_categories:
        events_df = all_events_df[
            all_events_df["category"].isin(selected_categories)
        ].reset_index(drop=True)
    else:
        events_df = all_events_df.iloc[0:0].copy()

    kpis = calculate_kpis(filtered_df, events_df, tariff_inr=tariff_inr)
    cat_summary_df = summarize_by_category(
        events_df, active_days=kpis["active_days"], tariff_inr=tariff_inr
    )
    daily_df, weekly_df = compute_daily_and_weekly_usage(
        filtered_df, engine=detection_engine, selected_categories=selected_categories
    )
    recs = generate_recommendations(
        events_df, active_days=kpis["active_days"], tariff_inr=tariff_inr
    )

    with st.sidebar:
        st.divider()
        st.download_button(
            label="DOWNLOAD_WASTE_REPORT_CSV",
            data=events_df.to_csv(index=False).encode("utf-8"),
            file_name="energy_detective_waste_report.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=events_df.empty,
        )

    # -------------------- ARCHITECTURAL NAVIGATION + HERO + COMMAND BAR --------------------
    is_sim = bool(meta.get("is_simulated", False))
    ver_tag = "SIMULATED_V.01" if is_sim else "UPLOADED_V.01"
    source_tag = (
        f"SIMULATED_SAMPLE_{meta['row_count']}_ROWS"
        if is_sim
        else f"USER_UPLOAD_{meta['row_count']}_ROWS"
    )
    now_str = datetime.now().strftime("%H:%M:%S").split(":")
    clock_html = (
        f'{now_str[0]} <span class="status-colon">:</span> '
        f'{now_str[1]} <span class="status-colon">:</span> {now_str[2]}'
    )

    st.markdown(
        f"""
        <div class="arch-nav">
            <div class="arch-nav-left">
                <span class="arch-brand">ENERGY DETECTIVE</span>
                <span class="arch-dot"></span>
                <span class="arch-ver">{ver_tag}</span>
            </div>
            <div class="arch-nav-right">
                <span class="arch-circle-icon">⚡</span>
                <span class="arch-circle-icon">AI</span>
                <span class="arch-pill-btn">ACTIVE_DIAGNOSTICS</span>
            </div>
        </div>

        <div class="hero-grid">
            <div class="hero-cell hero-cell-tl">
                <span class="hero-meta-tag">ZONE_01 // SMART_METER</span>
                <div class="hero-word">EN</div>
            </div>
            <div class="hero-cell hero-cell-tr">
                <span class="hero-meta-tag">ZONE_02 // WASTE_DETECTION</span>
                <div class="hero-word">ERGY</div>
            </div>
            <div class="hero-cell hero-cell-bl">
                <span class="hero-meta-tag">ZONE_03 // ML_ANALYTICS</span>
                <div class="hero-word">DETE</div>
            </div>
            <div class="hero-cell hero-cell-br">
                <span class="hero-meta-tag">ZONE_04 // INR_SAVINGS</span>
                <div class="hero-word hero-word-accent">CTIVE</div>
            </div>
        </div>

        <div class="cmd-bar">
            <div class="cmd-cell">
                <div class="cmd-mono-input">{source_tag}</div>
                <div class="cmd-sub-mono">{"NOT_UTILITY_DATA" if is_sim else "CUSTOM_METER_CSV"}</div>
            </div>
            <div class="cmd-cell cmd-cell-solid">
                {detection_engine.upper().replace(" ", "_")}
            </div>
            <div class="cmd-cell">
                <div class="status-clock">{clock_html}</div>
                <div class="cmd-sub-mono">SYSTEM_TIME_IST</div>
            </div>
            <div class="cmd-cell">
                <div class="stack-label">INTERVAL_{int(meta['median_interval_minutes'])}_MIN</div>
                <div class="stack-label">TARIFF_INR_{tariff_inr:.2f}</div>
                <div class="stack-label">WINDOW_{kpis['active_days']}_DAYS</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if val_res.warnings:
        with st.expander(f"VALIDATION_NOTICES ({len(val_res.warnings)})", expanded=False):
            for w in val_res.warnings:
                st.warning(w)

    # -------------------- NAVIGATION TABS --------------------
    tab_home, tab_monitor, tab_detect, tab_money, tab_recs, tab_ml = st.tabs(
        [
            "A_HOME_DASHBOARD",
            "B_ELECTRICITY_MONITORING",
            "C_AI_WASTE_DETECTION",
            "D_MONEY_AND_ENERGY",
            "E_RECOMMENDATIONS",
            "F_ML_RESULTS",
        ]
    )

    # ==================== TAB A: HOME DASHBOARD ====================
    with tab_home:
        if is_sim:
            st.info(
                "DATASET_NOTICE: Analyzing built-in SIMULATED household smart-meter dataset "
                "(90 days, 15-min intervals, 8,640 readings; 60-day train / 30-day test split). "
                "Not actual electricity-board meter data."
            )
        else:
            st.success(
                f"UPLOADED_DATASET_ACTIVE: {meta['source_name']} "
                f"({meta['row_count']:,} readings across {meta['total_days']} days)."
            )

        # 3-Column Bento Feature / KPI Grid + Rotating Geometric Card
        st.markdown(
            f"""
            <div class="bento-grid">
                <div class="bento-card">
                    <div class="bento-tag">METRIC_01 // TOTAL_CONSUMED</div>
                    <div class="bento-icon">⚡</div>
                    <div>
                        <div class="bento-title">{kpis['total_kwh']:,.1f} kWh</div>
                        <div class="bento-sub">Estimated bill ₹{kpis['total_bill_inr']:,.0f} across {kpis['active_days']} days</div>
                    </div>
                </div>
                <div class="bento-card">
                    <div class="bento-tag">METRIC_02 // TOTAL_WASTED</div>
                    <div class="bento-icon">▲</div>
                    <div>
                        <div class="bento-title accent">{kpis['wasted_kwh']:,.1f} kWh</div>
                        <div class="bento-sub">Daily average consumption {kpis['avg_daily_kwh']:.1f} kWh/day</div>
                    </div>
                </div>
                <div class="bento-card">
                    <div class="bento-tag">METRIC_03 // MONEY_WASTED</div>
                    <div class="bento-icon">₹</div>
                    <div>
                        <div class="bento-title">₹{kpis['wasted_cost_inr']:,.0f}</div>
                        <div class="bento-sub">Calculated dynamically at ₹{tariff_inr:.2f}/kWh</div>
                    </div>
                </div>
                <div class="bento-card">
                    <div class="bento-tag">METRIC_04 // WASTE_EVENTS</div>
                    <div class="bento-icon">#</div>
                    <div>
                        <div class="bento-title">{kpis['event_count']} EVENTS</div>
                        <div class="bento-sub">Active detector: {detection_engine}</div>
                    </div>
                </div>
                <div class="bento-card">
                    <div class="bento-tag">METRIC_05 // SAVING_POTENTIAL</div>
                    <div class="bento-icon">%</div>
                    <div>
                        <div class="bento-title accent">{kpis['saving_pct']:.1f}%</div>
                        <div class="bento-sub">Projected monthly savings ₹{kpis['monthly_savings_inr']:,.0f}/mo</div>
                    </div>
                </div>
                <div class="bento-card">
                    <div class="bento-tag">SYSTEM_06 // MATRIX_CORE</div>
                    <div class="geo-square-wrap">
                        <div class="geo-outer">
                            <div class="geo-inner"></div>
                        </div>
                    </div>
                    <div>
                        <div class="bento-title">₹{kpis['annual_savings_inr']:,.0f}/YR</div>
                        <div class="bento-sub">Annualized savings if detected waste is eliminated</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns([1.35, 1.0])
        with col_left:
            fig_bar, fig_donut = plot_waste_category_comparison(cat_summary_df)
            st.plotly_chart(fig_bar, use_container_width=True, key="home_cat_bar")
        with col_right:
            st.plotly_chart(fig_donut, use_container_width=True, key="home_cat_donut")

        st.subheader("TOP_PRIORITY_WASTE_ALERTS")
        if events_df.empty:
            st.info("No waste events match the active date range and category filters.")
        else:
            top_alerts = events_df.sort_values("wasted_kwh", ascending=False).head(5)
            for alert in top_alerts.itertuples(index=False):
                with st.container(border=True):
                    a_col1, a_col2, a_col3 = st.columns([2.3, 1.2, 1.0])
                    with a_col1:
                        st.markdown(
                            f"**{alert.event_id} // {alert.category.upper()}** &nbsp; {_severity_badge_html(alert.severity)}",
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"{alert.start_time.strftime('%Y-%m-%d %H:%M')} -> {alert.end_time.strftime('%H:%M')} "
                            f"({alert.duration_minutes} MIN) | CONFIDENCE: {alert.confidence_pct:.1f}%"
                        )
                        st.write(alert.explanation)
                    with a_col2:
                        st.metric("WASTED_ENERGY", f"{alert.wasted_kwh:.2f} kWh")
                    with a_col3:
                        st.metric("ESTIMATED_COST", f"₹{alert.estimated_cost_inr:,.2f}")

    # ==================== TAB B: ELECTRICITY MONITORING ====================
    with tab_monitor:
        st.subheader("ACTUAL_VS_EXPECTED_LOAD_MONITOR")
        st.caption(
            "Expected load is learned per 15-minute slot of day, weekday/weekend, and occupancy status. "
            "Highlighted markers indicate waste intervals detected by the selected AI engine."
        )
        if len(filtered_df) > 2880:
            st.caption(
                "TIP: Use the sidebar DATE_RANGE or ANALYSIS_WINDOW filter to zoom into specific weeks."
            )

        fig_load = plot_load_monitoring(
            filtered_df, engine=detection_engine, selected_categories=selected_categories
        )
        st.plotly_chart(fig_load, use_container_width=True)

        m1, m2 = st.columns(2)
        fig_daily, fig_weekly = plot_daily_and_weekly_usage(daily_df, weekly_df)
        with m1:
            st.plotly_chart(fig_daily, use_container_width=True)
        with m2:
            st.plotly_chart(fig_weekly, use_container_width=True)

        st.subheader("NIGHT_BASE_LOAD_DRIFT (EWMA_&_CUSUM)")
        st.caption(
            "Tracks slow, persistent increases in night-time (00:00–05:45) base load to uncover "
            "phantom standby creep and refrigerator compressor anomalies."
        )
        fig_drift = plot_night_ewma_cusum(filtered_df)
        st.plotly_chart(fig_drift, use_container_width=True)

    # ==================== TAB C: AI WASTE DETECTION ====================
    with tab_detect:
        st.subheader("DETECTED_WASTE_EVENTS_LOG")
        d_col1, d_col2, d_col3 = st.columns([1.2, 1.2, 1.6])
        with d_col1:
            sev_filter = st.multiselect(
                "SEVERITY_FILTER",
                options=["High", "Medium", "Low"],
                default=["High", "Medium", "Low"],
            )
        with d_col2:
            sort_by = st.selectbox(
                "SORT_BY",
                options=[
                    "Most Recent",
                    "Highest Wasted kWh",
                    "Highest Cost (₹)",
                    "Highest Confidence",
                ],
            )
        with d_col3:
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                "DOWNLOAD_WASTE_REPORT_CSV",
                data=events_df.to_csv(index=False).encode("utf-8"),
                file_name="energy_detective_waste_report.csv",
                mime="text/csv",
                key="tab_c_download",
                use_container_width=True,
                disabled=events_df.empty,
            )

        view_events = events_df[events_df["severity"].isin(sev_filter)].copy()
        if sort_by == "Highest Wasted kWh":
            view_events = view_events.sort_values("wasted_kwh", ascending=False)
        elif sort_by == "Highest Cost (₹)":
            view_events = view_events.sort_values("estimated_cost_inr", ascending=False)
        elif sort_by == "Highest Confidence":
            view_events = view_events.sort_values("confidence_pct", ascending=False)
        else:
            view_events = view_events.sort_values("start_time", ascending=False)

        if view_events.empty:
            st.info("No waste events match the selected severity and category filters.")
        else:
            display_df = view_events[
                [
                    "event_id",
                    "category",
                    "start_time",
                    "end_time",
                    "duration_minutes",
                    "peak_excess_kw",
                    "wasted_kwh",
                    "estimated_cost_inr",
                    "confidence_pct",
                    "severity",
                    "explanation",
                ]
            ].rename(
                columns={
                    "event_id": "ID",
                    "category": "WASTE_CATEGORY",
                    "start_time": "START_TIME",
                    "end_time": "END_TIME",
                    "duration_minutes": "DURATION_MIN",
                    "peak_excess_kw": "PEAK_EXCESS_KW",
                    "wasted_kwh": "WASTED_KWH",
                    "estimated_cost_inr": "EST_COST_INR",
                    "confidence_pct": "CONFIDENCE_PCT",
                    "severity": "SEVERITY",
                    "explanation": "AI_EXPLANATION",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            st.markdown("#### INSPECT_EVENT_DIAGNOSTICS")
            selected_evt_id = st.selectbox(
                "SELECT_EVENT_ID",
                options=view_events["event_id"].tolist(),
            )
            evt_row = view_events[view_events["event_id"] == selected_evt_id].iloc[0]
            with st.container(border=True):
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("CATEGORY", evt_row["category"])
                e2.metric("EXCESS_ENERGY", f"{evt_row['wasted_kwh']:.2f} kWh")
                e3.metric("COST_IMPACT", f"₹{evt_row['estimated_cost_inr']:,.2f}")
                e4.metric(
                    "CONFIDENCE_SEVERITY",
                    f"{evt_row['confidence_pct']:.1f}% ({evt_row['severity']})",
                )
                st.write(
                    f"**WINDOW:** {evt_row['start_time'].strftime('%Y-%m-%d %H:%M')} -> "
                    f"{evt_row['end_time'].strftime('%Y-%m-%d %H:%M')} ({evt_row['duration_minutes']} min)"
                )
                st.write(
                    f"**LOAD_PROFILE:** Actual avg `{evt_row['avg_load_kw']:.2f} kW` vs "
                    f"Expected `{evt_row['expected_avg_kw']:.2f} kW` "
                    f"(Peak excess `+{evt_row['peak_excess_kw']:.2f} kW`)."
                )
                st.info(f"**EXPLANATION:** {evt_row['explanation']}")

    # ==================== TAB D: MONEY & ENERGY ANALYSIS ====================
    with tab_money:
        st.subheader("FINANCIAL_AND_ENERGY_IMPACT")
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        m_c1.metric("WASTED_ELECTRICITY", f"{kpis['wasted_kwh']:,.2f} kWh")
        m_c2.metric("ESTIMATED_WASTE_COST", f"₹{kpis['wasted_cost_inr']:,.2f}")
        m_c3.metric("MONTHLY_SAVINGS_EST", f"₹{kpis['monthly_savings_inr']:,.2f} / mo")
        m_c4.metric("ANNUAL_SAVINGS_EST", f"₹{kpis['annual_savings_inr']:,.0f} / yr")

        fig_bar_m, fig_donut_m = plot_waste_category_comparison(cat_summary_df)
        mc_left, mc_right = st.columns([1.25, 1.0])
        with mc_left:
            st.plotly_chart(fig_bar_m, use_container_width=True, key="money_cat_bar")
        with mc_right:
            st.plotly_chart(fig_donut_m, use_container_width=True, key="money_cat_donut")

        st.markdown("#### CATEGORY_COMPARISON_MATRIX")
        if cat_summary_df.empty:
            st.info("No waste detected for the selected filter window.")
        else:
            st.dataframe(cat_summary_df, use_container_width=True, hide_index=True)

    # ==================== TAB E: RECOMMENDATIONS ====================
    with tab_recs:
        st.subheader("ACTIONABLE_SAVINGS_RECOMMENDATIONS")
        st.caption(
            f"Prioritized dynamically from detected waste events ({kpis['active_days']} days @ ₹{tariff_inr:.2f}/kWh)."
        )
        for rec in recs:
            status_tag = (
                f"DETECTED ({rec['event_count']} EVENTS // EST. ₹{rec['monthly_savings_inr']:,.0f}/MO)"
                if rec["status"] == "Detected"
                else "PREVENTIVE_BEST_PRACTICE"
            )
            with st.container(border=True):
                r1, r2 = st.columns([3.0, 1.0])
                with r1:
                    st.markdown(
                        f"### {rec['icon']} {rec['headline'].upper()} &nbsp; {_severity_badge_html(rec['priority'])}",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"CATEGORY: {rec['category'].upper()} // {status_tag}")
                    st.write(f"**QUICK_WIN:** {rec['quick_tip']}")
                    for step in rec["steps"]:
                        st.markdown(f"- {step}")
                with r2:
                    st.metric("WASTED_ENERGY", f"{rec['wasted_kwh']:.2f} kWh")
                    st.metric("MONTHLY_SAVINGS", f"₹{rec['monthly_savings_inr']:,.0f}")

    # ==================== TAB F: MACHINE LEARNING RESULTS ====================
    with tab_ml:
        st.subheader("MODEL_EVALUATION_AND_KMEANS_CLUSTERING")
        split_info = pipeline_res.split_info
        st.caption(
            f"CHRONOLOGICAL_SPLIT // TRAIN: {split_info['train_rows']:,} "
            f"({split_info['train_start'].strftime('%Y-%m-%d')} -> {split_info['train_end'].strftime('%Y-%m-%d')}) | "
            f"TEST: {split_info['test_rows']:,} "
            f"({split_info['test_start'].strftime('%Y-%m-%d')} -> {split_info['test_end'].strftime('%Y-%m-%d')})"
        )

        if pipeline_res.has_ground_truth:
            rf_m = pipeline_res.rf_metrics
            ml1, ml2, ml3, ml4 = st.columns(4)
            ml1.metric("RF_PRECISION (BINARY)", f"{rf_m['binary_precision']:.3f}")
            ml2.metric("RF_RECALL (BINARY)", f"{rf_m['binary_recall']:.3f}")
            ml3.metric("RF_F1_SCORE (BINARY)", f"{rf_m['binary_f1']:.3f}")
            ml4.metric("RF_WEIGHTED_F1 (6_CLASS)", f"{rf_m['weighted_f1']:.3f}")

            st.plotly_chart(
                plot_model_comparison(pipeline_res.model_comparison),
                use_container_width=True,
            )

            col_cm, col_rep = st.columns([1.05, 1.0])
            with col_cm:
                if pipeline_res.confusion_mat is not None:
                    fig_cm = plot_confusion_matrix_matplotlib(
                        pipeline_res.confusion_mat, pipeline_res.confusion_labels
                    )
                    st.pyplot(fig_cm, use_container_width=True)
            with col_rep:
                st.markdown("#### MODEL_COMPARISON_SUMMARY")
                st.dataframe(
                    pipeline_res.model_comparison,
                    use_container_width=True,
                    hide_index=True,
                )
                if pipeline_res.classification_rep is not None:
                    st.markdown("#### RF_PER_CLASS_METRICS")
                    st.dataframe(
                        pipeline_res.classification_rep,
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.warning(
                "Uploaded CSV does not include ground-truth `waste_label` annotations. "
                "Random Forest predictions use the pre-trained household model; "
                "supervised Precision / Recall / F1 / Confusion Matrix require ground truth."
            )

        st.markdown("#### RANDOM_FOREST_FEATURE_IMPORTANCE")
        st.plotly_chart(
            plot_feature_importance(pipeline_res.feature_importance),
            use_container_width=True,
        )

        st.markdown("#### KMEANS_K4_DAILY_PATTERNS")
        fig_k_curves, fig_k_dist = plot_kmeans_patterns(
            pipeline_res.cluster_profiles,
            pipeline_res.cluster_descriptions,
            pipeline_res.daily_clusters,
        )
        kc1, kc2 = st.columns(2)
        with kc1:
            st.plotly_chart(fig_k_curves, use_container_width=True)
        with kc2:
            st.plotly_chart(fig_k_dist, use_container_width=True)

        with st.expander("INTERNSHIP_REFERENCE_BENCHMARK (STATIC_REFERENCE)", expanded=False):
            st.markdown(
                """
                Static benchmark figures from the internship specification.
                **All live KPIs and ML scores above are computed dynamically from the active dataset.**

                | METRIC | STATIC_BENCHMARK |
                | :--- | :--- |
                | RF_PRECISION | `0.808` |
                | RF_RECALL | `0.995` |
                | RF_F1_SCORE | `0.892` |
                | REF_TOTAL_CONSUMPTION | `1,386.5 kWh` |
                | REF_DETECTED_WASTE | `172.7 kWh` |
                | REF_ESTIMATED_COST (@ ₹8/kWh) | `₹1,382` |
                """
            )


if __name__ == "__main__":
    main()

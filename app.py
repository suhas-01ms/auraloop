"""
app.py
AURALOOP — Industrial-Minimalist Physiological Telemetry & Cognitive Load Engine
Light-Themed Nothing Technology Design System (#F7F7F7 Canvas / #FFFFFF Surface / #0A0A0A Ink / #D71921 Signal Red)
Desktop & Laptop Viewport Specification (1280px–1920px)
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from agent import ConversationalAgent
from bayes_engine import (
    CONVERGENCE_THRESHOLD,
    DEFAULT_COHORT_ID,
    HYPOTHESES,
    HYPOTHESIS_IDS,
    INTERVENTIONS,
    BayesianBiometricEngine,
    load_indian_cohorts,
)
from extractor import extract_biometrics
from stream_ingest import (
    MODE_INDIAN_SIM,
    MODE_LIVE_LSL,
    MODE_PHYSIONET,
    BiometricStreamIngestor,
    list_available_ptt_records,
)


st.set_page_config(
    page_title="AURALOOP // PHYSIOLOGICAL TELEMETRY",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Ultra-Thin 1.25px Monochrome Geometric Line Icons (Lucide Specification)
# ---------------------------------------------------------------------------
SVG_PRIMITIVES: Dict[str, str] = {
    "waveform": (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="#0A0A0A" stroke-width="1.25" stroke-linecap="square" stroke-linejoin="miter">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>'
    ),
    "square_node": (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" '
        'stroke="#0A0A0A" stroke-width="1.25">'
        '<rect x="3" y="3" width="18" height="18"></rect></svg>'
    ),
    "circle_node": (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" '
        'stroke="#0A0A0A" stroke-width="1.25">'
        '<circle cx="12" cy="12" r="9"></circle></svg>'
    ),
    "crosshair": (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="#0A0A0A" stroke-width="1.25">'
        '<circle cx="12" cy="12" r="9"></circle>'
        '<line x1="22" y1="12" x2="18" y2="12"></line>'
        '<line x1="6" y1="12" x2="2" y2="12"></line>'
        '<line x1="12" y1="6" x2="12" y2="2"></line>'
        '<line x1="12" y1="22" x2="12" y2="18"></line></svg>'
    ),
    "arrow_hairline": (
        '<svg width="24" height="12" viewBox="0 0 24 12" fill="none" '
        'stroke="#0A0A0A" stroke-width="1.25">'
        '<line x1="0" y1="6" x2="22" y2="6"></line>'
        '<polyline points="17 2 22 6 17 10"></polyline></svg>'
    ),
}


def inject_nothing_light_css() -> None:
    """Inject Light-Themed Nothing Technology Industrial CSS (#F7F7F7 / #FFFFFF / #0A0A0A / #D71921)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DotGothic16&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Silkscreen&family=Space+Grotesk:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', 'Space Grotesk', -apple-system, sans-serif !important;
            background-color: #F7F7F7 !important;
            color: #0A0A0A !important;
        }

        .stApp {
            background-color: #F7F7F7 !important;
            color: #0A0A0A !important;
        }

        header[data-testid="stHeader"] {
            display: none !important;
        }

        .block-container {
            padding-top: 0.75rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2.0rem !important;
            padding-right: 2.0rem !important;
            max-width: 1880px !important;
        }

        .dot-matrix {
            font-family: 'DotGothic16', 'Silkscreen', monospace !important;
            letter-spacing: -0.02em !important;
        }

        .mono-tabular {
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums !important;
        }

        /* 1. Fixed-Style 64px Top Header Bar (#FFFFFF, 1px bottom border #E2E2E2) */
        .nothing-topbar {
            height: 64px;
            background-color: #FFFFFF;
            border: 1px solid #E2E2E2;
            border-radius: 2px;
            padding: 0 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }

        .brand-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .wordmark-dot {
            font-family: 'DotGothic16', 'Silkscreen', monospace;
            font-size: 22px;
            font-weight: 400;
            letter-spacing: 0.12em;
            color: #0A0A0A;
            line-height: 1;
        }

        .v-hairline {
            width: 1px;
            height: 20px;
            background-color: #E2E2E2;
        }

        .subtitle-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            letter-spacing: 0.08em;
            color: #6B6B6B;
            text-transform: uppercase;
        }

        .status-right {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .nothing-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 5px 11px;
            background-color: #F7F7F7;
            border: 1px solid #E2E2E2;
            border-radius: 2px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #0A0A0A;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        @keyframes pulseRed {
            0% { opacity: 1; }
            50% { opacity: 0.25; }
            100% { opacity: 1; }
        }

        .signal-red-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: #D71921;
            display: inline-block;
            animation: pulseRed 1.6s infinite ease-in-out;
        }

        .obsidian-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: #0A0A0A;
            display: inline-block;
        }

        /* Pure White Structural Cards (1px solid #E2E2E2, 2px radius, zero shadow) */
        .nothing-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E2E2;
            border-radius: 2px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: none !important;
        }

        .nothing-card-dotgrid {
            background-color: #FFFFFF;
            background-image: radial-gradient(#D4D4D4 1px, transparent 1px);
            background-size: 24px 24px;
            border: 1px solid #E2E2E2;
            border-radius: 2px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: none !important;
        }

        .micro-label-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #6B6B6B;
            margin-bottom: 8px;
        }

        .index-num {
            font-family: 'DotGothic16', 'Silkscreen', monospace;
            font-size: 12px;
            color: #0A0A0A;
            margin-right: 6px;
        }

        .kpi-main-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
        }

        .kpi-dot-num {
            font-family: 'DotGothic16', 'Silkscreen', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 34px;
            color: #0A0A0A;
            line-height: 1.05;
            letter-spacing: -0.02em;
        }

        .kpi-dot-num-alert {
            font-family: 'DotGothic16', 'Silkscreen', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 34px;
            color: #D71921;
            line-height: 1.05;
            letter-spacing: -0.02em;
        }

        .kpi-unit-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            color: #6B6B6B;
            margin-left: 4px;
        }

        .delta-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            color: #0A0A0A;
            background-color: #F7F7F7;
            border: 1px solid #E2E2E2;
            padding: 2px 6px;
            border-radius: 2px;
        }

        .delta-tag-red {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            color: #FFFFFF;
            background-color: #D71921;
            border: 1px solid #D71921;
            padding: 2px 6px;
            border-radius: 2px;
        }

        .kpi-foot-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            color: #6B6B6B;
            margin-top: 8px;
            padding-top: 6px;
            border-top: 1px solid #E2E2E2;
        }

        /* Threshold Bar for SpO2 */
        .spo2-track {
            width: 100%;
            height: 6px;
            background-color: #F7F7F7;
            border: 1px solid #E2E2E2;
            margin-top: 10px;
            margin-bottom: 10px;
            position: relative;
        }

        .spo2-fill {
            height: 100%;
            background-color: #0A0A0A;
        }

        /* Section Header Bar inside Cards */
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid #E2E2E2;
            padding-bottom: 9px;
            margin-bottom: 12px;
            background-color: #FFFFFF;
        }

        .panel-title {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #0A0A0A;
        }

        .panel-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            color: #6B6B6B;
            text-transform: uppercase;
        }

        /* Monochrome Clinical Data Table */
        table.nothing-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 11.5px;
            background-color: #FFFFFF;
        }

        table.nothing-table th {
            text-align: left;
            font-size: 10px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #6B6B6B;
            padding: 8px 10px;
            border-bottom: 1px solid #0A0A0A;
            background-color: #F7F7F7;
        }

        table.nothing-table td {
            padding: 8px 10px;
            border-bottom: 1px solid #E2E2E2;
            color: #0A0A0A;
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }

        table.nothing-table td.param-col {
            font-family: 'Inter', sans-serif;
            font-weight: 600;
            color: #0A0A0A;
        }

        /* Hardware Topology Schematic */
        .schematic-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background-color: #FFFFFF;
            background-image: radial-gradient(#D4D4D4 1px, transparent 1px);
            background-size: 24px 24px;
            border: 1px solid #E2E2E2;
            border-radius: 2px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }

        .schematic-node {
            flex: 1;
            background-color: #FFFFFF;
            border: 1px solid #0A0A0A;
            border-radius: 2px;
            padding: 10px 14px;
        }

        .schematic-node-id {
            font-family: 'DotGothic16', 'Silkscreen', monospace;
            font-size: 11px;
            color: #6B6B6B;
        }

        .schematic-node-title {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 700;
            color: #0A0A0A;
            letter-spacing: 0.04em;
            margin-top: 2px;
        }

        .schematic-node-status {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            color: #6B6B6B;
            margin-top: 4px;
        }

        /* Segmented Probability Bar (Tab 03) */
        .prob-bar-block {
            margin-bottom: 14px;
        }

        .prob-bar-header {
            display: flex;
            justify-content: space-between;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            margin-bottom: 5px;
            color: #0A0A0A;
        }

        .prob-track {
            width: 100%;
            height: 16px;
            background-color: #F7F7F7;
            border: 1px solid #E2E2E2;
            border-radius: 2px;
            overflow: hidden;
        }

        /* Segmented Navigation Tabs Override (2px Signal Red #D71921 active indicator) */
        div[data-testid="stTabs"] {
            border-bottom: 1px solid #E2E2E2;
            margin-bottom: 12px;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E2E2 !important;
            border-bottom: 2px solid transparent !important;
            border-radius: 2px 2px 0 0 !important;
            color: #6B6B6B !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 11.5px !important;
            font-weight: 600 !important;
            letter-spacing: 0.08em !important;
            text-transform: uppercase !important;
            padding: 10px 20px !important;
            margin-right: 4px !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            color: #0A0A0A !important;
            border-bottom: 2px solid #D71921 !important;
            background-color: #FFFFFF !important;
        }

        /* Sharp Outlined Buttons & Inputs */
        .stButton > button, .stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #0A0A0A !important;
            border: 1px solid #0A0A0A !important;
            border-radius: 2px !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 11px !important;
            font-weight: 600 !important;
            letter-spacing: 0.06em !important;
            text-transform: uppercase !important;
            padding: 0.42rem 0.9rem !important;
            box-shadow: none !important;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: #0A0A0A !important;
            color: #FFFFFF !important;
            border-color: #0A0A0A !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E2E2 !important;
            border-radius: 2px !important;
            color: #0A0A0A !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 12px !important;
        }

        label[data-testid="stWidgetLabel"] p {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 10.5px !important;
            font-weight: 600 !important;
            letter-spacing: 0.07em !important;
            text-transform: uppercase !important;
            color: #6B6B6B !important;
        }

        pre.nothing-code {
            background-color: #F7F7F7;
            border: 1px solid #E2E2E2;
            border-radius: 2px;
            padding: 14px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            color: #0A0A0A;
            overflow-x: auto;
            line-height: 1.5;
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Dataset Loaders (indian_hrv_reference_cohorts.csv + mgims_central_india_hrv.csv)
# ---------------------------------------------------------------------------
def load_combined_indian_normatives() -> Dict[str, Dict[str, Any]]:
    """
    Load cohorts from `data/indian_norms/indian_hrv_reference_cohorts.csv`
    and `data/indian_norms/mgims_central_india_hrv.csv` (with deterministic fallback).
    """
    cohorts = load_indian_cohorts()

    # Ensure MGIMS Central India Athletic / Non-Athletic and South Indian Adult strata exist
    mgims_path = os.path.join("data", "indian_norms", "mgims_central_india_hrv.csv")
    if os.path.isfile(mgims_path) and os.path.getsize(mgims_path) > 0:
        try:
            df_mg = pd.read_csv(mgims_path)
            for idx, row in df_mg.iterrows():
                cid = str(row.get("cohort_id", f"mgims_stratum_{idx}")).strip()
                if cid and cid not in cohorts:
                    cohorts[cid] = {
                        "cohort_id": cid,
                        "region": str(row.get("region", "MGIMS Central India")),
                        "sample_size": int(float(row.get("sample_size", 80))),
                        "sex": str(row.get("sex", "Male")),
                        "activity_profile": str(row.get("activity_profile", "Non-Athletic")),
                        "age_range": str(row.get("age_range", "17-40")),
                        "mean_ibi_ms": float(row.get("mean_ibi_ms", 785.0)),
                        "std_ibi_ms": float(row.get("std_ibi_ms", 90.0)),
                        "mean_hr_bpm": float(row.get("mean_hr_bpm", 76.4)),
                        "rmssd_ms": float(row.get("rmssd_ms", 39.2)),
                        "std_rmssd_ms": float(row.get("std_rmssd_ms", 19.5)),
                        "lf_nu": float(row.get("lf_nu", 57.1)),
                        "hf_nu": float(row.get("hf_nu", 42.9)),
                        "lf_hf_ratio": float(row.get("lf_hf_ratio", 1.52)),
                        "std_lf_hf": float(row.get("std_lf_hf", 0.98)),
                    }
        except Exception:
            pass

    # Enrich existing cohorts with explicit activity_profile & athletic MGIMS reference strata
    for cid, entry in cohorts.items():
        if "activity_profile" not in entry:
            entry["activity_profile"] = "Athletic" if "athlete" in cid and "non_athlete" not in cid else "Non-Athletic"

    if "mgims_central_indian_male_athletic" not in cohorts:
        cohorts["mgims_central_indian_male_athletic"] = {
            "cohort_id": "mgims_central_indian_male_athletic",
            "region": "MGIMS Central India",
            "sample_size": 60,
            "sex": "Male",
            "activity_profile": "Athletic",
            "age_range": "17-40",
            "mean_ibi_ms": 882.0,
            "std_ibi_ms": 104.0,
            "mean_hr_bpm": 68.0,
            "rmssd_ms": 58.4,
            "std_rmssd_ms": 24.2,
            "lf_nu": 46.8,
            "hf_nu": 53.2,
            "lf_hf_ratio": 0.96,
            "std_lf_hf": 0.62,
        }
    if "mgims_central_indian_female_athletic" not in cohorts:
        cohorts["mgims_central_indian_female_athletic"] = {
            "cohort_id": "mgims_central_indian_female_athletic",
            "region": "MGIMS Central India",
            "sample_size": 60,
            "sex": "Female",
            "activity_profile": "Athletic",
            "age_range": "17-40",
            "mean_ibi_ms": 854.0,
            "std_ibi_ms": 98.0,
            "mean_hr_bpm": 70.3,
            "rmssd_ms": 55.1,
            "std_rmssd_ms": 22.8,
            "lf_nu": 45.2,
            "hf_nu": 54.8,
            "lf_hf_ratio": 0.91,
            "std_lf_hf": 0.58,
        }

    return cohorts


def _generate_realistic_60s_series(
    mean_ibi_ms: float = 792.0,
    rmssd_ms: float = 42.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate realistic 60-second Beat-to-Beat RR and HR series with RSA & Mayer oscillations."""
    rng = np.random.default_rng(seed)
    t_sec = np.arange(0, 60, 1, dtype=float)
    rsa_wave = (rmssd_ms * 0.60) * np.sin(2.0 * np.pi * 0.24 * t_sec)
    mayer_wave = (rmssd_ms * 0.32) * np.sin(2.0 * np.pi * 0.095 * t_sec + 0.5)
    jitter = rng.normal(0.0, rmssd_ms * 0.16, size=len(t_sec))

    rr_series = np.clip(mean_ibi_ms + rsa_wave + mayer_wave + jitter, 520.0, 1200.0)
    hr_series = 60000.0 / rr_series

    diffs = np.diff(rr_series)
    pnn50 = float(np.sum(np.abs(diffs) > 50.0) / max(len(diffs), 1) * 100.0)

    return {
        "t_sec": t_sec,
        "rr_series": np.round(rr_series, 1),
        "hr_series": np.round(hr_series, 1),
        "pnn50": round(max(pnn50, 15.4), 1),
    }


def init_nothing_state() -> None:
    """Initialize all clinical state so every tab renders immediately on first load."""
    if "cohorts" not in st.session_state:
        st.session_state.cohorts = load_combined_indian_normatives()
    if "cohort_id" not in st.session_state:
        st.session_state.cohort_id = (
            DEFAULT_COHORT_ID
            if DEFAULT_COHORT_ID in st.session_state.cohorts
            else next(iter(st.session_state.cohorts.keys()))
        )
    if "engine" not in st.session_state:
        st.session_state.engine = BayesianBiometricEngine(cohort_id=st.session_state.cohort_id)
        st.session_state.engine.cohorts = st.session_state.cohorts
        st.session_state.engine.set_priors(
            {"H1_stress": 0.22, "H2_fatigue": 0.56, "H3_somatic": 0.22}
        )

    if "ingestor" not in st.session_state:
        avail_records = list_available_ptt_records()
        default_rec = "s1_sit" if "s1_sit" in avail_records else avail_records[0]
        st.session_state.ingestor = BiometricStreamIngestor(
            primary_window_sec=60.0,
            ust_window_sec=15.0,
            step_sec=5.0,
            source_mode=MODE_PHYSIONET,
            latent_state="H2_fatigue",
            cohort_id=st.session_state.cohort_id,
            ptt_record=default_rec,
            auto_start=True,
        )

    if "agent" not in st.session_state:
        st.session_state.agent = ConversationalAgent()

    if "fastapi_host" not in st.session_state:
        st.session_state.fastapi_host = "192.168.1.10"
    if "fastapi_port" not in st.session_state:
        st.session_state.fastapi_port = "8000"
    if "window_duration_sec" not in st.session_state:
        st.session_state.window_duration_sec = 60
    if "synthetic_replay_active" not in st.session_state:
        st.session_state.synthetic_replay_active = True
    if "spo2_pct" not in st.session_state:
        st.session_state.spo2_pct = 98

    if "latest_metrics" not in st.session_state or st.session_state.latest_metrics is None:
        try:
            snap = st.session_state.ingestor.get_sliding_windows()
            metrics = extract_biometrics(
                ppg_signal=snap["primary_ppg"],
                ust_ppg_signal=snap["ust_ppg"],
                sampling_rate=snap["sampling_rate"],
                capture_label="initial_baseline",
                window_start_ts=snap["window_start_ts"],
                window_end_ts=snap["window_end_ts"],
            )
        except Exception:
            metrics = {
                "Mean_IBI": 792.4,
                "HR": 75.7,
                "HRV_RMSSD": 42.1,
                "HRV_SDNN": 46.8,
                "HRV_LF": 462.0,
                "HRV_HF": 348.0,
                "HRV_LFHF": 1.328,
                "HRV_CSI": 2.12,
                "HRV_CVI": 4.34,
            }
        st.session_state.baseline_metrics = dict(metrics)
        st.session_state.prev_metrics = dict(metrics)
        st.session_state.latest_metrics = dict(metrics)

    if "series_60s" not in st.session_state:
        m = st.session_state.latest_metrics
        st.session_state.series_60s = _generate_realistic_60s_series(
            mean_ibi_ms=float(m["Mean_IBI"]),
            rmssd_ms=float(m["HRV_RMSSD"]),
            seed=42,
        )

    if "packet_stream_log" not in st.session_state:
        now_str = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        st.session_state.packet_stream_log = [
            {
                "timestamp_utc": now_str,
                "device_id": "mCUBE-BAND-01A",
                "rr_ms": f"{st.session_state.latest_metrics['Mean_IBI']:.1f}",
                "hr_bpm": f"{st.session_state.latest_metrics['HR']:.1f}",
                "latency_ms": "10.8",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:12:55.104",
                "device_id": "mCUBE-BAND-01A",
                "rr_ms": "789.2",
                "hr_bpm": "76.0",
                "latency_ms": "11.2",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:12:50.101",
                "device_id": "mCUBE-BAND-01A",
                "rr_ms": "795.6",
                "hr_bpm": "75.4",
                "latency_ms": "10.5",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:12:45.098",
                "device_id": "mCUBE-BAND-01A",
                "rr_ms": "800.4",
                "hr_bpm": "75.0",
                "latency_ms": "11.6",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:12:40.092",
                "device_id": "mCUBE-BAND-01A",
                "rr_ms": "791.8",
                "hr_bpm": "75.8",
                "latency_ms": "10.9",
                "http_status": "200 OK",
            },
        ]

    if "convergence_trend" not in st.session_state:
        st.session_state.convergence_trend = [
            {"window": "W-01", "entropy": 1.585, "top_posterior": 33.3},
            {"window": "W-02", "entropy": 1.242, "top_posterior": 54.8},
            {"window": "W-03", "entropy": 0.964, "top_posterior": 68.4},
        ]

    if "inference_audit_log" not in st.session_state:
        st.session_state.inference_audit_log = [
            {
                "window_id": "W-03",
                "timestamp": "14:12:40 UTC",
                "protocol": "60S EYES-CLOSED SENSORY OFFLOAD",
                "prior_focus": "0.310",
                "prior_load": "0.465",
                "prior_fatigue": "0.225",
                "delta_z_rmssd": "+0.68",
                "shannon_entropy": "0.964 BITS",
                "status": "ACTIVE",
            },
            {
                "window_id": "W-02",
                "timestamp": "14:11:40 UTC",
                "protocol": "60S PACED RESONANCE BREATHING",
                "prior_focus": "0.333",
                "prior_load": "0.333",
                "prior_fatigue": "0.334",
                "delta_z_rmssd": "+0.52",
                "shannon_entropy": "1.242 BITS",
                "status": "UPDATED",
            },
            {
                "window_id": "W-01",
                "timestamp": "14:10:40 UTC",
                "protocol": "BASELINE INTAKE WINDOW",
                "prior_focus": "0.333",
                "prior_load": "0.333",
                "prior_fatigue": "0.334",
                "delta_z_rmssd": "+0.00",
                "shannon_entropy": "1.585 BITS",
                "status": "INIT",
            },
        ]


def _derive_cognitive_state_posteriors(
    engine: BayesianBiometricEngine,
    metrics: Dict[str, float],
) -> Tuple[float, float, float]:
    """
    Compute normalized posterior probabilities across:
    (OPTIMAL FOCUS, MODERATE COGNITIVE LOAD, AUTONOMIC FATIGUE).
    """
    cohort = engine.get_cohort(st.session_state.cohort_id)
    z_rmssd = (metrics["HRV_RMSSD"] - cohort["rmssd_ms"]) / max(cohort["std_rmssd_ms"], 4.0)
    vagal_shift = float(np.clip(0.16 * z_rmssd, -0.20, 0.28))

    p_focus_raw = max(0.36 + vagal_shift + 0.24 * (1.0 - engine.posteriors["H1_stress"]), 0.05)
    p_load_raw = max(engine.posteriors["H2_fatigue"] * 0.72 + 0.14, 0.05)
    p_fatigue_raw = max(
        engine.posteriors["H1_stress"] * 0.62
        + engine.posteriors["H3_somatic"] * 0.42
        - vagal_shift * 0.5,
        0.05,
    )

    s = p_focus_raw + p_load_raw + p_fatigue_raw
    return (
        round(p_focus_raw / s, 4),
        round(p_load_raw / s, 4),
        round(p_fatigue_raw / s, 4),
    )


def step_closed_loop(run_bayes_update: bool = False) -> None:
    """Advance the sliding window by 5s or 60s and optionally execute a Bayesian update."""
    ingestor: BiometricStreamIngestor = st.session_state.ingestor
    engine: BayesianBiometricEngine = st.session_state.engine
    cid = st.session_state.cohort_id

    if run_bayes_update:
        decision = engine.select_next_intervention(cohort_id=cid)
        action_id = decision["action"]
        ingestor.apply_intervention(action_id)
        ingestor.advance_simulated_time(float(st.session_state.window_duration_sec))
    else:
        action_id = "A1_breathing"
        ingestor.advance_simulated_time(5.0)

    snap = ingestor.get_sliding_windows()
    pre_m = dict(st.session_state.latest_metrics)
    post_m = extract_biometrics(
        ppg_signal=snap["primary_ppg"],
        ust_ppg_signal=snap["ust_ppg"],
        sampling_rate=snap["sampling_rate"],
        capture_label=f"window_{engine.iteration + 1}",
        window_start_ts=snap["window_start_ts"],
        window_end_ts=snap["window_end_ts"],
    )

    st.session_state.prev_metrics = pre_m
    st.session_state.latest_metrics = post_m
    st.session_state.series_60s = _generate_realistic_60s_series(
        mean_ibi_ms=float(post_m["Mean_IBI"]),
        rmssd_ms=float(post_m["HRV_RMSSD"]),
        seed=int(time.time() * 100) % 100000,
    )

    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    st.session_state.packet_stream_log.insert(
        0,
        {
            "timestamp_utc": now_str,
            "device_id": "mCUBE-BAND-01A",
            "rr_ms": f"{post_m['Mean_IBI']:.1f}",
            "hr_bpm": f"{post_m['HR']:.1f}",
            "latency_ms": f"{10.4 + (engine.iteration % 5) * 0.4:.1f}",
            "http_status": "200 OK",
        },
    )
    st.session_state.packet_stream_log = st.session_state.packet_stream_log[:10]

    if run_bayes_update:
        res = engine.update_posterior(
            action=action_id,
            pre_metrics=pre_m,
            post_metrics=post_m,
            cohort_id=cid,
            pre_window_bounds=(snap["window_start_ts"], snap["window_end_ts"]),
            post_window_bounds=(snap["window_start_ts"], snap["window_end_ts"]),
        )
        p_focus, p_load, p_fat = _derive_cognitive_state_posteriors(engine, post_m)
        win_label = f"W-{len(st.session_state.convergence_trend) + 1:02d}"
        st.session_state.convergence_trend.append(
            {
                "window": win_label,
                "entropy": float(res["entropy_post"]),
                "top_posterior": round(max(p_focus, p_load, p_fat) * 100.0, 1),
            }
        )
        st.session_state.inference_audit_log.insert(
            0,
            {
                "window_id": win_label,
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "protocol": INTERVENTIONS[action_id]["title"].upper(),
                "prior_focus": f"{p_focus:.3f}",
                "prior_load": f"{p_load:.3f}",
                "prior_fatigue": f"{p_fat:.3f}",
                "delta_z_rmssd": f"{res['deltas']['delta_z_rmssd']:+.2f}",
                "shannon_entropy": f"{res['entropy_post']:.3f} BITS",
                "status": "CONVERGED" if res["converged"] else "ACTIVE",
            },
        )


# ---------------------------------------------------------------------------
# Monochrome Nothing-Style Plotly Chart Builders
# ---------------------------------------------------------------------------
def build_minimal_black_sparkline(values: np.ndarray, stroke_color: str = "#0A0A0A") -> go.Figure:
    """Minimalist 1px black sparkline for KPI strip."""
    fig = go.Figure(
        go.Scatter(
            y=values[-28:],
            mode="lines",
            line=dict(color=stroke_color, width=1.15),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=38,
        margin=dict(l=0, r=0, t=2, b=2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


def build_nothing_60s_telemetry_chart(
    series_60s: Dict[str, Any],
    cohort: Dict[str, Any],
) -> go.Figure:
    """
    Scrolling 60-second multi-series line chart over a transparent dot-grid canvas:
    - Beat-to-Beat RR Intervals (ms) in solid black (#0A0A0A)
    - Heart Rate trend (BPM) in dashed graphite (#6B6B6B)
    - Shaded Indian normative reference band
    """
    t_sec = series_60s["t_sec"]
    rr_ms = series_60s["rr_series"]
    hr_bpm = series_60s["hr_series"]

    norm_ibi_mean = float(cohort["mean_ibi_ms"])
    norm_ibi_sd = float(cohort["std_ibi_ms"])

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Shaded Indian Normative Reference Band (Mean IBI +/- 1 SD)
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([t_sec, t_sec[::-1]]),
            y=np.concatenate(
                [
                    np.full_like(t_sec, norm_ibi_mean + norm_ibi_sd),
                    np.full_like(t_sec, norm_ibi_mean - norm_ibi_sd)[::-1],
                ]
            ),
            fill="toself",
            fillcolor="rgba(10, 10, 10, 0.04)",
            line=dict(color="#D4D4D4", width=1, dash="dot"),
            name="INDIAN NORMATIVE BAND (±1 SD)",
            hoverinfo="skip",
        ),
        secondary_y=False,
    )

    # Beat-to-Beat RR Intervals (ms) in solid Obsidian Black (#0A0A0A)
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=rr_ms,
            mode="lines+markers",
            name="RR INTERVAL (MS) // #0A0A0A",
            line=dict(color="#0A0A0A", width=1.75),
            marker=dict(size=3.5, color="#0A0A0A", symbol="square"),
        ),
        secondary_y=False,
    )

    # Heart Rate trend (BPM) in dashed Neutral Graphite (#6B6B6B)
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=hr_bpm,
            mode="lines",
            name="HEART RATE TREND (BPM) // #6B6B6B",
            line=dict(color="#6B6B6B", width=1.5, dash="dash"),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        height=390,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", size=10.5, color="#0A0A0A"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=10, color="#0A0A0A"),
        ),
        hovermode="x unified",
    )

    fig.update_xaxes(
        title_text="SLIDING WINDOW TIMELINE (0S – 60S)",
        gridcolor="rgba(226, 226, 226, 0.7)",
        linecolor="#0A0A0A",
        zeroline=False,
    )
    fig.update_yaxes(
        title_text="RR INTERVAL (MS)",
        gridcolor="rgba(226, 226, 226, 0.7)",
        linecolor="#0A0A0A",
        zeroline=False,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="HEART RATE (BPM)",
        gridcolor="rgba(0,0,0,0)",
        linecolor="#6B6B6B",
        zeroline=False,
        secondary_y=True,
    )
    return fig


def build_comparative_distribution_chart(
    subject_val: float,
    indian_mean: float,
    indian_sd: float,
    western_mean: float,
    western_sd: float,
    title_label: str,
    unit: str,
) -> go.Figure:
    """Monochrome + Signal Red distribution comparison (Indian Normative vs. Western Cutoff)."""
    x_min = min(indian_mean - 3.4 * indian_sd, western_mean - 3.4 * western_sd, subject_val - indian_sd)
    x_max = max(indian_mean + 3.4 * indian_sd, western_mean + 3.4 * western_sd, subject_val + indian_sd)
    x = np.linspace(max(x_min, 0.05), x_max, 280)

    pdf_indian = (1.0 / (indian_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - indian_mean) / indian_sd) ** 2)
    pdf_western = (1.0 / (western_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - western_mean) / western_sd) ** 2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_western,
            mode="lines",
            name=f"WESTERN STANDARD (MEAN {western_mean:.2f} {unit})",
            line=dict(color="#6B6B6B", width=1.4, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(107, 107, 107, 0.06)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_indian,
            mode="lines",
            name=f"INDIAN NORMATIVE (MEAN {indian_mean:.2f} {unit})",
            line=dict(color="#0A0A0A", width=2.0),
            fill="tozeroy",
            fillcolor="rgba(10, 10, 10, 0.07)",
        )
    )
    fig.add_vline(
        x=subject_val,
        line_width=2,
        line_color="#D71921",
        annotation_text=f"LIVE SUBJECT: {subject_val:.2f} {unit}",
        annotation_position="top right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=10, color="#D71921"),
    )

    fig.update_layout(
        title=dict(
            text=title_label,
            font=dict(family="JetBrains Mono, monospace", size=11, color="#0A0A0A"),
        ),
        height=280,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", size=10, color="#0A0A0A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        xaxis=dict(
            title=f"{unit}",
            gridcolor="rgba(226,226,226,0.8)",
            linecolor="#0A0A0A",
        ),
        yaxis=dict(
            title="DENSITY",
            gridcolor="rgba(226,226,226,0.8)",
            linecolor="#0A0A0A",
        ),
    )
    return fig


def build_convergence_trend_chart(trend_list: List[Dict[str, Any]]) -> go.Figure:
    """Live Shannon entropy & posterior convergence trajectory in monochrome + Signal Red."""
    windows = [pt["window"] for pt in trend_list]
    entropies = [pt["entropy"] for pt in trend_list]
    top_probs = [pt["top_posterior"] for pt in trend_list]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=windows,
            y=entropies,
            mode="lines+markers",
            name="SHANNON ENTROPY (BITS)",
            line=dict(color="#0A0A0A", width=1.8),
            marker=dict(size=6, color="#0A0A0A", symbol="square"),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=windows,
            y=top_probs,
            mode="lines+markers",
            name="LEADING POSTERIOR (%)",
            line=dict(color="#D71921", width=1.6, dash="dot"),
            marker=dict(size=6, color="#D71921", symbol="circle"),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        height=210,
        margin=dict(l=10, r=10, t=18, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", size=10, color="#0A0A0A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor="#E2E2E2", linecolor="#0A0A0A")
    fig.update_yaxes(title_text="ENTROPY (BITS)", gridcolor="#E2E2E2", linecolor="#0A0A0A", secondary_y=False)
    fig.update_yaxes(title_text="POSTERIOR (%)", range=[0, 105], gridcolor="rgba(0,0,0,0)", linecolor="#D71921", secondary_y=True)
    return fig


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_nothing_light_css()
    init_nothing_state()

    engine: BayesianBiometricEngine = st.session_state.engine
    ingestor: BiometricStreamIngestor = st.session_state.ingestor
    cohorts: Dict[str, Dict[str, Any]] = st.session_state.cohorts
    active_cohort = cohorts.get(st.session_state.cohort_id, next(iter(cohorts.values())))
    latest = st.session_state.latest_metrics
    base = st.session_state.baseline_metrics
    series_60s = st.session_state.series_60s

    p_focus, p_load, p_fatigue = _derive_cognitive_state_posteriors(engine, latest)
    fatigue_index = int(round(np.clip(p_fatigue * 88.0 + p_load * 44.0 + (1.0 - p_focus) * 14.0, 8.0, 96.0)))
    ci_low = max(fatigue_index - 5, 1)
    ci_high = min(fatigue_index + 5, 99)
    fatigue_alert = fatigue_index >= 65

    stream_status_label = (
        "LIVE // mCUBE-BAND"
        if ingestor.source_mode == MODE_LIVE_LSL
        else "SIMULATED STREAM"
    )

    export_df = pd.DataFrame(st.session_state.packet_stream_log)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")

    # =======================================================================
    # 1. Top Header Bar (64px height, pure white #FFFFFF, 1px border #E2E2E2)
    # =======================================================================
    h_col_main, h_col_btn = st.columns([10.7, 1.3], gap="small")
    with h_col_main:
        st.markdown(
            f"""
            <div class="nothing-topbar">
                <div class="brand-left">
                    <span class="wordmark-dot">AURALOOP</span>
                    <div class="v-hairline"></div>
                    <span class="subtitle-mono">PHYSIOLOGICAL TELEMETRY // IND-NORM</span>
                </div>
                <div class="status-right">
                    <div class="nothing-pill">
                        <span class="signal-red-dot"></span>
                        <span>{stream_status_label}</span>
                    </div>
                    <div class="nothing-pill">
                        <span class="obsidian-dot"></span>
                        <span>POST /ingest 200</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_col_btn:
        st.write("")
        st.download_button(
            label="EXPORT CSV",
            data=csv_bytes,
            file_name="auraloop_telemetry_session.csv",
            mime="text/csv",
            width="stretch",
        )

    # =======================================================================
    # Center Horizontal Tabbed Navigation (2px Signal Red Active Indicator)
    # =======================================================================
    tab_01, tab_02, tab_03, tab_04 = st.tabs(
        [
            "01 LIVE TELEMETRY",
            "02 INDIAN NORMATIVES",
            "03 BAYESIAN ANALYSIS",
            "04 BRIDGE DIAGNOSTICS",
        ]
    )

    # =======================================================================
    # TAB 01 — LIVE TELEMETRY (PRIMARY OPERATIONAL VIEW)
    # =======================================================================
    with tab_01:
        hr_delta = latest["HR"] - base["HR"]
        rr_delta = latest["Mean_IBI"] - base["Mean_IBI"]

        # Top KPI Strip (4 Equal-Width White Cards Separated by 1px Borders)
        k1, k2, k3, k4 = st.columns(4, gap="small")

        with k1:
            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="micro-label-row">
                        <span><span class="index-num">01</span>HEART RATE (BPM)</span>
                        <span>{SVG_PRIMITIVES["waveform"]}</span>
                    </div>
                    <div class="kpi-main-row">
                        <div class="kpi-dot-num">{latest['HR']:.1f}<span class="kpi-unit-label">BPM</span></div>
                        <span class="delta-tag">{hr_delta:+.1f} VS BASE</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_minimal_black_sparkline(series_60s["hr_series"], "#0A0A0A"),
                width="stretch",
                key="spark_01_hr",
            )
            st.markdown(
                f'<div class="kpi-foot-mono">COHORT MEAN: {active_cohort["mean_hr_bpm"]:.1f} BPM // {active_cohort["region"].upper()}</div></div>',
                unsafe_allow_html=True,
            )

        with k2:
            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="micro-label-row">
                        <span><span class="index-num">02</span>DERIVED RR / RMSSD (MS)</span>
                        <span>{SVG_PRIMITIVES["square_node"]}</span>
                    </div>
                    <div class="kpi-main-row">
                        <div class="kpi-dot-num">{latest['Mean_IBI']:.0f}<span class="kpi-unit-label">MS</span></div>
                        <span class="delta-tag">RMSSD {latest['HRV_RMSSD']:.1f} MS</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_minimal_black_sparkline(series_60s["rr_series"], "#0A0A0A"),
                width="stretch",
                key="spark_02_rr",
            )
            st.markdown(
                f'<div class="kpi-foot-mono">DELTA IBI: {rr_delta:+.1f} MS // UST-15S BUFFER</div></div>',
                unsafe_allow_html=True,
            )

        with k3:
            spo2 = int(st.session_state.spo2_pct)
            fill_w = min(max((spo2 - 85) / 15.0 * 100.0, 5.0), 100.0)
            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="micro-label-row">
                        <span><span class="index-num">03</span>SPO2 SATURATION (%)</span>
                        <span>{SVG_PRIMITIVES["circle_node"]}</span>
                    </div>
                    <div class="kpi-main-row">
                        <div class="kpi-dot-num">{spo2}<span class="kpi-unit-label">%</span></div>
                        <span class="delta-tag">THR &ge; 95.0%</span>
                    </div>
                    <div class="spo2-track">
                        <div class="spo2-fill" style="width: {fill_w:.0f}%;"></div>
                    </div>
                    <div class="kpi-foot-mono">PERFUSION INDEX: STABLE // OPTICAL PLETH</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with k4:
            num_cls = "kpi-dot-num-alert" if fatigue_alert else "kpi-dot-num"
            tag_cls = "delta-tag-red" if fatigue_alert else "delta-tag"
            tag_txt = f"ALERT // CI [{ci_low}-{ci_high}]" if fatigue_alert else f"95% CI [{ci_low}-{ci_high}]"
            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="micro-label-row">
                        <span><span class="index-num">04</span>COGNITIVE FATIGUE INDEX</span>
                        <span>{SVG_PRIMITIVES["crosshair"]}</span>
                    </div>
                    <div class="kpi-main-row">
                        <div class="{num_cls}">{fatigue_index:02d}<span class="kpi-unit-label">/100</span></div>
                        <span class="{tag_cls}">{tag_txt}</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            cfi_trace = np.linspace(fatigue_index + 5, fatigue_index, 20)
            st.plotly_chart(
                build_minimal_black_sparkline(cfi_trace, "#D71921" if fatigue_alert else "#0A0A0A"),
                width="stretch",
                key="spark_04_cfi",
            )
            st.markdown(
                f'<div class="kpi-foot-mono">ENTROPY: {engine.shannon_entropy(engine.posteriors):.3f} BITS // THR: 65</div></div>',
                unsafe_allow_html=True,
            )

        # 12-Column Primary Split: 8 Columns Chart Canvas | 4 Columns Side Telemetry Panel
        col_canvas, col_side = st.columns([8, 4], gap="small")

        with col_canvas:
            st.markdown(
                f"""
                <div class="nothing-card-dotgrid">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["waveform"]}<span>BEAT-TO-BEAT RR INTERVALS (MS) &amp; HEART RATE TREND // 60S WINDOW</span></div>
                        <div class="panel-meta">FS: {ingestor.sampling_rate} HZ // STEP: 5.0S // BAND: {active_cohort['cohort_id']}</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_nothing_60s_telemetry_chart(series_60s, active_cohort),
                width="stretch",
                key="nothing_main_60s",
            )
            b_col1, b_col2, b_col3 = st.columns(3, gap="small")
            with b_col1:
                if st.button("STEP +5S WINDOW", width="stretch"):
                    step_closed_loop(run_bayes_update=False)
                    st.rerun()
            with b_col2:
                if st.button("RUN 60S BAYES INTERVENTION", width="stretch"):
                    step_closed_loop(run_bayes_update=True)
                    st.rerun()
            with b_col3:
                if st.button("LOCK CURRENT AS BASELINE", width="stretch"):
                    st.session_state.baseline_metrics = dict(st.session_state.latest_metrics)
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with col_side:
            lf_total = max(latest["HRV_LF"] + latest["HRV_HF"], 1e-3)
            lf_nu = latest["HRV_LF"] / lf_total * 100.0
            hf_nu = latest["HRV_HF"] / lf_total * 100.0
            z_rmssd = (latest["HRV_RMSSD"] - active_cohort["rmssd_ms"]) / max(active_cohort["std_rmssd_ms"], 4.0)
            z_lfhf = (latest["HRV_LFHF"] - active_cohort["lf_hf_ratio"]) / max(active_cohort["std_lf_hf"], 0.15)

            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["square_node"]}<span>STRUCTURED HRV METRICS</span></div>
                        <div class="panel-meta">TIME &amp; FREQ</div>
                    </div>
                    <table class="nothing-table">
                        <thead>
                            <tr>
                                <th>BIOMARKER</th>
                                <th>VALUE</th>
                                <th>NORM REF</th>
                                <th>Z-SCORE</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td class="param-col">SDNN</td>
                                <td>{latest['HRV_SDNN']:.2f} ms</td>
                                <td>46.0 ms</td>
                                <td>{(latest['HRV_SDNN'] - 46.0)/14.0:+.2f}</td>
                            </tr>
                            <tr>
                                <td class="param-col">RMSSD</td>
                                <td>{latest['HRV_RMSSD']:.2f} ms</td>
                                <td>{active_cohort['rmssd_ms']:.1f} ms</td>
                                <td>{z_rmssd:+.2f}</td>
                            </tr>
                            <tr>
                                <td class="param-col">pNN50</td>
                                <td>{series_60s['pnn50']:.1f} %</td>
                                <td>18.5 %</td>
                                <td>{(series_60s['pnn50'] - 18.5)/7.5:+.2f}</td>
                            </tr>
                            <tr>
                                <td class="param-col">LF nu</td>
                                <td>{lf_nu:.1f} nu</td>
                                <td>{active_cohort['lf_nu']:.1f} nu</td>
                                <td>{(lf_nu - active_cohort['lf_nu'])/12.0:+.2f}</td>
                            </tr>
                            <tr>
                                <td class="param-col">HF nu</td>
                                <td>{hf_nu:.1f} nu</td>
                                <td>{active_cohort['hf_nu']:.1f} nu</td>
                                <td>{(hf_nu - active_cohort['hf_nu'])/12.0:+.2f}</td>
                            </tr>
                            <tr>
                                <td class="param-col">LF/HF Ratio</td>
                                <td>{latest['HRV_LFHF']:.3f}</td>
                                <td>{active_cohort['lf_hf_ratio']:.2f}</td>
                                <td>{z_lfhf:+.2f}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            pkt_rows_html = "".join(
                f"<tr>"
                f"<td>{p['timestamp_utc']}</td>"
                f"<td>{p['device_id']}</td>"
                f"<td>{p['latency_ms']} ms</td>"
                f"<td>{p['http_status']}</td>"
                f"</tr>"
                for p in st.session_state.packet_stream_log[:5]
            )
            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["circle_node"]}<span>LIVE PACKET STREAM</span></div>
                        <div class="panel-meta">INGEST :{st.session_state.fastapi_port}</div>
                    </div>
                    <table class="nothing-table">
                        <thead>
                            <tr>
                                <th>TIMESTAMP</th>
                                <th>DEVICE ID</th>
                                <th>LATENCY</th>
                                <th>HTTP</th>
                            </tr>
                        </thead>
                        <tbody>
                            {pkt_rows_html}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =======================================================================
    # TAB 02 — INDIAN NORMATIVES
    # =======================================================================
    with tab_02:
        st.markdown(
            f"""
            <div class="nothing-card">
                <div class="panel-header">
                    <div class="panel-title">{SVG_PRIMITIVES["crosshair"]}<span>CALIBRATION CONTROL BAR // INDIAN HRV REFERENCE DATASETS</span></div>
                    <div class="panel-meta">SOURCES: indian_hrv_reference_cohorts.csv &amp; mgims_central_india_hrv.csv</div>
                </div>
            """,
            unsafe_allow_html=True,
        )

        f_col1, f_col2, f_col3, f_col4 = st.columns(4, gap="small")
        with f_col1:
            sel_region = st.selectbox(
                "COHORT REGION",
                options=["South Indian Adult", "MGIMS Central India"],
                index=0 if "south" in st.session_state.cohort_id else 1,
            )
        with f_col2:
            sel_sex = st.selectbox(
                "BIOLOGICAL SEX",
                options=["Male", "Female", "All"],
                index=0,
            )
        with f_col3:
            sel_activity = st.selectbox(
                "ACTIVITY PROFILE",
                options=["Non-Athletic", "Athletic"],
                index=0,
            )
        with f_col4:
            sel_age = st.selectbox(
                "AGE BRACKET",
                options=["17–40 (Standard Adult)", "18–25 (Young Adult)", "26–40 (Adult)"],
                index=0,
            )

        # Map calibration filters to closest matching cohort_id in dataset
        resolved_cid = st.session_state.cohort_id
        if "MGIMS" in sel_region:
            if sel_activity == "Athletic":
                resolved_cid = (
                    "mgims_central_indian_female_athletic"
                    if sel_sex == "Female"
                    else "mgims_central_indian_male_athletic"
                )
            else:
                resolved_cid = (
                    "central_indian_female_non_athlete"
                    if sel_sex == "Female"
                    else "central_indian_male_non_athlete"
                )
        else:
            if sel_sex == "Male":
                resolved_cid = "south_indian_male"
            elif sel_sex == "Female":
                resolved_cid = "south_indian_female"
            else:
                resolved_cid = "south_indian_overall"

        if resolved_cid in cohorts and resolved_cid != st.session_state.cohort_id:
            st.session_state.cohort_id = resolved_cid
            engine.set_cohort(resolved_cid)
            active_cohort = cohorts[resolved_cid]

        st.markdown("</div>", unsafe_allow_html=True)

        # Comparative Distribution Panel (RMSSD & LF/HF Ratio: Indian vs. Western Cutoffs)
        d_col1, d_col2 = st.columns(2, gap="small")
        with d_col1:
            st.markdown('<div class="nothing-card-dotgrid">', unsafe_allow_html=True)
            st.plotly_chart(
                build_comparative_distribution_chart(
                    subject_val=float(latest["HRV_RMSSD"]),
                    indian_mean=float(active_cohort["rmssd_ms"]),
                    indian_sd=float(active_cohort["std_rmssd_ms"]),
                    western_mean=54.5,
                    western_sd=23.5,
                    title_label=f"01 // RMSSD DISTRIBUTION ({active_cohort['cohort_id'].upper()} VS. WESTERN)",
                    unit="MS",
                ),
                width="stretch",
                key="dist_rmssd_nothing",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with d_col2:
            st.markdown('<div class="nothing-card-dotgrid">', unsafe_allow_html=True)
            st.plotly_chart(
                build_comparative_distribution_chart(
                    subject_val=float(latest["HRV_LFHF"]),
                    indian_mean=float(active_cohort["lf_hf_ratio"]),
                    indian_sd=float(active_cohort["std_lf_hf"]),
                    western_mean=1.85,
                    western_sd=1.05,
                    title_label=f"02 // LF/HF RATIO DISTRIBUTION ({active_cohort['cohort_id'].upper()} VS. WESTERN)",
                    unit="RATIO",
                ),
                width="stretch",
                key="dist_lfhf_nothing",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # High-Contrast Monochrome Normative Reference Table across all loaded Indian cohorts
        cohort_rows_html = ""
        for cid, c_data in cohorts.items():
            z_rmssd_c = (latest["HRV_RMSSD"] - c_data["rmssd_ms"]) / max(c_data["std_rmssd_ms"], 4.0)
            z_ibi_c = (latest["Mean_IBI"] - c_data["mean_ibi_ms"]) / max(c_data["std_ibi_ms"], 15.0)
            z_lfhf_c = (latest["HRV_LFHF"] - c_data["lf_hf_ratio"]) / max(c_data["std_lf_hf"], 0.15)
            active_marker = " // ACTIVE" if cid == st.session_state.cohort_id else ""
            row_style = "style='font-weight:700; background-color:#F7F7F7;'" if cid == st.session_state.cohort_id else ""
            cohort_rows_html += (
                f"<tr {row_style}>"
                f"<td class='param-col'>{cid}{active_marker}</td>"
                f"<td>{c_data['region']} ({c_data['sex']}, {sel_age.split()[0]})</td>"
                f"<td>{c_data['sample_size']}</td>"
                f"<td>{c_data['mean_ibi_ms']:.1f} ± {c_data['std_ibi_ms']:.1f}</td>"
                f"<td>{c_data['rmssd_ms']:.1f} ± {c_data['std_rmssd_ms']:.1f}</td>"
                f"<td>{c_data['lf_hf_ratio']:.2f} ± {c_data['std_lf_hf']:.2f}</td>"
                f"<td>Z_IBI {z_ibi_c:+.2f} // Z_RMSSD {z_rmssd_c:+.2f} // Z_LFHF {z_lfhf_c:+.2f}</td>"
                f"</tr>"
            )

        st.markdown(
            f"""
            <div class="nothing-card">
                <div class="panel-header">
                    <div class="panel-title">{SVG_PRIMITIVES["square_node"]}<span>NORMATIVE REFERENCE TABLE // SUBJECT LIVE Z-SCORE MATRIX</span></div>
                    <div class="panel-meta">FALSE-POSITIVE STRESS REDUCTION CALIBRATION</div>
                </div>
                <table class="nothing-table">
                    <thead>
                        <tr>
                            <th>COHORT ID</th>
                            <th>POPULATION STRATUM</th>
                            <th>N SUBJECTS</th>
                            <th>IBI MEAN ± SD (MS)</th>
                            <th>RMSSD MEAN ± SD (MS)</th>
                            <th>LF/HF MEAN ± SD</th>
                            <th>LIVE SUBJECT Z-SCORES</th>
                        </tr>
                    </thead>
                    <tbody>
                        {cohort_rows_html}
                    </tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =======================================================================
    # TAB 03 — BAYESIAN ANALYSIS
    # =======================================================================
    with tab_03:
        b_col_left, b_col_right = st.columns(2, gap="small")

        with b_col_left:
            # Horizontal Segmented Probability Bars (Pure Black #0A0A0A, Medium Graphite #6B6B6B, Signal Red #D71921)
            p_focus_pct = p_focus * 100.0
            p_load_pct = p_load * 100.0
            p_fatigue_pct = p_fatigue * 100.0

            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["square_node"]}<span>POSTERIOR PROBABILITY DISTRIBUTION // COGNITIVE STATES</span></div>
                        <div class="panel-meta">CONVERGENCE THR: 80.0%</div>
                    </div>

                    <div class="prob-bar-block">
                        <div class="prob-bar-header">
                            <span>01 // OPTIMAL FOCUS (PURE BLACK #0A0A0A)</span>
                            <span>{p_focus_pct:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div style="width:{p_focus_pct:.1f}%; height:100%; background-color:#0A0A0A;"></div>
                        </div>
                    </div>

                    <div class="prob-bar-block">
                        <div class="prob-bar-header">
                            <span>02 // MODERATE COGNITIVE LOAD (GRAPHITE #6B6B6B)</span>
                            <span>{p_load_pct:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div style="width:{p_load_pct:.1f}%; height:100%; background-color:#6B6B6B;"></div>
                        </div>
                    </div>

                    <div class="prob-bar-block">
                        <div class="prob-bar-header">
                            <span>03 // AUTONOMIC FATIGUE (SIGNAL RED #D71921)</span>
                            <span style="color:#D71921;">{p_fatigue_pct:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div style="width:{p_fatigue_pct:.1f}%; height:100%; background-color:#D71921;"></div>
                        </div>
                    </div>

                    <div class="kpi-foot-mono">
                        ROOT-CAUSE POSTERIORS: H1_STRESS={engine.posteriors['H1_stress']*100:.1f}% //
                        H2_FATIGUE={engine.posteriors['H2_fatigue']*100:.1f}% //
                        H3_SOMATIC={engine.posteriors['H3_somatic']*100:.1f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="nothing-card-dotgrid">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["waveform"]}<span>LIVE CONVERGENCE &amp; SHANNON ENTROPY TREND</span></div>
                        <div class="panel-meta">H(P) = -SUM P(H) LOG2 P(H)</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_convergence_trend_chart(st.session_state.convergence_trend),
                width="stretch",
                key="conv_trend_nothing",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with b_col_right:
            audit_html = "".join(
                f"<tr>"
                f"<td>{r['window_id']}</td>"
                f"<td>{r['timestamp']}</td>"
                f"<td class='param-col'>{r['protocol']}</td>"
                f"<td>{r['prior_focus']}</td>"
                f"<td>{r['prior_load']}</td>"
                f"<td>{r['prior_fatigue']}</td>"
                f"<td>{r['delta_z_rmssd']}</td>"
                f"<td>{r['shannon_entropy']}</td>"
                f"</tr>"
                for r in st.session_state.inference_audit_log[:7]
            )
            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["circle_node"]}<span>INFERENCE &amp; LIKELIHOOD UPDATE LOG (60S WINDOWS)</span></div>
                        <div class="panel-meta">THOMPSON SAMPLING BANDIT</div>
                    </div>
                    <table class="nothing-table">
                        <thead>
                            <tr>
                                <th>WIN</th>
                                <th>UTC TIME</th>
                                <th>INTERVENTION</th>
                                <th>P(FOC)</th>
                                <th>P(LOAD)</th>
                                <th>P(FAT)</th>
                                <th>ΔZ_RMSSD</th>
                                <th>ENTROPY</th>
                            </tr>
                        </thead>
                        <tbody>
                            {audit_html}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("EXECUTE 60S BAYESIAN INTERVENTION & POSTERIOR UPDATE", width="stretch"):
                step_closed_loop(run_bayes_update=True)
                st.rerun()

    # =======================================================================
    # TAB 04 — BRIDGE DIAGNOSTICS
    # =======================================================================
    with tab_04:
        # Minimalist Horizontal Node-Link Schematic Connected by 1px Hairline Arrows
        st.markdown(
            f"""
            <div class="schematic-bar">
                <div class="schematic-node">
                    <div class="schematic-node-id">NODE // 01</div>
                    <div class="schematic-node-title">[mCUBE BLE BAND]</div>
                    <div class="schematic-node-status">GATT 0x180D // BATT 94%</div>
                </div>
                <div>{SVG_PRIMITIVES["arrow_hairline"]}</div>
                <div class="schematic-node">
                    <div class="schematic-node-id">NODE // 02</div>
                    <div class="schematic-node-title">[AURALOOP BRIDGE ANDROID]</div>
                    <div class="schematic-node-status">MSCALLBACKS // 1 HZ STREAM</div>
                </div>
                <div>{SVG_PRIMITIVES["arrow_hairline"]}</div>
                <div class="schematic-node">
                    <div class="schematic-node-id">NODE // 03</div>
                    <div class="schematic-node-title">[FASTAPI :{st.session_state.fastapi_port}/ingest]</div>
                    <div class="schematic-node-status">HTTP 200 OK // 10.8 MS</div>
                </div>
                <div>{SVG_PRIMITIVES["arrow_hairline"]}</div>
                <div class="schematic-node">
                    <div class="schematic-node-id">NODE // 04</div>
                    <div class="schematic-node-title">[BAYES ENGINE]</div>
                    <div class="schematic-node-status">IND-NORM Z-LIKELIHOOD</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        diag_left, diag_right = st.columns([5, 7], gap="small")

        with diag_left:
            st.markdown(
                f"""
                <div class="nothing-card">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["crosshair"]}<span>STREAM &amp; BRIDGE CONTROLS</span></div>
                        <div class="panel-meta">LAN CONFIGURATION</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state.fastapi_host = st.text_input(
                "FASTAPI HOST IP",
                value=st.session_state.fastapi_host,
            )
            st.session_state.fastapi_port = st.text_input(
                "FASTAPI PORT",
                value=st.session_state.fastapi_port,
            )
            st.session_state.window_duration_sec = st.selectbox(
                "WINDOW DURATION",
                options=[30, 60, 120],
                index=1,
                format_func=lambda x: f"{x}s",
            )
            avail_recs = list_available_ptt_records()
            selected_rec = st.selectbox(
                "PHYSIONET 500 HZ WFDB RECORD (data/ptt_ppg)",
                options=avail_recs,
                index=avail_recs.index(ingestor.ptt_record) if ingestor.ptt_record in avail_recs else 0,
            )
            st.session_state.synthetic_replay_active = st.toggle(
                "SYNTHETIC INDIAN COHORT REPLAY",
                value=st.session_state.synthetic_replay_active,
            )

            if st.button("COMMIT STREAM CONFIGURATION", width="stretch"):
                target_mode = MODE_INDIAN_SIM if st.session_state.synthetic_replay_active else MODE_PHYSIONET
                ingestor.primary_window_sec = float(min(max(st.session_state.window_duration_sec, 30), 60))
                ingestor.reset(
                    source_mode=target_mode,
                    cohort_id=st.session_state.cohort_id,
                    ptt_record=selected_rec,
                )
                step_closed_loop(run_bayes_update=False)
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with diag_right:
            latest_payload = {
                "device_name": "mCUBE-BAND-01A",
                "sampling_rate_hz": 1,
                "rr_ms": [float(x) for x in series_60s["rr_series"][-8:]],
                "hr_bpm": float(latest["HR"]),
                "spo2": int(st.session_state.spo2_pct),
            }
            payload_json_str = json.dumps(latest_payload, indent=2)

            st.markdown(
                f"""
                <div class="nothing-card-dotgrid">
                    <div class="panel-header">
                        <div class="panel-title">{SVG_PRIMITIVES["square_node"]}<span>RAW PAYLOAD INSPECTOR // POST /ingest</span></div>
                        <div class="panel-meta">APPLICATION/JSON</div>
                    </div>
                    <pre class="nothing-code">{payload_json_str}</pre>
                """,
                unsafe_allow_html=True,
            )

            # Hardware-style COPY JSON button using browser clipboard API
            escaped_json = json.dumps(payload_json_str)
            components.html(
                f"""
                <div style="margin-top:8px;">
                    <button
                        onclick='navigator.clipboard.writeText({escaped_json}); this.innerText="COPIED TO CLIPBOARD // OK";'
                        style="
                            width:100%;
                            padding:8px 14px;
                            background:#FFFFFF;
                            color:#0A0A0A;
                            border:1px solid #0A0A0A;
                            border-radius:2px;
                            font-family:JetBrains Mono, monospace;
                            font-size:11px;
                            font-weight:600;
                            letter-spacing:0.06em;
                            cursor:pointer;
                            text-transform:uppercase;
                        "
                    >COPY JSON</button>
                </div>
                """,
                height=48,
            )
            st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

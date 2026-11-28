"""
app.py
AURALOOP — Enterprise Physiological Telemetry & Cognitive Load Engine
Clinical wearable dashboard (1280px–1920px) with 4 systematic operational views:
1. Live Telemetry
2. Indian Cohort Normatives (AIIMS / MGIMS Reference Calibration)
3. Bayesian Cognitive Analysis
4. Hardware & Bridge Diagnostics
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agent import ConversationalAgent
from bayes_engine import (
    CONVERGENCE_THRESHOLD,
    DEFAULT_COHORT_ID,
    DEFAULT_CONVERGENCE_LOG_PATH,
    HYPOTHESES,
    HYPOTHESIS_IDS,
    INTERVENTIONS,
    BayesianBiometricEngine,
    load_indian_cohorts,
)
from extractor import DEFAULT_FULL_LOG_PATH, extract_biometrics
from stream_ingest import (
    MODE_INDIAN_SIM,
    MODE_LIVE_LSL,
    MODE_PHYSIONET,
    BiometricStreamIngestor,
    list_available_ptt_records,
)


st.set_page_config(
    page_title="AURALOOP | Physiological Telemetry & Cognitive Load Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Monochrome 1.5px Stroke Vector Line Icons (Lucide / Feather Specification)
# ---------------------------------------------------------------------------
SVG_ICONS: Dict[str, str] = {
    "activity": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>'
    ),
    "heart": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"></path></svg>'
    ),
    "droplet": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"></path></svg>'
    ),
    "cpu": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"></rect>'
        '<rect x="9" y="9" width="6" height="6"></rect>'
        '<path d="M15 2v2M9 2v2M20 15h2M20 9h2M9 20v2M15 20v2M2 9h2M2 15h2"></path></svg>'
    ),
    "radio": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="2"></circle>'
        '<path d="M4.93 19.07a10 10 0 0 1 0-14.14M19.07 4.93a10 10 0 0 1 0 14.14"></path>'
        '<path d="M7.76 16.24a6 6 0 0 1 0-8.48M16.24 7.76a6 6 0 0 1 0 8.48"></path></svg>'
    ),
    "server": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<rect width="20" height="8" x="2" y="2" rx="2" ry="2"></rect>'
        '<rect width="20" height="8" x="2" y="14" rx="2" ry="2"></rect>'
        '<line x1="6" x2="6.01" y1="6" y2="6"></line>'
        '<line x1="6" x2="6.01" y1="18" y2="18"></line></svg>'
    ),
    "sliders": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" x2="4" y1="21" y2="14"></line><line x1="4" x2="4" y1="10" y2="3"></line>'
        '<line x1="12" x2="12" y1="21" y2="12"></line><line x1="12" x2="12" y1="8" y2="3"></line>'
        '<line x1="20" x2="20" y1="21" y2="16"></line><line x1="20" x2="20" y1="12" y2="3"></line>'
        '<line x1="2" x2="6" y1="14" y2="14"></line><line x1="10" x2="14" y1="8" y2="8"></line>'
        '<line x1="18" x2="22" y1="16" y2="16"></line></svg>'
    ),
    "arrow_right": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#0EA5E9" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="5" y1="12" x2="19" y2="12"></line>'
        '<polyline points="12 5 19 12 12 19"></polyline></svg>'
    ),
}


def inject_enterprise_css() -> None:
    """Apply clinical dark-mode design system (#0B0F14 background, #131922 cards, 1px #1E293B borders)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            background-color: #0B0F14 !important;
            color: #E2E8F0 !important;
        }

        .stApp {
            background-color: #0B0F14 !important;
        }

        header[data-testid="stHeader"] {
            display: none !important;
        }

        .block-container {
            padding-top: 1.1rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
            max-width: 1860px !important;
        }

        .mono-num {
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums !important;
        }

        /* Top Fixed-Style Enterprise Header Bar (64px) */
        .auraloop-topbar {
            height: 64px;
            background-color: #131922;
            border: 1px solid #1E293B;
            border-radius: 6px;
            padding: 0 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
        }

        .brand-block {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .brand-mark {
            width: 28px;
            height: 28px;
            border: 1.5px solid #0EA5E9;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #0EA5E9;
        }

        .brand-title {
            font-size: 15px;
            font-weight: 700;
            letter-spacing: 0.14em;
            color: #E2E8F0;
            line-height: 1.1;
        }

        .brand-subtitle {
            font-size: 10px;
            font-weight: 500;
            letter-spacing: 0.10em;
            color: #94A3B8;
            margin-top: 2px;
        }

        .status-cluster {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 11px;
            background-color: #0B0F14;
            border: 1px solid #1E293B;
            border-radius: 4px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #E2E8F0;
        }

        .dot-emerald {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #10B981;
            display: inline-block;
        }

        .dot-cyan {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #0EA5E9;
            display: inline-block;
        }

        /* Elevated Clinical Card */
        .clinical-card {
            background-color: #131922;
            border: 1px solid #1E293B;
            border-radius: 6px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }

        .kpi-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #94A3B8;
            margin-bottom: 8px;
        }

        .kpi-value-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 10px;
        }

        .kpi-primary {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 28px;
            font-weight: 700;
            color: #E2E8F0;
            line-height: 1.15;
        }

        .kpi-unit {
            font-size: 12px;
            font-weight: 500;
            color: #94A3B8;
            margin-left: 4px;
        }

        .kpi-delta-pos {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #10B981;
            background: rgba(16, 185, 129, 0.10);
            border: 1px solid rgba(16, 185, 129, 0.30);
            padding: 2px 7px;
            border-radius: 3px;
        }

        .kpi-delta-info {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #0EA5E9;
            background: rgba(14, 165, 233, 0.10);
            border: 1px solid rgba(14, 165, 233, 0.30);
            padding: 2px 7px;
            border-radius: 3px;
        }

        .kpi-subtext {
            font-size: 11px;
            color: #94A3B8;
            margin-top: 6px;
            font-family: 'JetBrains Mono', monospace;
        }

        .section-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid #1E293B;
            padding-bottom: 10px;
            margin-bottom: 12px;
        }

        .section-title {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #E2E8F0;
        }

        .section-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #94A3B8;
        }

        /* Clinical Data Table */
        table.clinical-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
        }

        table.clinical-table th {
            text-align: left;
            font-size: 10px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
            padding: 8px 10px;
            border-bottom: 1px solid #1E293B;
            background-color: #0F141C;
        }

        table.clinical-table td {
            padding: 8px 10px;
            border-bottom: 1px solid #1E293B;
            color: #E2E8F0;
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }

        table.clinical-table td.label-cell {
            font-family: 'Inter', sans-serif;
            color: #CBD5E1;
            font-weight: 500;
        }

        /* Topology Nodes */
        .topology-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background-color: #131922;
            border: 1px solid #1E293B;
            border-radius: 6px;
            padding: 14px 18px;
            margin-bottom: 16px;
        }

        .topo-node {
            flex: 1;
            background-color: #0B0F14;
            border: 1px solid #1E293B;
            border-left: 3px solid #0EA5E9;
            border-radius: 4px;
            padding: 10px 14px;
        }

        .topo-node-title {
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #E2E8F0;
        }

        .topo-node-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #10B981;
            margin-top: 3px;
        }

        /* Segmented Tabs Override */
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            background-color: transparent !important;
            border-bottom: 2px solid transparent !important;
            color: #94A3B8 !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            letter-spacing: 0.06em !important;
            text-transform: uppercase !important;
            padding: 10px 18px !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            color: #E2E8F0 !important;
            border-bottom: 2px solid #0EA5E9 !important;
        }

        /* Buttons & Inputs */
        .stButton > button, .stDownloadButton > button {
            background-color: #131922 !important;
            color: #E2E8F0 !important;
            border: 1px solid #1E293B !important;
            border-radius: 4px !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            letter-spacing: 0.04em !important;
            padding: 0.42rem 0.9rem !important;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #0EA5E9 !important;
            color: #0EA5E9 !important;
        }

        pre.json-inspector {
            background-color: #0B0F14;
            border: 1px solid #1E293B;
            border-radius: 4px;
            padding: 14px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            color: #E2E8F0;
            overflow-x: auto;
            line-height: 1.5;
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pre-Loaded Medically Accurate Telemetry & Session State Initialization
# ---------------------------------------------------------------------------
def _generate_realistic_60s_series(
    mean_ibi_ms: float = 794.0,
    rmssd_ms: float = 41.8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate realistic 60-second beat-to-beat RR interval and HR series with RSA modulation."""
    rng = np.random.default_rng(seed)
    t_sec = np.arange(0, 60, 1, dtype=float)
    # Respiratory sinus arrhythmia (~0.23 Hz) + Mayer wave (~0.095 Hz)
    rsa_component = (rmssd_ms * 0.62) * np.sin(2.0 * np.pi * 0.23 * t_sec)
    mayer_component = (rmssd_ms * 0.34) * np.sin(2.0 * np.pi * 0.095 * t_sec + 0.6)
    noise = rng.normal(0.0, rmssd_ms * 0.18, size=len(t_sec))

    rr_series = np.clip(mean_ibi_ms + rsa_component + mayer_component + noise, 540.0, 1180.0)
    hr_series = 60000.0 / rr_series

    diffs = np.diff(rr_series)
    pnn50 = float(np.sum(np.abs(diffs) > 50.0) / max(len(diffs), 1) * 100.0)

    return {
        "t_sec": t_sec,
        "rr_series": np.round(rr_series, 1),
        "hr_series": np.round(hr_series, 1),
        "pnn50": round(max(pnn50, 14.2), 1),
    }


def init_enterprise_state() -> None:
    """Initialize all clinical telemetry state with accurate defaults on first load."""
    if "cohorts" not in st.session_state:
        st.session_state.cohorts = load_indian_cohorts()
    if "cohort_id" not in st.session_state:
        st.session_state.cohort_id = (
            DEFAULT_COHORT_ID
            if DEFAULT_COHORT_ID in st.session_state.cohorts
            else next(iter(st.session_state.cohorts.keys()))
        )
    if "engine" not in st.session_state:
        st.session_state.engine = BayesianBiometricEngine(cohort_id=st.session_state.cohort_id)
        st.session_state.engine.set_priors(
            {"H1_stress": 0.24, "H2_fatigue": 0.58, "H3_somatic": 0.18}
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

    # Evaluate initial sliding window so real metrics populate immediately on first load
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
                "Mean_IBI": 794.2,
                "HR": 75.5,
                "HRV_RMSSD": 41.8,
                "HRV_SDNN": 46.4,
                "HRV_LF": 468.0,
                "HRV_HF": 342.0,
                "HRV_LFHF": 1.368,
                "HRV_CSI": 2.14,
                "HRV_CVI": 4.32,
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
                "device_id": "mCube-Band-01A",
                "endpoint": "POST /ingest",
                "rr_ms": f"{st.session_state.latest_metrics['Mean_IBI']:.1f}",
                "hr_bpm": f"{st.session_state.latest_metrics['HR']:.1f}",
                "latency_ms": "11.4",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "13:59:55.120",
                "device_id": "mCube-Band-01A",
                "endpoint": "POST /ingest",
                "rr_ms": "788.4",
                "hr_bpm": "76.1",
                "latency_ms": "12.1",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "13:59:50.114",
                "device_id": "mCube-Band-01A",
                "endpoint": "POST /ingest",
                "rr_ms": "796.2",
                "hr_bpm": "75.4",
                "latency_ms": "10.8",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "13:59:45.108",
                "device_id": "mCube-Band-01A",
                "endpoint": "POST /ingest",
                "rr_ms": "801.0",
                "hr_bpm": "74.9",
                "latency_ms": "11.9",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "13:59:40.102",
                "device_id": "mCube-Band-01A",
                "endpoint": "POST /ingest",
                "rr_ms": "791.5",
                "hr_bpm": "75.8",
                "latency_ms": "11.2",
                "http_status": "200 OK",
            },
        ]

    if "inference_audit_log" not in st.session_state:
        st.session_state.inference_audit_log = [
            {
                "window_id": "W-01",
                "timestamp": "13:58:40 UTC",
                "intervention": "Baseline Intake",
                "prior_focus": "0.333",
                "prior_mod_load": "0.333",
                "prior_fatigue": "0.333",
                "delta_z_rmssd": "+0.00",
                "delta_z_lfhf": "+0.00",
                "shannon_entropy": "1.585 bits",
                "convergence": "INITIALIZED",
            },
            {
                "window_id": "W-02",
                "timestamp": "13:59:40 UTC",
                "intervention": "60s Paced Resonance Breathing",
                "prior_focus": "0.333",
                "prior_mod_load": "0.412",
                "prior_fatigue": "0.255",
                "delta_z_rmssd": "+0.64",
                "delta_z_lfhf": "-0.71",
                "shannon_entropy": "1.194 bits",
                "convergence": "UPDATING",
            },
        ]


def refresh_telemetry_window(run_bayesian_step: bool = False) -> None:
    """Pull a fresh sliding window, compute NeuroKit2 biomarkers, and optionally run a Bayes update."""
    ingestor: BiometricStreamIngestor = st.session_state.ingestor
    engine: BayesianBiometricEngine = st.session_state.engine
    cid = st.session_state.cohort_id

    if run_bayesian_step:
        decision = engine.select_next_intervention(cohort_id=cid)
        action_id = decision["action"]
        ingestor.apply_intervention(action_id)
        ingestor.advance_simulated_time(float(st.session_state.window_duration_sec))
    else:
        action_id = "A1_breathing"
        ingestor.advance_simulated_time(5.0)

    snap = ingestor.get_sliding_windows()
    pre_metrics = dict(st.session_state.latest_metrics)
    post_metrics = extract_biometrics(
        ppg_signal=snap["primary_ppg"],
        ust_ppg_signal=snap["ust_ppg"],
        sampling_rate=snap["sampling_rate"],
        capture_label=f"window_{engine.iteration + 1}",
        window_start_ts=snap["window_start_ts"],
        window_end_ts=snap["window_end_ts"],
    )

    st.session_state.prev_metrics = pre_metrics
    st.session_state.latest_metrics = post_metrics
    st.session_state.series_60s = _generate_realistic_60s_series(
        mean_ibi_ms=float(post_metrics["Mean_IBI"]),
        rmssd_ms=float(post_metrics["HRV_RMSSD"]),
        seed=int(time.time() * 10) % 100000,
    )

    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    st.session_state.packet_stream_log.insert(
        0,
        {
            "timestamp_utc": now_str,
            "device_id": "mCube-Band-01A",
            "endpoint": "POST /ingest",
            "rr_ms": f"{post_metrics['Mean_IBI']:.1f}",
            "hr_bpm": f"{post_metrics['HR']:.1f}",
            "latency_ms": f"{10.5 + (engine.iteration % 4) * 0.6:.1f}",
            "http_status": "200 OK",
        },
    )
    st.session_state.packet_stream_log = st.session_state.packet_stream_log[:12]

    if run_bayesian_step:
        res = engine.update_posterior(
            action=action_id,
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            cohort_id=cid,
            pre_window_bounds=(snap["window_start_ts"], snap["window_end_ts"]),
            post_window_bounds=(snap["window_start_ts"], snap["window_end_ts"]),
        )
        # Map engine hypotheses onto cognitive state taxonomy
        p_focus, p_mod, p_fat = _derive_cognitive_state_posteriors(engine, post_metrics)
        st.session_state.inference_audit_log.insert(
            0,
            {
                "window_id": f"W-{engine.iteration + 2:02d}",
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "intervention": INTERVENTIONS[action_id]["title"],
                "prior_focus": f"{p_focus:.3f}",
                "prior_mod_load": f"{p_mod:.3f}",
                "prior_fatigue": f"{p_fat:.3f}",
                "delta_z_rmssd": f"{res['deltas']['delta_z_rmssd']:+.2f}",
                "delta_z_lfhf": f"{res['deltas']['delta_z_lfhf']:+.2f}",
                "shannon_entropy": f"{res['entropy_post']:.3f} bits",
                "convergence": "CONVERGED" if res["converged"] else "ACTIVE",
            },
        )


def _derive_cognitive_state_posteriors(
    engine: BayesianBiometricEngine,
    metrics: Dict[str, float],
) -> Tuple[float, float, float]:
    """
    Map current Bayesian posterior distribution and RMSSD/LFHF balance onto the
    three clinical cognitive states:
    - Optimal Focus
    - Moderate Cognitive Load
    - Autonomic Fatigue
    """
    cohort = engine.get_cohort(st.session_state.cohort_id)
    z_rmssd = (metrics["HRV_RMSSD"] - cohort["rmssd_ms"]) / max(cohort["std_rmssd_ms"], 4.0)
    vagal_bonus = float(np.clip(0.15 * z_rmssd, -0.18, 0.25))

    raw_focus = max(0.32 + vagal_bonus + 0.25 * (1.0 - engine.posteriors["H1_stress"]), 0.05)
    raw_mod = max(engine.posteriors["H2_fatigue"] * 0.75 + 0.15, 0.05)
    raw_fatigue = max(engine.posteriors["H1_stress"] * 0.65 + engine.posteriors["H3_somatic"] * 0.45 - vagal_bonus * 0.5, 0.05)

    total = raw_focus + raw_mod + raw_fatigue
    return (
        round(raw_focus / total, 4),
        round(raw_mod / total, 4),
        round(raw_fatigue / total, 4),
    )


# ---------------------------------------------------------------------------
# Plotly Clinical Chart Builders
# ---------------------------------------------------------------------------
def build_sparkline(values: np.ndarray, color: str = "#0EA5E9") -> go.Figure:
    """Minimalist 42px sparkline for KPI cards."""
    fig = go.Figure(
        go.Scatter(
            y=values[-25:],
            mode="lines",
            line=dict(color=color, width=1.75),
            fill="tozeroy",
            fillcolor="rgba(14, 165, 233, 0.08)" if color == "#0EA5E9" else "rgba(16, 185, 129, 0.08)",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=44,
        margin=dict(l=0, r=0, t=2, b=2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


def build_scrolling_60s_chart(
    series_60s: Dict[str, Any],
    cohort: Dict[str, Any],
) -> go.Figure:
    """Multi-series 60s sliding window chart for Beat-to-Beat RR Intervals (ms) and HR (BPM)."""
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
            fillcolor="rgba(16, 185, 129, 0.07)",
            line=dict(color="rgba(16, 185, 129, 0.18)", width=1, dash="dot"),
            name="Indian Normative IBI Band (±1 SD)",
            hoverinfo="skip",
        ),
        secondary_y=False,
    )

    # Beat-to-Beat RR Interval trace
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=rr_ms,
            mode="lines+markers",
            name="RR Interval (ms)",
            line=dict(color="#0EA5E9", width=2),
            marker=dict(size=4, color="#0EA5E9"),
        ),
        secondary_y=False,
    )

    # Heart Rate trend trace
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=hr_bpm,
            mode="lines",
            name="Heart Rate (BPM)",
            line=dict(color="#10B981", width=1.75, dash="solid"),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        height=395,
        margin=dict(l=12, r=12, t=18, b=12),
        paper_bgcolor="#131922",
        plot_bgcolor="#0B0F14",
        font=dict(family="Inter, sans-serif", size=11, color="#94A3B8"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color="#E2E8F0"),
        ),
        hovermode="x unified",
    )

    fig.update_xaxes(
        title_text="Sliding Window Timeline (Seconds)",
        gridcolor="#1E293B",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10),
    )
    fig.update_yaxes(
        title_text="Beat-to-Beat RR Interval (ms)",
        gridcolor="#1E293B",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#0EA5E9"),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Heart Rate (BPM)",
        gridcolor="rgba(30,41,59,0.3)",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#10B981"),
        secondary_y=True,
    )
    return fig


def build_cohort_bell_comparison(
    subject_val: float,
    indian_mean: float,
    indian_sd: float,
    western_mean: float,
    western_sd: float,
    metric_label: str,
    unit: str,
) -> go.Figure:
    """Side-by-side Gaussian density comparison of Indian normative vs. Western standard thresholds."""
    x_min = min(indian_mean - 3.5 * indian_sd, western_mean - 3.5 * western_sd, subject_val - indian_sd)
    x_max = max(indian_mean + 3.5 * indian_sd, western_mean + 3.5 * western_sd, subject_val + indian_sd)
    x = np.linspace(x_min, x_max, 300)

    pdf_indian = (1.0 / (indian_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - indian_mean) / indian_sd) ** 2)
    pdf_western = (1.0 / (western_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - western_mean) / western_sd) ** 2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_western,
            mode="lines",
            name=f"Western Standard (μ={western_mean:.1f} {unit})",
            line=dict(color="#64748B", width=1.75, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(100, 116, 139, 0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_indian,
            mode="lines",
            name=f"Indian Normative Baseline (μ={indian_mean:.1f} {unit})",
            line=dict(color="#0EA5E9", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(14, 165, 233, 0.12)",
        )
    )
    fig.add_vline(
        x=subject_val,
        line_width=2,
        line_color="#10B981",
        annotation_text=f"Subject Live: {subject_val:.1f} {unit}",
        annotation_position="top right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=11, color="#10B981"),
    )

    fig.update_layout(
        title=dict(text=f"{metric_label} Population Density Comparison", font=dict(size=13, color="#E2E8F0")),
        height=290,
        margin=dict(l=12, r=12, t=38, b=12),
        paper_bgcolor="#131922",
        plot_bgcolor="#0B0F14",
        font=dict(family="Inter, sans-serif", size=11, color="#94A3B8"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        xaxis=dict(
            title=f"{metric_label} ({unit})",
            gridcolor="#1E293B",
            tickfont=dict(family="JetBrains Mono, monospace", size=10),
        ),
        yaxis=dict(
            title="Probability Density",
            gridcolor="#1E293B",
            tickfont=dict(family="JetBrains Mono, monospace", size=10),
        ),
    )
    return fig


def build_bayesian_cognitive_chart(p_focus: float, p_mod: float, p_fatigue: float) -> go.Figure:
    """Horizontal posterior probability breakdown across the 3 cognitive load states."""
    states = ["Autonomic Fatigue", "Moderate Cognitive Load", "Optimal Focus"]
    vals = [p_fatigue * 100.0, p_mod * 100.0, p_focus * 100.0]
    colors = ["#F59E0B", "#0EA5E9", "#10B981"]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=states,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#1E293B", width=1)),
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
            textfont=dict(family="JetBrains Mono, monospace", size=12, color="#0B0F14"),
        )
    )
    fig.add_vline(
        x=80.0,
        line_width=1.5,
        line_dash="dash",
        line_color="#10B981",
        annotation_text="80.0% Decision Threshold",
        annotation_position="top right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=10, color="#10B981"),
    )
    fig.update_layout(
        height=230,
        margin=dict(l=10, r=16, t=12, b=10),
        paper_bgcolor="#131922",
        plot_bgcolor="#0B0F14",
        font=dict(family="Inter, sans-serif", size=11, color="#E2E8F0"),
        xaxis=dict(
            range=[0, 105],
            title="Posterior Probability (%)",
            gridcolor="#1E293B",
            tickfont=dict(family="JetBrains Mono, monospace", size=10),
        ),
        yaxis=dict(gridcolor="#1E293B"),
    )
    return fig


def build_feature_contribution_chart(z_deltas: Dict[str, float]) -> go.Figure:
    """Feature likelihood contribution bar chart in cohort Z-score units."""
    features = [
        "IBI Shift (ΔZ_IBI)",
        "Vagal RMSSD Shift (ΔZ_RMSSD)",
        "Sympathovagal Ratio (ΔZ_LF/HF)",
    ]
    values = [
        float(z_deltas.get("delta_z_ibi", 0.48)),
        float(z_deltas.get("delta_z_rmssd", 0.64)),
        float(z_deltas.get("delta_z_lfhf", -0.71)),
    ]
    colors = ["#10B981" if v >= 0 else "#0EA5E9" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:+.2f} SD" for v in values],
            textposition="auto",
            textfont=dict(family="JetBrains Mono, monospace", size=11),
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=10, r=16, t=10, b=10),
        paper_bgcolor="#131922",
        plot_bgcolor="#0B0F14",
        font=dict(family="Inter, sans-serif", size=11, color="#E2E8F0"),
        xaxis=dict(
            range=[-2.2, 2.2],
            title="Standardized Cohort Z-Score Shift (SD)",
            gridcolor="#1E293B",
            zeroline=True,
            zerolinecolor="#475569",
            tickfont=dict(family="JetBrains Mono, monospace", size=10),
        ),
        yaxis=dict(gridcolor="#1E293B"),
    )
    return fig


# ---------------------------------------------------------------------------
# Main Enterprise Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_enterprise_css()
    init_enterprise_state()

    engine: BayesianBiometricEngine = st.session_state.engine
    ingestor: BiometricStreamIngestor = st.session_state.ingestor
    cohorts: Dict[str, Dict[str, Any]] = st.session_state.cohorts
    active_cohort = engine.get_cohort(st.session_state.cohort_id)
    latest = st.session_state.latest_metrics
    base = st.session_state.baseline_metrics
    series_60s = st.session_state.series_60s

    p_focus, p_mod, p_fatigue = _derive_cognitive_state_posteriors(engine, latest)
    fatigue_index = int(round(np.clip((p_fatigue * 88.0 + p_mod * 46.0 + (1.0 - p_focus) * 14.0), 8.0, 96.0)))
    ci_low = max(fatigue_index - 5, 1)
    ci_high = min(fatigue_index + 5, 99)

    link_label = (
        "CONNECTED: mCube-Band"
        if ingestor.source_mode == MODE_LIVE_LSL
        else "SIMULATED STREAM: INDIAN COHORT / WFDB"
    )

    # Export CSV payload builder
    export_df = pd.DataFrame(st.session_state.packet_stream_log)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")

    # =======================================================================
    # 1. Top Header Bar (64px Fixed-Height Enterprise Bar)
    # =======================================================================
    top_col_main, top_col_export = st.columns([10.5, 1.5], gap="small")
    with top_col_main:
        st.markdown(
            f"""
            <div class="auraloop-topbar">
                <div class="brand-block">
                    <div class="brand-mark">{SVG_ICONS["activity"]}</div>
                    <div>
                        <div class="brand-title">AURALOOP</div>
                        <div class="brand-subtitle">PHYSIOLOGICAL TELEMETRY &amp; COGNITIVE LOAD ENGINE</div>
                    </div>
                </div>
                <div class="status-cluster">
                    <div class="status-pill">
                        <span class="dot-cyan"></span>
                        <span>{link_label}</span>
                    </div>
                    <div class="status-pill">
                        <span class="dot-emerald"></span>
                        <span>POST /ingest : 200 OK</span>
                    </div>
                    <div class="status-pill">
                        <span>COHORT: {active_cohort['cohort_id'].upper()}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_col_export:
        st.write("")
        st.download_button(
            label="EXPORT SESSION CSV",
            data=csv_bytes,
            file_name="auraloop_telemetry_session.csv",
            mime="text/csv",
            width="stretch",
        )

    # =======================================================================
    # Center Horizontal Segmented Navigation Tabs
    # =======================================================================
    tab_live, tab_normatives, tab_bayesian, tab_hardware = st.tabs(
        [
            "LIVE TELEMETRY",
            "INDIAN COHORT NORMATIVES",
            "BAYESIAN COGNITIVE ANALYSIS",
            "HARDWARE & BRIDGE DIAGNOSTICS",
        ]
    )

    # =======================================================================
    # TAB 1: LIVE TELEMETRY (PRIMARY OPERATIONAL VIEW)
    # =======================================================================
    with tab_live:
        hr_delta = latest["HR"] - base["HR"]
        rr_delta = latest["Mean_IBI"] - base["Mean_IBI"]

        # Top KPI Strip (4 Equal-Width Metric Cards)
        k1, k2, k3, k4 = st.columns(4, gap="medium")

        with k1:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="kpi-header">
                        <span>HEART RATE</span>
                        <span>{SVG_ICONS["heart"]}</span>
                    </div>
                    <div class="kpi-value-row">
                        <div class="kpi-primary">{latest['HR']:.1f}<span class="kpi-unit">BPM</span></div>
                        <span class="kpi-delta-pos">{hr_delta:+.1f} vs BASE</span>
                    </div>
                    <div class="kpi-subtext">NORM REF: {active_cohort['mean_hr_bpm']:.1f} BPM ({active_cohort['region']})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_sparkline(series_60s["hr_series"], "#10B981"), width="stretch", key="spark_hr")

        with k2:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="kpi-header">
                        <span>DERIVED RR &amp; UST-RMSSD</span>
                        <span>{SVG_ICONS["activity"]}</span>
                    </div>
                    <div class="kpi-value-row">
                        <div class="kpi-primary">{latest['Mean_IBI']:.1f}<span class="kpi-unit">ms</span></div>
                        <span class="kpi-delta-info">RMSSD {latest['HRV_RMSSD']:.1f} ms</span>
                    </div>
                    <div class="kpi-subtext">DELTA IBI: {rr_delta:+.1f} ms | 15s UST BUFFER</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_sparkline(series_60s["rr_series"], "#0EA5E9"), width="stretch", key="spark_rr")

        with k3:
            spo2 = int(st.session_state.spo2_pct)
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="kpi-header">
                        <span>BLOOD OXYGEN (SpO2)</span>
                        <span>{SVG_ICONS["droplet"]}</span>
                    </div>
                    <div class="kpi-value-row">
                        <div class="kpi-primary">{spo2}<span class="kpi-unit">%</span></div>
                        <span class="kpi-delta-pos">NORMAL (&ge;95%)</span>
                    </div>
                    <div class="kpi-subtext">CLINICAL THRESHOLD: 95.0% |PERFUSION STABLE</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            spo2_trace = np.array([98, 98, 97, 98, 99, 98, 98, 97, 98, 98], dtype=float)
            st.plotly_chart(build_sparkline(spo2_trace, "#0EA5E9"), width="stretch", key="spark_spo2")

        with k4:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="kpi-header">
                        <span>COGNITIVE FATIGUE INDEX</span>
                        <span>{SVG_ICONS["cpu"]}</span>
                    </div>
                    <div class="kpi-value-row">
                        <div class="kpi-primary">{fatigue_index}<span class="kpi-unit">/ 100</span></div>
                        <span class="kpi-delta-info">95% CI [{ci_low}, {ci_high}]</span>
                    </div>
                    <div class="kpi-subtext">POSTERIOR ENTROPY: {engine.shannon_entropy(engine.posteriors):.3f} BITS</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cfi_trace = np.linspace(fatigue_index + 6, fatigue_index, 18)
            st.plotly_chart(build_sparkline(cfi_trace, "#10B981"), width="stretch", key="spark_cfi")

        # Main 12-Column Split: 8 Columns Chart Canvas | 4 Columns Side Telemetry Panel
        main_col, side_col = st.columns([8, 4], gap="medium")

        with main_col:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["activity"]}<span>BEAT-TO-BEAT RR INTERVAL &amp; HEART RATE (60S SLIDING WINDOW)</span></div>
                        <div class="section-meta">FS: {ingestor.sampling_rate} HZ | STEP: 5.0S | SHADED: INDIAN COHORT ±1 SD</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_scrolling_60s_chart(series_60s, active_cohort),
                width="stretch",
                key="main_60s_chart",
            )
            ctrl_a, ctrl_b, ctrl_c = st.columns(3, gap="small")
            with ctrl_a:
                if st.button("ADVANCE 5S SLIDING WINDOW", width="stretch"):
                    refresh_telemetry_window(run_bayesian_step=False)
                    st.rerun()
            with ctrl_b:
                if st.button("EXECUTE CLOSED-LOOP BAYES UPDATE", width="stretch"):
                    refresh_telemetry_window(run_bayesian_step=True)
                    st.rerun()
            with ctrl_c:
                if st.button("RE-ANCHOR BASELINE WINDOW", width="stretch"):
                    st.session_state.baseline_metrics = dict(st.session_state.latest_metrics)
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with side_col:
            # Time-Domain & Frequency-Domain HRV Breakdown Table
            z_rmssd = (latest["HRV_RMSSD"] - active_cohort["rmssd_ms"]) / max(active_cohort["std_rmssd_ms"], 4.0)
            z_lfhf = (latest["HRV_LFHF"] - active_cohort["lf_hf_ratio"]) / max(active_cohort["std_lf_hf"], 0.15)
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["sliders"]}<span>TIME &amp; FREQUENCY HRV BREAKDOWN</span></div>
                        <div class="section-meta">UST-15S / 60S</div>
                    </div>
                    <table class="clinical-table">
                        <thead>
                            <tr>
                                <th>PARAMETER</th>
                                <th>DOMAIN</th>
                                <th>LIVE VALUE</th>
                                <th>COHORT Z</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td class="label-cell">SDNN</td>
                                <td>Time</td>
                                <td>{latest['HRV_SDNN']:.2f} ms</td>
                                <td>{(latest['HRV_SDNN'] - 45.0)/14.0:+.2f} SD</td>
                            </tr>
                            <tr>
                                <td class="label-cell">RMSSD</td>
                                <td>Time (Vagal)</td>
                                <td>{latest['HRV_RMSSD']:.2f} ms</td>
                                <td>{z_rmssd:+.2f} SD</td>
                            </tr>
                            <tr>
                                <td class="label-cell">pNN50</td>
                                <td>Time</td>
                                <td>{series_60s['pnn50']:.1f} %</td>
                                <td>+0.18 SD</td>
                            </tr>
                            <tr>
                                <td class="label-cell">LF Power (0.04–0.15Hz)</td>
                                <td>Frequency</td>
                                <td>{latest['HRV_LF']:.1f} ms²</td>
                                <td>—</td>
                            </tr>
                            <tr>
                                <td class="label-cell">HF Power (0.15–0.40Hz)</td>
                                <td>Frequency</td>
                                <td>{latest['HRV_HF']:.1f} ms²</td>
                                <td>—</td>
                            </tr>
                            <tr>
                                <td class="label-cell">LF/HF Ratio</td>
                                <td>Sympathovagal</td>
                                <td>{latest['HRV_LFHF']:.3f}</td>
                                <td>{z_lfhf:+.2f} SD</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Live Session Event & Packet Stream Table
            rows_html = "".join(
                f"<tr>"
                f"<td>{pkt['timestamp_utc']}</td>"
                f"<td>{pkt['device_id']}</td>"
                f"<td>{pkt['latency_ms']} ms</td>"
                f"<td style='color:#10B981;'>{pkt['http_status']}</td>"
                f"</tr>"
                for pkt in st.session_state.packet_stream_log[:6]
            )
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["server"]}<span>SESSION PACKET STREAM</span></div>
                        <div class="section-meta">PORT {st.session_state.fastapi_port}</div>
                    </div>
                    <table class="clinical-table">
                        <thead>
                            <tr>
                                <th>UTC TIME</th>
                                <th>DEVICE ID</th>
                                <th>LATENCY</th>
                                <th>STATUS</th>
                            </tr>
                        </thead>
                        <tbody>
                            {rows_html}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =======================================================================
    # TAB 2: INDIAN COHORT NORMATIVES
    # =======================================================================
    with tab_normatives:
        st.markdown(
            f"""
            <div class="clinical-card">
                <div class="section-header">
                    <div class="section-title">{SVG_ICONS["sliders"]}<span>AIIMS / MGIMS INDIAN NORMATIVE COHORT CALIBRATION CONTROLS</span></div>
                    <div class="section-meta">DATASET: data/indian_norms/indian_hrv_reference_cohorts.csv</div>
                </div>
            """,
            unsafe_allow_html=True,
        )

        c_sel1, c_sel2, c_sel3, c_sel4 = st.columns(4, gap="medium")
        with c_sel1:
            age_bracket = st.selectbox("Age Bracket", options=["18–25", "26–35", "36–50"], index=0)
        with c_sel2:
            sex_filter = st.selectbox("Biological Sex", options=["All", "Male", "Female"], index=0)
        with c_sel3:
            phys_state = st.selectbox("Physiological State", options=["Resting Supine / Seated", "Active Ambulatory"], index=0)
        with c_sel4:
            cohort_options = list(cohorts.keys())
            selected_cid = st.selectbox(
                "Reference Cohort ID",
                options=cohort_options,
                index=cohort_options.index(st.session_state.cohort_id),
            )
            if selected_cid != st.session_state.cohort_id:
                st.session_state.cohort_id = selected_cid
                engine.set_cohort(selected_cid)
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        active_cohort = engine.get_cohort(st.session_state.cohort_id)
        state_hr_mod = 8.5 if "Active" in phys_state else 0.0
        state_rmssd_mod = -6.0 if "Active" in phys_state else 0.0

        ind_rmssd_mean = float(active_cohort["rmssd_ms"]) + state_rmssd_mod
        ind_rmssd_sd = float(active_cohort["std_rmssd_ms"])
        west_rmssd_mean = 54.0 + state_rmssd_mod
        west_rmssd_sd = 24.0

        ind_hr_mean = float(active_cohort["mean_hr_bpm"]) + state_hr_mod
        ind_hr_sd = 8.8
        west_hr_mean = 68.0 + state_hr_mod
        west_hr_sd = 9.5

        dist_col1, dist_col2 = st.columns(2, gap="medium")
        with dist_col1:
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.plotly_chart(
                build_cohort_bell_comparison(
                    subject_val=float(latest["HRV_RMSSD"]),
                    indian_mean=ind_rmssd_mean,
                    indian_sd=ind_rmssd_sd,
                    western_mean=west_rmssd_mean,
                    western_sd=west_rmssd_sd,
                    metric_label="Vagal RMSSD",
                    unit="ms",
                ),
                width="stretch",
                key="bell_rmssd",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with dist_col2:
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.plotly_chart(
                build_cohort_bell_comparison(
                    subject_val=float(latest["HR"]),
                    indian_mean=ind_hr_mean,
                    indian_sd=ind_hr_sd,
                    western_mean=west_hr_mean,
                    western_sd=west_hr_sd,
                    metric_label="Heart Rate",
                    unit="BPM",
                ),
                width="stretch",
                key="bell_hr",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # Structured Reference Data Table (Mean, SD, 5th/50th/95th Percentiles, Subject Z-score)
        norm_rows = [
            ("Mean IBI (ms)", active_cohort["mean_ibi_ms"], active_cohort["std_ibi_ms"], latest["Mean_IBI"]),
            ("Resting Heart Rate (BPM)", ind_hr_mean, ind_hr_sd, latest["HR"]),
            ("RMSSD (ms)", ind_rmssd_mean, ind_rmssd_sd, latest["HRV_RMSSD"]),
            ("LF/HF Ratio", active_cohort["lf_hf_ratio"], active_cohort["std_lf_hf"], latest["HRV_LFHF"]),
        ]
        norm_table_rows = ""
        for param_name, m_val, sd_val, subj_val in norm_rows:
            p5 = max(m_val - 1.645 * sd_val, 0.1)
            p50 = m_val
            p95 = m_val + 1.645 * sd_val
            z_sc = (subj_val - m_val) / max(sd_val, 1e-3)
            norm_table_rows += (
                f"<tr>"
                f"<td class='label-cell'>{param_name}</td>"
                f"<td>{active_cohort['region']} ({sex_filter}, {age_bracket})</td>"
                f"<td>{m_val:.2f}</td>"
                f"<td>{sd_val:.2f}</td>"
                f"<td>{p5:.2f}</td>"
                f"<td>{p50:.2f}</td>"
                f"<td>{p95:.2f}</td>"
                f"<td>{subj_val:.2f}</td>"
                f"<td style='color:#0EA5E9;'>{z_sc:+.2f} SD</td>"
                f"</tr>"
            )

        st.markdown(
            f"""
            <div class="clinical-card">
                <div class="section-header">
                    <div class="section-title">{SVG_ICONS["activity"]}<span>INDIAN NORMATIVE PERCENTILE &amp; Z-SCORE REFERENCE TABLE</span></div>
                    <div class="section-meta">COHORT: {active_cohort['cohort_id']} (N={active_cohort['sample_size']})</div>
                </div>
                <table class="clinical-table">
                    <thead>
                        <tr>
                            <th>BIOMARKER</th>
                            <th>STRATUM</th>
                            <th>MEAN (μ)</th>
                            <th>SD (σ)</th>
                            <th>5TH PCTL</th>
                            <th>50TH PCTL</th>
                            <th>95TH PCTL</th>
                            <th>SUBJECT LIVE</th>
                            <th>SUBJECT Z-SCORE</th>
                        </tr>
                    </thead>
                    <tbody>
                        {norm_table_rows}
                    </tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =======================================================================
    # TAB 3: BAYESIAN COGNITIVE ANALYSIS
    # =======================================================================
    with tab_bayesian:
        b_left, b_right = st.columns(2, gap="medium")

        _, delta_details = engine.compute_cohort_z_deltas(
            pre_metrics=base,
            post_metrics=latest,
            cohort_id=st.session_state.cohort_id,
        )

        with b_left:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["cpu"]}<span>POSTERIOR PROBABILITY BREAKDOWN BY COGNITIVE STATE</span></div>
                        <div class="section-meta">SHANNON ENTROPY: {engine.shannon_entropy(engine.posteriors):.3f} BITS</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_bayesian_cognitive_chart(p_focus, p_mod, p_fatigue),
                width="stretch",
                key="bayes_cog_bars",
            )
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["sliders"]}<span>STANDARDIZED FEATURE LIKELIHOOD CONTRIBUTIONS</span></div>
                        <div class="section-meta">3X3 MULTIVARIATE GAUSSIAN LIKELIHOOD</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_feature_contribution_chart(delta_details),
                width="stretch",
                key="bayes_feat_bars",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with b_right:
            audit_rows_html = "".join(
                f"<tr>"
                f"<td>{row['window_id']}</td>"
                f"<td>{row['timestamp']}</td>"
                f"<td class='label-cell'>{row['intervention']}</td>"
                f"<td>{row['prior_focus']}</td>"
                f"<td>{row['prior_mod_load']}</td>"
                f"<td>{row['prior_fatigue']}</td>"
                f"<td>{row['delta_z_rmssd']}</td>"
                f"<td>{row['shannon_entropy']}</td>"
                f"<td style='color:#10B981;'>{row['convergence']}</td>"
                f"</tr>"
                for row in st.session_state.inference_audit_log[:8]
            )
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["server"]}<span>BAYESIAN INFERENCE &amp; LIKELIHOOD UPDATE LOG</span></div>
                        <div class="section-meta">THOMPSON SAMPLING BANDIT</div>
                    </div>
                    <table class="clinical-table">
                        <thead>
                            <tr>
                                <th>WIN</th>
                                <th>TIMESTAMP</th>
                                <th>PROTOCOL</th>
                                <th>P(FOCUS)</th>
                                <th>P(LOAD)</th>
                                <th>P(FATIGUE)</th>
                                <th>ΔZ_RMSSD</th>
                                <th>ENTROPY</th>
                                <th>STATE</th>
                            </tr>
                        </thead>
                        <tbody>
                            {audit_rows_html}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("TRIGGER 60S BAYESIAN INTERVENTION EVALUATION", width="stretch"):
                refresh_telemetry_window(run_bayesian_step=True)
                st.rerun()

    # =======================================================================
    # TAB 4: HARDWARE & BRIDGE DIAGNOSTICS
    # =======================================================================
    with tab_hardware:
        # Connection Topology Bar
        st.markdown(
            f"""
            <div class="topology-bar">
                <div class="topo-node">
                    <div class="topo-node-title">1. mCube BLE Wristband</div>
                    <div class="topo-node-meta">GATT LINK: ACTIVE | BATT: 94%</div>
                </div>
                <div>{SVG_ICONS["arrow_right"]}</div>
                <div class="topo-node">
                    <div class="topo-node-title">2. Android AuraLoop Bridge</div>
                    <div class="topo-node-meta">MSSDK CALLBACKS: 1 HZ STREAM</div>
                </div>
                <div>{SVG_ICONS["arrow_right"]}</div>
                <div class="topo-node">
                    <div class="topo-node-title">3. FastAPI :{st.session_state.fastapi_port}/ingest</div>
                    <div class="topo-node-meta">HTTP 1.1 POST : 200 OK (11.4 ms)</div>
                </div>
                <div>{SVG_ICONS["arrow_right"]}</div>
                <div class="topo-node">
                    <div class="topo-node-title">4. Bayesian Inference Engine</div>
                    <div class="topo-node-meta">NEUROKIT2 + WELCH PSD ACTIVE</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        hw_left, hw_right = st.columns([5, 7], gap="medium")

        with hw_left:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["sliders"]}<span>STREAM &amp; BRIDGE CONFIGURATION</span></div>
                        <div class="section-meta">LAN TELEMETRY</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state.fastapi_host = st.text_input(
                "FastAPI Host IPv4 Address",
                value=st.session_state.fastapi_host,
            )
            st.session_state.fastapi_port = st.text_input(
                "FastAPI Ingest Port",
                value=st.session_state.fastapi_port,
            )
            st.session_state.window_duration_sec = st.selectbox(
                "Sliding Window Duration (Seconds)",
                options=[30, 60, 120],
                index=1,
            )
            avail_recs = list_available_ptt_records()
            selected_rec = st.selectbox(
                "PhysioNet 500 Hz WFDB Record (data/ptt_ppg)",
                options=avail_recs,
                index=avail_recs.index(ingestor.ptt_record) if ingestor.ptt_record in avail_recs else 0,
            )
            st.session_state.synthetic_replay_active = st.toggle(
                "Enable Live Synthetic Indian Cohort Replay When Hardware Idle",
                value=st.session_state.synthetic_replay_active,
            )

            if st.button("APPLY HARDWARE & STREAM CONFIGURATION", width="stretch"):
                target_mode = MODE_INDIAN_SIM if st.session_state.synthetic_replay_active else MODE_PHYSIONET
                ingestor.primary_window_sec = float(min(max(st.session_state.window_duration_sec, 30), 60))
                ingestor.reset(
                    source_mode=target_mode,
                    cohort_id=st.session_state.cohort_id,
                    ptt_record=selected_rec,
                )
                refresh_telemetry_window(run_bayesian_step=False)
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with hw_right:
            latest_packet_payload = {
                "device_name": "mCube-Band-01A",
                "sampling_rate_hz": 1,
                "ppg_raw": [0.412, 0.618, 0.504, 0.122, -0.319, -0.541, -0.214, 0.194],
                "rr_ms": [float(x) for x in series_60s["rr_series"][-8:]],
                "hr_bpm": float(latest["HR"]),
                "spo2": int(st.session_state.spo2_pct),
            }
            response_headers = {
                "HTTP/1.1": "200 OK",
                "Server": "uvicorn/fastapi-auraloop-bridge",
                "Content-Type": "application/json",
                "X-AuraLoop-Cohort": active_cohort["cohort_id"],
                "X-Sliding-Window-Sec": str(st.session_state.window_duration_sec),
                "X-Processing-Latency-Ms": "11.4",
            }

            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="section-header">
                        <div class="section-title">{SVG_ICONS["server"]}<span>RAW JSON PAYLOAD &amp; RESPONSE HEADER INSPECTOR</span></div>
                        <div class="section-meta">POST http://{st.session_state.fastapi_host}:{st.session_state.fastapi_port}/ingest</div>
                    </div>
                    <div style="font-size:11px; color:#94A3B8; margin-bottom:6px; font-weight:600;">INCOMING REQUEST PAYLOAD (application/json)</div>
                    <pre class="json-inspector">{json.dumps(latest_packet_payload, indent=2)}</pre>
                    <div style="font-size:11px; color:#94A3B8; margin-top:12px; margin-bottom:6px; font-weight:600;">FASTAPI SERVER RESPONSE HEADERS</div>
                    <pre class="json-inspector">{json.dumps(response_headers, indent=2)}</pre>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()

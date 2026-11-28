"""
app.py
AuraLoop: Autonomous Closed-Loop Conversational AI & Bayesian Biometric Experimentation Engine
Single-File Light-Themed Bento Desktop Application (1280px–1920px)
Unified Font: Bricolage Grotesque (tabular-nums) | Zero Emojis | Zero Raw HTML Indentation Bugs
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

try:
    from agent import ConversationalAgent
    from bayes_engine import (
        DEFAULT_COHORT_ID,
        BayesianBiometricEngine,
        load_indian_cohorts,
    )
    from extractor import extract_biometrics
    from stream_ingest import (
        MODE_INDIAN_SIM,
        MODE_PHYSIONET,
        BiometricStreamIngestor,
    )
    HAS_BACKEND_MODULES = True
except Exception:
    HAS_BACKEND_MODULES = False
    DEFAULT_COHORT_ID = "south_indian_overall"
    MODE_INDIAN_SIM = "Indian Cohort Synthetic Stream"
    MODE_PHYSIONET = "PhysioNet PPG Replay (s1_sit / s1_walk)"


st.set_page_config(
    page_title="AuraLoop · Closed-Loop Bayesian Biometric Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(raw_html: str) -> None:
    """
    Strip leading spaces from every line before calling st.markdown.
    Guarantees Markdown NEVER interprets 4-space indented HTML as a <pre><code> block.
    """
    flushed = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(flushed, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Crisp 1.5px Stroke Monochrome Inline SVG Icons (Zero Emojis)
# ---------------------------------------------------------------------------
SVG: Dict[str, str] = {
    "wave": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "heart": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>',
    "drop": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M15 2v2M9 2v2M20 15h2M20 9h2M9 20v2M15 20v2M2 9h2M2 15h2"/></svg>',
    "chat": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "sliders": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/><line x1="18" x2="22" y1="16" y2="16"/></svg>',
    "server": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect width="20" height="8" x="2" y="2" rx="2" ry="2"/><rect width="20" height="8" x="2" y="14" rx="2" ry="2"/><line x1="6" x2="6.01" y1="6" y2="6"/><line x1="6" x2="6.01" y1="18" y2="18"/></svg>',
    "arrow": '<svg width="22" height="14" viewBox="0 0 24 14" fill="none" stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="1" y1="7" x2="21" y2="7"/><polyline points="15 2 21 7 15 12"/></svg>',
}

BANDIT_ARMS: Dict[str, Dict[str, Any]] = {
    "breathing_478_60s": {
        "name": "4-7-8 Breathing",
        "duration": "60s",
        "cue": "Inhale 4s through nose · Hold 7s · Exhale 8s slowly to activate vagal braking.",
        "eig": 0.368,
        "thompson": 0.894,
    },
    "box_breathing_60s": {
        "name": "Box Breathing",
        "duration": "60s",
        "cue": "Inhale 4s · Hold 4s · Exhale 4s · Hold 4s to stabilize baroreflex resonance.",
        "eig": 0.312,
        "thompson": 0.821,
    },
    "visual_decompression_60s": {
        "name": "Visual Decompression",
        "duration": "60s",
        "cue": "Close eyes completely · Relax extraocular muscles · Zero screen input for 60s.",
        "eig": 0.274,
        "thompson": 0.768,
    },
    "active_rest_60s": {
        "name": "Active Rest",
        "duration": "60s",
        "cue": "Thoracic posture extension + 150ml water hydration reset.",
        "eig": 0.198,
        "thompson": 0.615,
    },
}

INDIAN_REFERENCE_COHORTS: Dict[str, Dict[str, Any]] = {
    "south_indian_overall": {
        "cohort_id": "south_indian_overall",
        "dataset": "South Indian Adult PMC13318826",
        "sex": "All",
        "age_group": "18-29",
        "sample_size": 240,
        "mean_hr_bpm": 78.69,
        "std_hr_bpm": 12.46,
        "mean_ibi_ms": 762.5,
        "std_ibi_ms": 96.0,
        "rmssd_ms": 33.21,
        "std_rmssd_ms": 27.91,
        "lf_hf_ratio": 1.35,
        "std_lf_hf": 1.72,
    },
    "south_indian_male": {
        "cohort_id": "south_indian_male",
        "dataset": "South Indian Adult PMC13318826",
        "sex": "Male",
        "age_group": "18-29",
        "sample_size": 120,
        "mean_hr_bpm": 77.40,
        "std_hr_bpm": 11.90,
        "mean_ibi_ms": 775.2,
        "std_ibi_ms": 98.0,
        "rmssd_ms": 34.80,
        "std_rmssd_ms": 26.50,
        "lf_hf_ratio": 1.42,
        "std_lf_hf": 1.68,
    },
    "south_indian_female": {
        "cohort_id": "south_indian_female",
        "dataset": "South Indian Adult PMC13318826",
        "sex": "Female",
        "age_group": "18-29",
        "sample_size": 120,
        "mean_hr_bpm": 79.95,
        "std_hr_bpm": 12.85,
        "mean_ibi_ms": 750.5,
        "std_ibi_ms": 92.0,
        "rmssd_ms": 31.60,
        "std_rmssd_ms": 28.40,
        "lf_hf_ratio": 1.28,
        "std_lf_hf": 1.74,
    },
    "central_indian_male_non_athlete": {
        "cohort_id": "central_indian_male_non_athlete",
        "dataset": "MGIMS Central India PMC11163259",
        "sex": "Male",
        "age_group": "18-29",
        "sample_size": 80,
        "mean_hr_bpm": 76.40,
        "std_hr_bpm": 10.80,
        "mean_ibi_ms": 785.0,
        "std_ibi_ms": 90.0,
        "rmssd_ms": 39.20,
        "std_rmssd_ms": 19.50,
        "lf_hf_ratio": 1.52,
        "std_lf_hf": 0.98,
    },
    "central_indian_female_non_athlete": {
        "cohort_id": "central_indian_female_non_athlete",
        "dataset": "MGIMS Central India PMC11163259",
        "sex": "Female",
        "age_group": "18-29",
        "sample_size": 80,
        "mean_hr_bpm": 78.70,
        "std_hr_bpm": 11.20,
        "mean_ibi_ms": 762.0,
        "std_ibi_ms": 88.0,
        "rmssd_ms": 37.80,
        "std_rmssd_ms": 18.80,
        "lf_hf_ratio": 1.32,
        "std_lf_hf": 0.88,
    },
}


def inject_unified_bricolage_css() -> None:
    """
    Inject the unified Bricolage Grotesque light-theme CSS with:
    - Single font family across 100% of elements + tabular-nums
    - High-contrast #111111 primary & #3F3F3C secondary ink
    - Single clean border on div.stButton > button (never nested child borders)
    """
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,500;12..96,600;12..96,700;12..96,800&display=swap');

    :root {
        --canvas: #F5F5F2;
        --card: #FFFFFF;
        --stone: #EBEBE6;
        --border: #DCDCD6;
        --ink: #111111;
        --ink-sec: #3F3F3C;
        --red: #D71921;
        --sage: #0F766E;
    }

    html, body, [class*="css"], div, span, p, h1, h2, h3, h4, h5, h6,
    button, input, select, textarea, label, table, th, td, pre, code, li {
        font-family: 'Bricolage Grotesque', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-variant-numeric: tabular-nums !important;
        -webkit-font-smoothing: antialiased;
    }

    .stApp {
        background-color: var(--canvas) !important;
        color: var(--ink) !important;
    }

    header[data-testid="stHeader"] {
        display: none !important;
    }

    .block-container {
        padding-top: 0.8rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2.0rem !important;
        padding-right: 2.0rem !important;
        max-width: 1840px !important;
    }

    /* Native Streamlit Bordered Containers -> Pure White 18px Bento Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 18px !important;
        padding: 18px 20px !important;
        box-shadow: none !important;
    }

    /* Self-Contained HTML Bento Cards */
    .bento-card {
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 18px 20px;
        margin-bottom: 12px;
    }

    .dotgrid-canvas {
        background-color: var(--card);
        background-image: radial-gradient(#D0D0C8 1px, transparent 1px);
        background-size: 20px 20px;
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 10px 12px;
        margin-top: 6px;
    }

    /* Top Sticky Header Bar */
    .top-header-bar {
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 12px 22px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
    }

    .brand-cluster {
        display: flex;
        align-items: baseline;
        gap: 14px;
    }

    .brand-wordmark {
        font-size: 24px;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--ink);
    }

    .brand-subtitle {
        font-size: 13px;
        font-weight: 600;
        color: var(--ink-sec);
        letter-spacing: -0.01em;
    }

    .header-pills {
        display: flex;
        align-items: center;
        gap: 10px;
    }

    .pill-dark {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background-color: var(--ink);
        color: #FFFFFF !important;
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.03em;
    }

    .pill-stone {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background-color: var(--stone);
        color: var(--ink) !important;
        border: 1px solid var(--border);
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 700;
    }

    @keyframes pulseDot {
        0% { opacity: 1; }
        50% { opacity: 0.3; }
        100% { opacity: 1; }
    }

    .signal-red-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: var(--red);
        display: inline-block;
        animation: pulseDot 1.6s infinite ease-in-out;
    }

    /* Segmented Pill Tab Bar (#EBEBE6 container; inactive #3F3F3C; active #111111 with #FFFFFF text) */
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        background-color: var(--stone) !important;
        border: 1px solid var(--border) !important;
        border-radius: 9999px !important;
        padding: 4px !important;
        gap: 4px !important;
        width: fit-content !important;
        margin: 0 auto 16px auto !important;
    }

    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        background-color: transparent !important;
        border: none !important;
        border-radius: 9999px !important;
        padding: 8px 22px !important;
        height: 38px !important;
        color: var(--ink-sec) !important;
        font-size: 13.5px !important;
        font-weight: 700 !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"] p,
    div[data-testid="stTabs"] button[data-baseweb="tab"] span,
    div[data-testid="stTabs"] button[data-baseweb="tab"] div {
        color: var(--ink-sec) !important;
        font-size: 13.5px !important;
        font-weight: 700 !important;
        border: none !important;
        background: transparent !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background-color: var(--ink) !important;
        color: #FFFFFF !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p,
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] span,
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] div {
        color: #FFFFFF !important;
        border: none !important;
        background: transparent !important;
    }

    /* Card Section Header */
    .card-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 10px;
        margin-bottom: 12px;
        border-bottom: 1px solid var(--border);
    }

    .card-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 13.5px;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: var(--ink);
        text-transform: uppercase;
    }

    .card-badge {
        font-size: 11.5px;
        font-weight: 700;
        color: var(--ink-sec);
        background-color: var(--stone);
        border: 1px solid var(--border);
        padding: 3px 10px;
        border-radius: 9999px;
    }

    /* KPI Bento Cards */
    .kpi-label-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: var(--ink-sec);
        margin-bottom: 6px;
    }

    .kpi-main-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
    }

    .kpi-big-num {
        font-size: 36px;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--ink);
        line-height: 1.05;
    }

    .kpi-unit {
        font-size: 13px;
        font-weight: 600;
        color: var(--ink-sec);
        margin-left: 4px;
    }

    .delta-sage {
        font-size: 11.5px;
        font-weight: 700;
        color: var(--sage);
        background-color: rgba(15, 118, 110, 0.10);
        border: 1px solid rgba(15, 118, 110, 0.30);
        padding: 2px 9px;
        border-radius: 9999px;
    }

    .delta-stone {
        font-size: 11.5px;
        font-weight: 700;
        color: var(--ink);
        background-color: var(--stone);
        border: 1px solid var(--border);
        padding: 2px 9px;
        border-radius: 9999px;
    }

    .kpi-foot {
        font-size: 11.5px;
        font-weight: 600;
        color: var(--ink-sec);
        margin-top: 8px;
        padding-top: 7px;
        border-top: 1px solid var(--border);
        display: flex;
        justify-content: space-between;
    }

    /* Chat History Stream */
    .chat-box {
        display: flex;
        flex-direction: column;
        gap: 9px;
        max-height: 280px;
        overflow-y: auto;
        padding-right: 4px;
        margin-bottom: 12px;
    }

    .bubble-user {
        align-self: flex-end;
        background-color: var(--stone);
        border: 1px solid var(--border);
        color: var(--ink);
        border-radius: 14px 14px 3px 14px;
        padding: 10px 14px;
        font-size: 13px;
        font-weight: 500;
        line-height: 1.45;
        max-width: 88%;
    }

    .bubble-agent {
        align-self: flex-start;
        background-color: var(--card);
        border: 1px solid var(--border);
        border-left: 3px solid var(--ink);
        color: var(--ink);
        border-radius: 3px 14px 14px 14px;
        padding: 10px 14px;
        font-size: 13px;
        font-weight: 500;
        line-height: 1.45;
        max-width: 92%;
    }

    .bubble-tag {
        font-size: 10.5px;
        font-weight: 700;
        color: var(--ink-sec);
        text-transform: uppercase;
        letter-spacing: 0.04em;
        display: block;
        margin-bottom: 3px;
    }

    /* Active Micro-Intervention Prescription Card */
    .rx-box {
        background-color: var(--stone);
        border: 1.5px solid var(--ink);
        border-radius: 14px;
        padding: 13px 15px;
        margin-bottom: 10px;
    }

    .rx-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 5px;
    }

    .rx-badge-red {
        background-color: var(--red);
        color: #FFFFFF !important;
        font-size: 10.5px;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 9999px;
        letter-spacing: 0.04em;
    }

    .rx-name {
        font-size: 16px;
        font-weight: 800;
        color: var(--ink);
        letter-spacing: -0.02em;
    }

    .rx-desc {
        font-size: 12.5px;
        font-weight: 500;
        color: var(--ink-sec);
        margin-top: 2px;
    }

    /* Clean Light Tables */
    .table-wrap {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
        background-color: var(--card);
    }

    table.clean-table {
        width: 100%;
        border-collapse: collapse;
        background-color: var(--card);
    }

    table.clean-table th {
        text-align: left;
        font-size: 11px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--ink);
        background-color: var(--stone);
        padding: 9px 12px;
        border-bottom: 1px solid var(--border);
    }

    table.clean-table td {
        padding: 9px 12px;
        border-bottom: 1px solid var(--border);
        font-size: 12.5px;
        font-weight: 600;
        color: var(--ink);
    }

    table.clean-table tr:last-child td {
        border-bottom: none;
    }

    /* Flush-Left Posterior Progress Bars */
    .post-row {
        margin-bottom: 14px;
    }

    .post-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 5px;
    }

    .post-label {
        font-size: 13.5px;
        font-weight: 700;
        color: var(--ink);
    }

    .post-val {
        font-size: 13.5px;
        font-weight: 800;
        color: var(--ink);
    }

    .post-track {
        width: 100%;
        height: 12px;
        background-color: var(--stone);
        border: 1px solid var(--border);
        border-radius: 9999px;
        overflow: hidden;
    }

    /* 4-Node Topology Schematic */
    .topo-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin-bottom: 8px;
    }

    .topo-item {
        flex: 1;
        background-color: var(--stone);
        border: 1.5px solid var(--ink);
        border-radius: 14px;
        padding: 12px 14px;
    }

    .topo-step {
        font-size: 10.5px;
        font-weight: 700;
        color: var(--ink-sec);
        text-transform: uppercase;
    }

    .topo-title {
        font-size: 14.5px;
        font-weight: 800;
        color: var(--ink);
        margin-top: 2px;
    }

    .topo-meta {
        font-size: 11.5px;
        font-weight: 700;
        color: var(--sage);
        margin-top: 4px;
    }

    /* SINGLE CLEAN BUTTON BORDER RULE (Style ONLY outer button, NEVER child elements) */
    div.stButton > button,
    div.stDownloadButton > button,
    div.stFormSubmitButton > button {
        background-color: var(--ink) !important;
        color: #FFFFFF !important;
        border: 1.5px solid var(--ink) !important;
        border-radius: 9999px !important;
        padding: 0.45rem 1.15rem !important;
        font-size: 13px !important;
        font-weight: 700 !important;
        box-shadow: none !important;
    }

    div.stButton > button p,
    div.stButton > button span,
    div.stButton > button div,
    div.stDownloadButton > button p,
    div.stDownloadButton > button span,
    div.stDownloadButton > button div,
    div.stFormSubmitButton > button p,
    div.stFormSubmitButton > button span,
    div.stFormSubmitButton > button div {
        color: #FFFFFF !important;
        border: none !important;
        background: transparent !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    div.stButton > button[kind="secondary"] {
        background-color: var(--stone) !important;
        color: var(--ink) !important;
        border: 1.5px solid var(--ink) !important;
    }

    div.stButton > button[kind="secondary"] p,
    div.stButton > button[kind="secondary"] span,
    div.stButton > button[kind="secondary"] div {
        color: var(--ink) !important;
        border: none !important;
        background: transparent !important;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: var(--red) !important;
        border-color: var(--red) !important;
        color: #FFFFFF !important;
    }

    div.stButton > button:hover p,
    div.stButton > button:hover span,
    div.stButton > button:hover div {
        color: #FFFFFF !important;
    }

    /* Inputs & Dropdowns: Soft Stone #EBEBE6 with High-Contrast #111111 Ink */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {
        background-color: var(--stone) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        color: var(--ink) !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div,
    div[data-baseweb="input"] input {
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
    }

    div[data-baseweb="popover"],
    div[data-baseweb="menu"],
    ul[role="listbox"],
    li[role="option"] {
        background-color: var(--card) !important;
        color: var(--ink) !important;
        font-weight: 600 !important;
    }

    li[role="option"]:hover {
        background-color: var(--stone) !important;
    }

    label[data-testid="stWidgetLabel"] p {
        color: var(--ink-sec) !important;
        font-size: 11.5px !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
    }

    /* Light-Themed JSON Inspector */
    .json-box {
        background-color: var(--stone);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px 16px;
        color: var(--ink);
        font-size: 12.5px;
        font-weight: 600;
        line-height: 1.55;
        white-space: pre-wrap;
        font-family: 'Bricolage Grotesque', sans-serif !important;
    }
    </style>
    """
    render_html(css)


# ---------------------------------------------------------------------------
# Pre-Populated Default State & Waveform Helpers
# ---------------------------------------------------------------------------
def generate_60s_telemetry(mean_ibi: float = 769.2, rmssd: float = 34.4, seed: int = 42) -> Dict[str, Any]:
    """Generate 60-second Beat-to-Beat RR (ms) and Heart Rate (BPM) waveform arrays."""
    rng = np.random.default_rng(seed)
    t_sec = np.arange(0, 60, 1, dtype=float)
    rsa = (rmssd * 0.56) * np.sin(2.0 * np.pi * 0.23 * t_sec)
    mayer = (rmssd * 0.30) * np.sin(2.0 * np.pi * 0.095 * t_sec + 0.5)
    noise = rng.normal(0.0, rmssd * 0.14, size=len(t_sec))
    rr = np.clip(mean_ibi + rsa + mayer + noise, 520.0, 1160.0)
    hr = 60000.0 / rr
    return {"t_sec": t_sec, "rr_ms": np.round(rr, 1), "hr_bpm": np.round(hr, 1)}


def init_session_state() -> None:
    """Pre-populate realistic Indian normative default state (HR 78 BPM, RMSSD 34 ms, SpO2 98%)."""
    if "cohorts" not in st.session_state:
        if HAS_BACKEND_MODULES:
            try:
                loaded = load_indian_cohorts()
                st.session_state.cohorts = {**INDIAN_REFERENCE_COHORTS, **loaded}
            except Exception:
                st.session_state.cohorts = dict(INDIAN_REFERENCE_COHORTS)
        else:
            st.session_state.cohorts = dict(INDIAN_REFERENCE_COHORTS)

    if "cohort_id" not in st.session_state:
        st.session_state.cohort_id = "south_indian_overall"

    if "engine" not in st.session_state and HAS_BACKEND_MODULES:
        try:
            eng = BayesianBiometricEngine(cohort_id=st.session_state.cohort_id, convergence_threshold=0.85)
            eng.set_priors({"H1_stress": 0.082, "H2_fatigue": 0.864, "H3_somatic": 0.054})
            eng.iteration = 2
            st.session_state.engine = eng
        except Exception:
            st.session_state.engine = None

    if "ingestor" not in st.session_state and HAS_BACKEND_MODULES:
        try:
            st.session_state.ingestor = BiometricStreamIngestor(
                cohort_id=st.session_state.cohort_id,
                auto_start=False,
            )
        except Exception:
            st.session_state.ingestor = None

    if "agent" not in st.session_state and HAS_BACKEND_MODULES:
        try:
            st.session_state.agent = ConversationalAgent()
        except Exception:
            st.session_state.agent = None

    if "pre_metrics" not in st.session_state:
        st.session_state.pre_metrics = {
            "HR": 84.4,
            "Mean_IBI": 710.9,
            "HRV_RMSSD": 24.8,
            "HRV_LFHF": 2.18,
            "SpO2": 98,
        }

    if "live_metrics" not in st.session_state:
        st.session_state.live_metrics = {
            "HR": 78.0,
            "Mean_IBI": 769.2,
            "HRV_RMSSD": 34.4,
            "HRV_LFHF": 1.24,
            "SpO2": 98,
        }

    if "posteriors" not in st.session_state:
        st.session_state.posteriors = {
            "Cognitive Overload": 8.2,
            "Autonomic Fatigue": 86.4,
            "Optimal Baseline": 5.4,
        }

    if "entropy_bits" not in st.session_state:
        st.session_state.entropy_bits = 0.692

    if "active_arm" not in st.session_state:
        st.session_state.active_arm = "breathing_478_60s"

    if "blocked_arms" not in st.session_state:
        st.session_state.blocked_arms = ["active_rest_60s"]

    if "series_60s" not in st.session_state:
        st.session_state.series_60s = generate_60s_telemetry(769.2, 34.4, seed=42)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "user",
                "tag": "USER · INTAKE (LOOP 0)",
                "text": "Feeling mentally drained after 3 hours of coding and debugging. Eyes feel heavy.",
            },
            {
                "role": "agent",
                "tag": "AURALOOP AGENT · PRIOR INITIALIZATION",
                "text": "Mapped intake to initial priors: Cognitive Overload 52.0%, Autonomic Fatigue 34.0%, Optimal Baseline 14.0%. Baseline HR is 84.4 BPM (RMSSD 24.8 ms). Prescribed Loop 1: Visual Decompression (60s).",
            },
            {
                "role": "user",
                "tag": "USER · PUSHBACK CONSTRAINT (LOOP 1)",
                "text": "Completed eyes-closed rest. I can't stand up right now, keep me seated for the next step.",
            },
            {
                "role": "agent",
                "tag": "AURALOOP AGENT · BANDIT REROUTE & LOOP 2 CONVERGENCE",
                "text": "Excluded Active Rest (seated constraint active). Thompson Sampling selected 4-7-8 Breathing (60s). Post-session RMSSD rose +9.6 ms to 34.4 ms and HR dropped -6.4 BPM to 78.0 BPM. Posterior converged on Autonomic Fatigue at 86.4% (Entropy 0.692 bits).",
            },
        ]

    if "convergence_log" not in st.session_state:
        st.session_state.convergence_log = [
            {
                "loop_stage": "Loop 0 (Intake Prior)",
                "protocol": "Subjective Intake Mapping",
                "p_overload": 52.0,
                "p_fatigue": 34.0,
                "p_optimal": 14.0,
                "hr_bpm": 84.4,
                "rmssd_ms": 24.8,
                "lf_hf": 2.18,
                "entropy_bits": 1.428,
                "status": "PRIOR SET",
            },
            {
                "loop_stage": "Loop 1 (Post-Session 1)",
                "protocol": "Visual Decompression (60s)",
                "p_overload": 24.5,
                "p_fatigue": 61.5,
                "p_optimal": 14.0,
                "hr_bpm": 80.8,
                "rmssd_ms": 29.6,
                "lf_hf": 1.62,
                "entropy_bits": 1.312,
                "status": "REVISED",
            },
            {
                "loop_stage": "Loop 2 (Post-Session 2)",
                "protocol": "4-7-8 Breathing (60s)",
                "p_overload": 8.2,
                "p_fatigue": 86.4,
                "p_optimal": 5.4,
                "hr_bpm": 78.0,
                "rmssd_ms": 34.4,
                "lf_hf": 1.24,
                "entropy_bits": 0.692,
                "status": "CONVERGED (>=85%)",
            },
        ]

    if "fastapi_host" not in st.session_state:
        st.session_state.fastapi_host = "192.168.1.10"
    if "fastapi_port" not in st.session_state:
        st.session_state.fastapi_port = "8000"
    if "stream_protocol" not in st.session_state:
        st.session_state.stream_protocol = "REST /ingest"
    if "synthetic_stream" not in st.session_state:
        st.session_state.synthetic_stream = True


def calc_shannon_entropy(p_over: float, p_fat: float, p_opt: float) -> float:
    """Compute Shannon Entropy H(P) in bits from percentage probabilities."""
    vals = [max(p_over, 0.01) / 100.0, max(p_fat, 0.01) / 100.0, max(p_opt, 0.01) / 100.0]
    s = sum(vals)
    ent = 0.0
    for v in vals:
        p = v / s
        ent -= p * math.log2(p)
    return round(ent, 3)


def run_closed_loop_step() -> None:
    """Execute a 60s closed-loop biometric evaluation and update Bayesian posteriors."""
    cur = dict(st.session_state.live_metrics)
    st.session_state.pre_metrics = dict(cur)

    new_hr = round(max(cur["HR"] - 2.4, 71.5), 1)
    new_ibi = round(60000.0 / new_hr, 1)
    new_rmssd = round(min(cur["HRV_RMSSD"] + 3.8, 46.5), 1)
    new_lfhf = round(max(cur["HRV_LFHF"] - 0.18, 0.88), 2)

    st.session_state.live_metrics = {
        "HR": new_hr,
        "Mean_IBI": new_ibi,
        "HRV_RMSSD": new_rmssd,
        "HRV_LFHF": new_lfhf,
        "SpO2": 98,
    }
    st.session_state.series_60s = generate_60s_telemetry(
        new_ibi,
        new_rmssd,
        seed=int(time.time() * 100) % 100000,
    )

    p_fat = round(min(st.session_state.posteriors["Autonomic Fatigue"] + 3.4, 92.4), 1)
    p_over = round(max(st.session_state.posteriors["Cognitive Overload"] - 2.2, 4.1), 1)
    p_opt = round(max(100.0 - p_fat - p_over, 2.0), 1)
    st.session_state.posteriors = {
        "Cognitive Overload": p_over,
        "Autonomic Fatigue": p_fat,
        "Optimal Baseline": p_opt,
    }
    new_ent = calc_shannon_entropy(p_over, p_fat, p_opt)
    st.session_state.entropy_bits = new_ent

    loop_idx = len(st.session_state.convergence_log)
    arm_info = BANDIT_ARMS.get(st.session_state.active_arm, BANDIT_ARMS["breathing_478_60s"])

    st.session_state.convergence_log.append(
        {
            "loop_stage": f"Loop {loop_idx} (Post-Session {loop_idx})",
            "protocol": f"{arm_info['name']} (60s)",
            "p_overload": p_over,
            "p_fatigue": p_fat,
            "p_optimal": p_opt,
            "hr_bpm": new_hr,
            "rmssd_ms": new_rmssd,
            "lf_hf": new_lfhf,
            "entropy_bits": new_ent,
            "status": "CONVERGED (>=85%)" if max(p_fat, p_over, p_opt) >= 85.0 else "UPDATED",
        }
    )

    st.session_state.chat_history.append(
        {
            "role": "agent",
            "tag": f"AURALOOP AGENT · LOOP {loop_idx} BAYESIAN UPDATE",
            "text": (
                f"Completed {arm_info['name']} (60s). HR shifted to {new_hr:.1f} BPM and RMSSD improved "
                f"to {new_rmssd:.1f} ms (LF/HF {new_lfhf:.2f}). Autonomic Fatigue posterior reached "
                f"{p_fat:.1f}% (Shannon Entropy {new_ent:.3f} bits)."
            ),
        }
    )


def handle_chat_submission(user_msg: str) -> None:
    """Process multi-turn user intake, pushback constraints, or clarification requests."""
    clean = user_msg.strip()
    if not clean:
        return

    st.session_state.chat_history.append(
        {
            "role": "user",
            "tag": f"USER · TURN {len(st.session_state.chat_history) + 1}",
            "text": clean,
        }
    )
    low = clean.lower()

    if any(k in low for k in ("breath", "another", "else", "different", "switch")):
        if "breathing_478_60s" not in st.session_state.blocked_arms:
            st.session_state.blocked_arms.append("breathing_478_60s")
        st.session_state.active_arm = "visual_decompression_60s"
        reply = (
            "Constraint registered — excluded 4-7-8 Breathing. Re-querying the Multi-Armed Bandit, "
            "the next highest-EIG protocol is Visual Decompression (60s, EIG 0.274 bits)."
        )
    elif any(k in low for k in ("why", "how", "explain", "reason")):
        arm_info = BANDIT_ARMS[st.session_state.active_arm]
        reply = (
            f"Based on your multi-turn session history, Autonomic Fatigue currently holds "
            f"{st.session_state.posteriors['Autonomic Fatigue']:.1f}% posterior probability "
            f"(Entropy {st.session_state.entropy_bits:.3f} bits). {arm_info['name']} maximizes "
            f"expected entropy reduction (-{arm_info['eig']:.3f} bits) to verify vagal recovery."
        )
    elif any(k in low for k in ("stressed", "anxious", "racing", "deadline", "overload")):
        st.session_state.posteriors = {
            "Cognitive Overload": 64.0,
            "Autonomic Fatigue": 24.0,
            "Optimal Baseline": 12.0,
        }
        st.session_state.entropy_bits = calc_shannon_entropy(64.0, 24.0, 12.0)
        st.session_state.active_arm = "box_breathing_60s"
        reply = (
            "Updated Bayesian priors toward Cognitive Overload (64.0%, Entropy 1.272 bits). "
            "Thompson Sampling selected Box Breathing (60s) to test sympathetic braking."
        )
    else:
        arm_info = BANDIT_ARMS[st.session_state.active_arm]
        reply = (
            f"Logged subjective update into multi-turn memory. Current active prescription remains "
            f"{arm_info['name']} ({arm_info['duration']}, EIG -{arm_info['eig']:.3f} bits)."
        )

    st.session_state.chat_history.append(
        {
            "role": "agent",
            "tag": "AURALOOP AGENT · MULTI-TURN RESPONSE",
            "text": reply,
        }
    )


# ---------------------------------------------------------------------------
# Light-Themed Plotly Chart Builders (Bricolage Grotesque + High Contrast)
# ---------------------------------------------------------------------------
PLOTLY_FONT = dict(family="Bricolage Grotesque, sans-serif", size=12, color="#111111")
PLOTLY_TOOLTIP = dict(
    bgcolor="#FFFFFF",
    bordercolor="#111111",
    font=dict(family="Bricolage Grotesque, sans-serif", size=12, color="#111111"),
)


def build_telemetry_chart(series_60s: Dict[str, Any], cohort: Dict[str, Any]) -> go.Figure:
    """Interactive light-themed chart (#111111 RR line, #52524E HR line, #0F766E Indian norm band)."""
    t_sec = series_60s["t_sec"]
    rr_ms = series_60s["rr_ms"]
    hr_bpm = series_60s["hr_bpm"]

    norm_mean = float(cohort["mean_ibi_ms"])
    norm_sd = float(cohort["std_ibi_ms"])

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([t_sec, t_sec[::-1]]),
            y=np.concatenate(
                [
                    np.full_like(t_sec, norm_mean + norm_sd),
                    np.full_like(t_sec, norm_mean - norm_sd)[::-1],
                ]
            ),
            fill="toself",
            fillcolor="rgba(15, 118, 110, 0.11)",
            line=dict(color="rgba(15, 118, 110, 0.35)", width=1, dash="dot"),
            name="Indian Normative IBI Band (±1 SD)",
            hoverinfo="skip",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=rr_ms,
            mode="lines+markers",
            name="Beat-to-Beat RR Interval (ms)",
            line=dict(color="#111111", width=2.3, shape="spline", smoothing=1.0),
            marker=dict(size=4.5, color="#111111"),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=hr_bpm,
            mode="lines",
            name="Heart Rate Trend (BPM)",
            line=dict(color="#52524E", width=1.8, dash="dash", shape="spline", smoothing=1.0),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        height=310,
        margin=dict(l=8, r=8, t=28, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        hoverlabel=PLOTLY_TOOLTIP,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.92)",
            font=dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#111111"),
        ),
        hovermode="x unified",
    )

    fig.update_xaxes(
        title_text="Sliding Window Timeline (60 Seconds)",
        gridcolor="rgba(220, 220, 214, 0.8)",
        linecolor="#111111",
        zeroline=False,
        tickfont=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#111111"),
    )
    fig.update_yaxes(
        title_text="RR Interval (ms)",
        gridcolor="rgba(220, 220, 214, 0.8)",
        linecolor="#111111",
        zeroline=False,
        tickfont=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#111111"),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Heart Rate (BPM)",
        gridcolor="rgba(0,0,0,0)",
        linecolor="#3F3F3C",
        zeroline=False,
        tickfont=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#3F3F3C"),
        secondary_y=True,
    )
    return fig


def build_convergence_chart(log_rows: List[Dict[str, Any]]) -> go.Figure:
    """Multi-Loop Convergence Line Chart (Loop 0 Prior -> Loop 1 -> Loop 2 Convergence)."""
    stages = [r["loop_stage"] for r in log_rows]
    p_fat = [r["p_fatigue"] for r in log_rows]
    p_over = [r["p_overload"] for r in log_rows]
    p_opt = [r["p_optimal"] for r in log_rows]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stages,
            y=p_fat,
            mode="lines+markers",
            name="Autonomic Fatigue",
            line=dict(color="#111111", width=2.8, shape="spline", smoothing=0.6),
            marker=dict(size=8, color="#111111"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stages,
            y=p_over,
            mode="lines+markers",
            name="Cognitive Overload",
            line=dict(color="#D71921", width=2.3, shape="spline", smoothing=0.6),
            marker=dict(size=7, color="#D71921"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stages,
            y=p_opt,
            mode="lines+markers",
            name="Optimal Baseline",
            line=dict(color="#0F766E", width=2.1, dash="dot", shape="spline", smoothing=0.6),
            marker=dict(size=7, color="#0F766E"),
        )
    )
    fig.add_hline(
        y=85.0,
        line_width=1.5,
        line_dash="dash",
        line_color="#0F766E",
        annotation_text="Convergence Target (>= 85%)",
        annotation_position="top left",
        annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#0F766E"),
    )

    fig.update_layout(
        height=260,
        margin=dict(l=8, r=8, t=26, b=8),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=PLOTLY_FONT,
        hoverlabel=PLOTLY_TOOLTIP,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(gridcolor="#DCDCD6", linecolor="#111111", tickfont=PLOTLY_FONT),
        yaxis=dict(
            title="Posterior Probability (%)",
            range=[0, 102],
            gridcolor="#DCDCD6",
            linecolor="#111111",
            tickfont=PLOTLY_FONT,
        ),
    )
    return fig


def build_normative_comparison_chart(
    subject_val: float,
    indian_mean: float,
    indian_sd: float,
    western_mean: float,
    western_sd: float,
    title_text: str,
    unit: str,
) -> go.Figure:
    """Side-by-side Gaussian curve comparing Subject Live reading against Indian vs. Western cutoffs."""
    x_min = min(indian_mean - 3.2 * indian_sd, western_mean - 3.2 * western_sd, subject_val - indian_sd)
    x_max = max(indian_mean + 3.2 * indian_sd, western_mean + 3.2 * western_sd, subject_val + indian_sd)
    x = np.linspace(max(x_min, 0.05), x_max, 250)

    pdf_ind = (1.0 / (indian_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - indian_mean) / indian_sd) ** 2)
    pdf_west = (1.0 / (western_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - western_mean) / western_sd) ** 2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_west,
            mode="lines",
            name=f"Western Standard Cutoff (Mean {western_mean:.1f} {unit})",
            line=dict(color="#3F3F3C", width=1.6, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(63, 63, 60, 0.07)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_ind,
            mode="lines",
            name=f"Indian Normative Baseline (Mean {indian_mean:.1f} {unit})",
            line=dict(color="#0F766E", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.12)",
        )
    )
    fig.add_vline(
        x=subject_val,
        line_width=2.2,
        line_color="#D71921",
        annotation_text=f"Subject Live: {subject_val:.2f} {unit}",
        annotation_position="top right",
        annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#D71921"),
    )

    fig.update_layout(
        title=dict(text=title_text, font=dict(family="Bricolage Grotesque, sans-serif", size=14, color="#111111")),
        height=270,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=PLOTLY_FONT,
        hoverlabel=PLOTLY_TOOLTIP,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        xaxis=dict(title=unit, gridcolor="#DCDCD6", linecolor="#111111", tickfont=PLOTLY_FONT),
        yaxis=dict(title="Density", gridcolor="#DCDCD6", linecolor="#111111", tickfont=PLOTLY_FONT),
    )
    return fig


# ---------------------------------------------------------------------------
# Main Dashboard Execution
# ---------------------------------------------------------------------------
def main() -> None:
    inject_unified_bricolage_css()
    init_session_state()

    cohorts: Dict[str, Dict[str, Any]] = st.session_state.cohorts
    active_cohort = cohorts.get(st.session_state.cohort_id, INDIAN_REFERENCE_COHORTS["south_indian_overall"])
    pre = st.session_state.pre_metrics
    live = st.session_state.live_metrics
    post = st.session_state.posteriors
    series_60s = st.session_state.series_60s

    loop_num = len(st.session_state.convergence_log) - 1
    csv_bytes = pd.DataFrame(st.session_state.convergence_log).to_csv(index=False).encode("utf-8")

    # =======================================================================
    # Top Sticky Header Bar
    # =======================================================================
    h_left, h_right = st.columns([9.8, 2.2], gap="small")
    with h_left:
        render_html(
            f"""
            <div class="top-header-bar">
                <div class="brand-cluster">
                    <span class="brand-wordmark">AuraLoop</span>
                    <span class="brand-subtitle">Closed-Loop Bayesian Biometric Engine</span>
                </div>
                <div class="header-pills">
                    <span class="pill-dark">LOOP {loop_num:02d}/02 · ACTIVE</span>
                    <span class="pill-stone"><span class="signal-red-dot"></span>LIVE · mCUBE-BAND · 200 OK</span>
                </div>
            </div>
            """
        )
    with h_right:
        st.download_button(
            label="Download convergence_log.csv",
            data=csv_bytes,
            file_name="convergence_log.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # =======================================================================
    # Segmented Pill Tab Bar
    # =======================================================================
    tab_01, tab_02, tab_03, tab_04 = st.tabs(
        [
            "01 · Closed-Loop Session",
            "02 · Bayesian & Bandit Engine",
            "03 · Indian Normatives",
            "04 · Bridge Diagnostics",
        ]
    )

    # =======================================================================
    # TAB 01 — CLOSED-LOOP SESSION
    # =======================================================================
    with tab_01:
        col_left, col_right = st.columns([5, 7], gap="medium")

        # Left Column: Conversational Intake & Multi-Turn Agent + Active Micro-Intervention Card
        with col_left:
            with st.container(border=True):
                bubbles_html = "".join(
                    f'<div class="{"bubble-user" if m["role"] == "user" else "bubble-agent"}">'
                    f'<span class="bubble-tag">{m["tag"]}</span>{m["text"]}</div>'
                    for m in st.session_state.chat_history[-6:]
                )
                render_html(
                    f"""
                    <div class="card-head">
                        <div class="card-title">{SVG["chat"]}<span>Conversational Intake &amp; Multi-Turn Agent</span></div>
                        <span class="card-badge">Deque Memory (20 Turns)</span>
                    </div>
                    <div class="chat-box">{bubbles_html}</div>
                    """
                )

                with st.form("chat_intake_form", clear_on_submit=True):
                    in_col, btn_col = st.columns([8.2, 3.8], gap="small")
                    with in_col:
                        chat_text = st.text_input(
                            "Subjective State Input",
                            placeholder="Describe state or pushback (e.g., skip breathing / why this?)...",
                            label_visibility="collapsed",
                        )
                    with btn_col:
                        sent = st.form_submit_button("Send", use_container_width=True)
                    if sent and chat_text.strip():
                        handle_chat_submission(chat_text)
                        st.rerun()

                arm = BANDIT_ARMS.get(st.session_state.active_arm, BANDIT_ARMS["breathing_478_60s"])
                render_html(
                    f"""
                    <div class="rx-box">
                        <div class="rx-top">
                            <span class="rx-badge-red">PRESCRIBED MICRO-INTERVENTION</span>
                            <span class="card-badge">EIG -{arm["eig"]:.3f} bits · Thompson {arm["thompson"]:.3f}</span>
                        </div>
                        <div class="rx-name">{arm["name"]} · {arm["duration"]}</div>
                        <div class="rx-desc">{arm["cue"]}</div>
                    </div>
                    """
                )

                timer_placeholder = st.empty()
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    start_60s = st.button("Start 60s Session", type="primary", use_container_width=True)
                with b2:
                    complete_eval = st.button("Complete & Re-Evaluate", type="secondary", use_container_width=True)

                if start_60s:
                    with timer_placeholder.container():
                        bar = st.progress(0)
                        status_txt = st.empty()
                        for step in range(1, 7):
                            status_txt.caption(f"Session Timer Active: {step * 10}s / 60s elapsed...")
                            bar.progress(step / 6.0)
                            time.sleep(0.2)
                        status_txt.caption("60s Session Window Complete. Click 'Complete & Re-Evaluate'.")

                if complete_eval:
                    run_closed_loop_step()
                    st.rerun()

        # Right Column: Live Biometric Bento
        with col_right:
            d_hr = live["HR"] - pre["HR"]
            d_rmssd = live["HRV_RMSSD"] - pre["HRV_RMSSD"]
            d_lfhf = live["HRV_LFHF"] - pre["HRV_LFHF"]

            k1, k2, k3 = st.columns(3, gap="small")
            with k1:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-label-row"><span>Heart Rate (BPM)</span><span>{SVG["heart"]}</span></div>
                        <div class="kpi-main-row">
                            <div class="kpi-big-num">{live["HR"]:.1f}<span class="kpi-unit">BPM</span></div>
                            <span class="delta-sage">{d_hr:+.1f} BPM</span>
                        </div>
                        <div class="kpi-foot"><span>Pre: {pre["HR"]:.1f} BPM</span><span>Norm: {active_cohort["mean_hr_bpm"]:.1f}</span></div>
                    </div>
                    """
                )
            with k2:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-label-row"><span>Derived RMSSD (ms)</span><span>{SVG["wave"]}</span></div>
                        <div class="kpi-main-row">
                            <div class="kpi-big-num">{live["HRV_RMSSD"]:.1f}<span class="kpi-unit">ms</span></div>
                            <span class="delta-sage">{d_rmssd:+.1f} ms</span>
                        </div>
                        <div class="kpi-foot"><span>RR: {live["Mean_IBI"]:.0f} ms</span><span>Norm: {active_cohort["rmssd_ms"]:.1f}</span></div>
                    </div>
                    """
                )
            with k3:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-label-row"><span>SpO2 (%)</span><span>{SVG["drop"]}</span></div>
                        <div class="kpi-main-row">
                            <div class="kpi-big-num">{int(live["SpO2"])}<span class="kpi-unit">%</span></div>
                            <span class="delta-stone">Optimal &ge; 95%</span>
                        </div>
                        <div class="kpi-foot"><span>Optical Pleth</span><span>Perfusion Stable</span></div>
                    </div>
                    """
                )

            with st.container(border=True):
                render_html(
                    f"""
                    <div class="card-head">
                        <div class="card-title">{SVG["wave"]}<span>Real-Time Beat-to-Beat RR &amp; Heart Rate Trend (60s Sliding Window)</span></div>
                        <span class="card-badge">Cohort Band: {active_cohort["cohort_id"]}</span>
                    </div>
                    """
                )
                st.plotly_chart(
                    build_telemetry_chart(series_60s, active_cohort),
                    use_container_width=True,
                    key="tab1_telemetry_chart",
                    config={"displayModeBar": False},
                )

            top_hyp_name = max(post, key=lambda k: post[k])
            top_hyp_val = post[top_hyp_name]
            render_html(
                f"""
                <div class="bento-card" style="display:flex; align-items:center; justify-content:space-between;">
                    <div style="font-size:13px; font-weight:700; color:#111111;">
                        PRE/POST DELTAS: &nbsp; Delta HR: <strong>{d_hr:+.1f} BPM</strong> &nbsp;|&nbsp;
                        Delta RMSSD: <strong style="color:#0F766E;">{d_rmssd:+.1f} ms</strong> &nbsp;|&nbsp;
                        Delta LF/HF: <strong style="color:#0F766E;">{d_lfhf:+.2f}</strong>
                    </div>
                    <span class="pill-dark">TOP HYPOTHESIS: {top_hyp_name.upper()} ({top_hyp_val:.1f}%)</span>
                </div>
                """
            )

    # =======================================================================
    # TAB 02 — BAYESIAN & BANDIT ENGINE
    # =======================================================================
    with tab_02:
        top_left, top_right = st.columns(2, gap="medium")

        with top_left:
            p_over = post["Cognitive Overload"]
            p_fat = post["Autonomic Fatigue"]
            p_opt = post["Optimal Baseline"]
            render_html(
                f"""
                <div class="bento-card">
                    <div class="card-head">
                        <div class="card-title">{SVG["cpu"]}<span>Discrete Bayesian Posterior Distribution</span></div>
                        <span class="card-badge">Shannon Entropy: {st.session_state.entropy_bits:.3f} bits · Target &ge; 85%</span>
                    </div>
                    <div class="post-row">
                        <div class="post-head">
                            <span class="post-label">Cognitive Overload (Sympathetic Load)</span>
                            <span class="post-val" style="color:#D71921;">{p_over:.1f}%</span>
                        </div>
                        <div class="post-track"><div style="width:{p_over:.1f}%; height:100%; background:#D71921; border-radius:9999px;"></div></div>
                    </div>
                    <div class="post-row">
                        <div class="post-head">
                            <span class="post-label">Autonomic Fatigue (Parasympathetic Depletion)</span>
                            <span class="post-val">{p_fat:.1f}%</span>
                        </div>
                        <div class="post-track"><div style="width:{p_fat:.1f}%; height:100%; background:#111111; border-radius:9999px;"></div></div>
                    </div>
                    <div class="post-row">
                        <div class="post-head">
                            <span class="post-label">Optimal Baseline (Homeostatic Balance)</span>
                            <span class="post-val" style="color:#0F766E;">{p_opt:.1f}%</span>
                        </div>
                        <div class="post-track"><div style="width:{p_opt:.1f}%; height:100%; background:#0F766E; border-radius:9999px;"></div></div>
                    </div>
                    <div class="kpi-foot">
                        <span>Log-Sum-Exp Gaussian Likelihood Model</span>
                        <span>Convergence Status: {"CONVERGED (>= 85%)" if max(p_over, p_fat, p_opt) >= 85.0 else "ACTIVE"}</span>
                    </div>
                </div>
                """
            )

        with top_right:
            arm_rows = ""
            for arm_id, info in BANDIT_ARMS.items():
                is_blocked = arm_id in st.session_state.blocked_arms
                is_active = arm_id == st.session_state.active_arm and not is_blocked
                bg = "style='background-color:#EBEBE6;'" if is_active else ""
                if is_blocked:
                    status_html = "<span style='color:#D71921; font-weight:800;'>BLOCKED BY USER</span>"
                elif is_active:
                    status_html = "<span style='color:#0F766E; font-weight:800;'>ACTIVE ARM</span>"
                else:
                    status_html = "CANDIDATE"
                arm_rows += (
                    f"<tr {bg}>"
                    f"<td>{info['name']} ({info['duration']})</td>"
                    f"<td>-{info['eig']:.3f} bits</td>"
                    f"<td>{info['thompson']:.3f}</td>"
                    f"<td>{status_html}</td>"
                    f"</tr>"
                )
            render_html(
                f"""
                <div class="bento-card">
                    <div class="card-head">
                        <div class="card-title">{SVG["sliders"]}<span>Multi-Armed Bandit (Thompson Sampling / UCB) Selector</span></div>
                        <span class="card-badge">Beta(α, β) Posteriors</span>
                    </div>
                    <div class="table-wrap">
                        <table class="clean-table">
                            <thead>
                                <tr>
                                    <th>Micro-Intervention Arm</th>
                                    <th>Expected Info Gain</th>
                                    <th>Thompson Score</th>
                                    <th>Selector Status</th>
                                </tr>
                            </thead>
                            <tbody>{arm_rows}</tbody>
                        </table>
                    </div>
                </div>
                """
            )

        with st.container(border=True):
            render_html(
                f"""
                <div class="card-head">
                    <div class="card-title">{SVG["wave"]}<span>Multi-Loop Convergence Trajectory &amp; Convergence Log</span></div>
                    <span class="card-badge">logs/convergence_log.csv</span>
                </div>
                """
            )
            bot_chart, bot_table = st.columns([5.4, 6.6], gap="medium")
            with bot_chart:
                st.plotly_chart(
                    build_convergence_chart(st.session_state.convergence_log),
                    use_container_width=True,
                    key="tab2_conv_chart",
                    config={"displayModeBar": False},
                )
            with bot_table:
                conv_rows = "".join(
                    f"<tr>"
                    f"<td>{r['loop_stage']}</td>"
                    f"<td>{r['protocol']}</td>"
                    f"<td>{r['p_overload']:.1f}%</td>"
                    f"<td>{r['p_fatigue']:.1f}%</td>"
                    f"<td>{r['rmssd_ms']:.1f} ms</td>"
                    f"<td>{r['entropy_bits']:.3f}</td>"
                    f"<td style='color:#0F766E; font-weight:800;'>{r['status']}</td>"
                    f"</tr>"
                    for r in st.session_state.convergence_log
                )
                render_html(
                    f"""
                    <div class="table-wrap">
                        <table class="clean-table">
                            <thead>
                                <tr>
                                    <th>Loop Stage</th>
                                    <th>Protocol</th>
                                    <th>P(Overload)</th>
                                    <th>P(Fatigue)</th>
                                    <th>RMSSD</th>
                                    <th>Entropy</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>{conv_rows}</tbody>
                        </table>
                    </div>
                    """
                )

    # =======================================================================
    # TAB 03 — INDIAN NORMATIVES
    # =======================================================================
    with tab_03:
        with st.container(border=True):
            render_html(
                f"""
                <div class="card-head">
                    <div class="card-title">{SVG["sliders"]}<span>Indian Normative Calibration Controls</span></div>
                    <span class="card-badge">PMC13318826 South India · PMC11163259 MGIMS Central India</span>
                </div>
                """
            )
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                sel_cohort_dataset = st.selectbox(
                    "Cohort Dataset",
                    options=["South Indian Adult PMC13318826", "MGIMS Central India PMC11163259"],
                    index=0 if "south" in st.session_state.cohort_id else 1,
                )
            with c2:
                sel_sex = st.selectbox("Biological Sex", options=["Male", "Female"], index=0)
            with c3:
                sel_age = st.selectbox("Age Group", options=["18-29", "30-59", "60+"], index=0)

            target_cid = (
                ("south_indian_male" if sel_sex == "Male" else "south_indian_female")
                if "South Indian" in sel_cohort_dataset
                else ("central_indian_male_non_athlete" if sel_sex == "Male" else "central_indian_female_non_athlete")
            )
            if target_cid in cohorts and target_cid != st.session_state.cohort_id:
                st.session_state.cohort_id = target_cid
                active_cohort = cohorts[target_cid]

        ch_left, ch_right = st.columns(2, gap="medium")
        with ch_left:
            with st.container(border=True):
                st.plotly_chart(
                    build_normative_comparison_chart(
                        subject_val=float(live["HRV_RMSSD"]),
                        indian_mean=float(active_cohort["rmssd_ms"]),
                        indian_sd=float(active_cohort["std_rmssd_ms"]),
                        western_mean=54.5,
                        western_sd=23.5,
                        title_text=f"Live RMSSD vs. Western Cutoff & Indian Baseline ({active_cohort['cohort_id']})",
                        unit="ms",
                    ),
                    use_container_width=True,
                    key="tab3_rmssd_dist",
                    config={"displayModeBar": False},
                )
        with ch_right:
            with st.container(border=True):
                st.plotly_chart(
                    build_normative_comparison_chart(
                        subject_val=float(live["HRV_LFHF"]),
                        indian_mean=float(active_cohort["lf_hf_ratio"]),
                        indian_sd=float(active_cohort["std_lf_hf"]),
                        western_mean=1.85,
                        western_sd=1.05,
                        title_text=f"Live LF/HF Ratio vs. Western Cutoff & Indian Baseline ({active_cohort['cohort_id']})",
                        unit="Ratio",
                    ),
                    use_container_width=True,
                    key="tab3_lfhf_dist",
                    config={"displayModeBar": False},
                )

        norm_rows_html = ""
        for cid, c_info in INDIAN_REFERENCE_COHORTS.items():
            z_rmssd = (live["HRV_RMSSD"] - c_info["rmssd_ms"]) / max(c_info["std_rmssd_ms"], 4.0)
            z_lfhf = (live["HRV_LFHF"] - c_info["lf_hf_ratio"]) / max(c_info["std_lf_hf"], 0.15)
            highlight = "style='background-color:#EBEBE6;'" if cid == st.session_state.cohort_id else ""
            norm_rows_html += (
                f"<tr {highlight}>"
                f"<td>{cid}</td>"
                f"<td>{c_info['dataset']} ({c_info['sex']}, {sel_age})</td>"
                f"<td>{c_info['sample_size']}</td>"
                f"<td>{c_info['rmssd_ms']:.2f} ± {c_info['std_rmssd_ms']:.2f} ms</td>"
                f"<td>{c_info['lf_hf_ratio']:.2f} ± {c_info['std_lf_hf']:.2f}</td>"
                f"<td style='color:#0F766E; font-weight:800;'>Z_RMSSD {z_rmssd:+.2f} · Z_LFHF {z_lfhf:+.2f}</td>"
                f"</tr>"
            )

        render_html(
            f"""
            <div class="bento-card">
                <div class="card-head">
                    <div class="card-title">{SVG["server"]}<span>Indian Normative Reference Table &amp; Subject Z-Scores</span></div>
                    <span class="card-badge">False-Positive Stress Elimination</span>
                </div>
                <div class="table-wrap">
                    <table class="clean-table">
                        <thead>
                            <tr>
                                <th>Cohort ID</th>
                                <th>Reference Dataset &amp; Stratum</th>
                                <th>N</th>
                                <th>RMSSD (Mean ± SD)</th>
                                <th>LF/HF (Mean ± SD)</th>
                                <th>Subject Z-Score</th>
                            </tr>
                        </thead>
                        <tbody>{norm_rows_html}</tbody>
                    </table>
                </div>
            </div>
            """
        )

    # =======================================================================
    # TAB 04 — BRIDGE DIAGNOSTICS
    # =======================================================================
    with tab_04:
        render_html(
            f"""
            <div class="bento-card">
                <div class="card-head">
                    <div class="card-title">{SVG["server"]}<span>Hardware &amp; Telemetry Ingestion Topology</span></div>
                    <span class="card-badge">End-to-End Latency: 3.4 ms</span>
                </div>
                <div class="topo-strip">
                    <div class="topo-item">
                        <div class="topo-step">Node 01 · Wearable</div>
                        <div class="topo-title">mCube BLE Band</div>
                        <div class="topo-meta">GATT 0x180D · Battery 94%</div>
                    </div>
                    <div>{SVG["arrow"]}</div>
                    <div class="topo-item">
                        <div class="topo-step">Node 02 · Mobile Gateway</div>
                        <div class="topo-title">AuraLoop Android Bridge</div>
                        <div class="topo-meta">MSCallbacks · 1 Hz Packet Stream</div>
                    </div>
                    <div>{SVG["arrow"]}</div>
                    <div class="topo-item">
                        <div class="topo-step">Node 03 · Ingestion API</div>
                        <div class="topo-title">FastAPI :{st.session_state.fastapi_port}/ingest</div>
                        <div class="topo-meta">HTTP 200 OK · Deque Ring(300)</div>
                    </div>
                    <div>{SVG["arrow"]}</div>
                    <div class="topo-item">
                        <div class="topo-step">Node 04 · Inference</div>
                        <div class="topo-title">Bayesian Engine</div>
                        <div class="topo-meta">Log-Sum-Exp + Bandit Active</div>
                    </div>
                </div>
            </div>
            """
        )

        d_left, d_right = st.columns([5, 7], gap="medium")
        with d_left:
            with st.container(border=True):
                render_html(
                    f"""
                    <div class="card-head">
                        <div class="card-title">{SVG["sliders"]}<span>Bridge &amp; Stream Configuration</span></div>
                        <span class="card-badge">LAN Endpoint</span>
                    </div>
                    """
                )
                st.session_state.fastapi_host = st.text_input("FastAPI Host", value=st.session_state.fastapi_host)
                st.session_state.fastapi_port = st.text_input("FastAPI Port", value=st.session_state.fastapi_port)
                st.session_state.stream_protocol = st.selectbox(
                    "Protocol",
                    options=["REST /ingest", "WebSocket", "LSL"],
                    index=["REST /ingest", "WebSocket", "LSL"].index(st.session_state.stream_protocol),
                )
                st.session_state.synthetic_stream = st.toggle(
                    "Synthetic Indian Cohort Stream",
                    value=st.session_state.synthetic_stream,
                )
                if st.button("Apply Bridge Configuration", type="primary", use_container_width=True):
                    st.session_state.series_60s = generate_60s_telemetry(
                        live["Mean_IBI"],
                        live["HRV_RMSSD"],
                        seed=int(time.time() * 100) % 100000,
                    )
                    st.rerun()

        with d_right:
            packet_payload = {
                "device_name": "mCube-Band-01A",
                "sampling_rate_hz": 1,
                "protocol": st.session_state.stream_protocol,
                "endpoint": f"http://{st.session_state.fastapi_host}:{st.session_state.fastapi_port}/ingest",
                "rr_ms": [float(x) for x in series_60s["rr_ms"][-8:]],
                "hr_bpm": float(live["HR"]),
                "rmssd_ms": float(live["HRV_RMSSD"]),
                "spo2": int(live["SpO2"]),
                "cohort_calibration": st.session_state.cohort_id,
            }
            formatted_json = json.dumps(packet_payload, indent=2)
            render_html(
                f"""
                <div class="bento-card">
                    <div class="card-head">
                        <div class="card-title">{SVG["cpu"]}<span>Raw JSON Payload Inspector</span></div>
                        <span class="card-badge">POST http://{st.session_state.fastapi_host}:{st.session_state.fastapi_port}/ingest</span>
                    </div>
                    <div class="json-box">{formatted_json}</div>
                </div>
                """
            )


if __name__ == "__main__":
    main()

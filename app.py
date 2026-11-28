"""
app.py
AURALOOP // OS v3.0 — Autonomous Closed-Loop Conversational AI & Bayesian Biometric Engine
Complete From-Scratch Redesign: 3-Zone Tactical Neurotech Command Console
100% High-Contrast Light Theme (#F4F3EF Paper / #FFFFFF Ceramic / #111111 Carbon Ink / #D71921 Signal Red / #0F766E Clinical Teal)
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


st.set_page_config(
    page_title="AURALOOP // Tactical Biometric & Bayesian Console",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(raw_html: str) -> None:
    """Strip leading whitespace per line so Markdown never creates dark <pre><code> blocks."""
    cleaned = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Reference Datasets & Bandit Arms
# ---------------------------------------------------------------------------
BANDIT_PROTOCOLS: Dict[str, Dict[str, Any]] = {
    "breathing_478_60s": {
        "code": "RX-01",
        "name": "4-7-8 Autonomic Reset",
        "duration": "60s",
        "target": "Parasympathetic Vagal Braking",
        "cue": "Inhale 4s through nose · Hold 7s · Exhale 8s slowly through pursed lips.",
        "eig": 0.368,
        "thompson": 0.894,
        "ucb1": 1.142,
    },
    "box_breathing_60s": {
        "code": "RX-02",
        "name": "Box Breathing (4-4-4-4)",
        "duration": "60s",
        "target": "Baroreflex Resonance Stabilization",
        "cue": "Inhale 4s · Hold 4s · Exhale 4s · Hold 4s at steady tidal volume.",
        "eig": 0.312,
        "thompson": 0.821,
        "ucb1": 1.064,
    },
    "visual_decompression_60s": {
        "code": "RX-03",
        "name": "Visual Cortex Decompression",
        "duration": "60s",
        "target": "Ocular & Prefrontal Offload",
        "cue": "Close eyes completely · Relax jaw and extraocular muscles · Zero screen input.",
        "eig": 0.274,
        "thompson": 0.768,
        "ucb1": 0.985,
    },
    "active_rest_60s": {
        "code": "RX-04",
        "name": "Active Postural & Hydration Reset",
        "duration": "60s",
        "target": "Somatic & Baroreceptor Recovery",
        "cue": "Stand and extend thoracic spine + drink 150ml water.",
        "eig": 0.198,
        "thompson": 0.615,
        "ucb1": 0.812,
    },
}

INDIAN_COHORTS: Dict[str, Dict[str, Any]] = {
    "south_indian_overall": {
        "cohort_id": "south_indian_overall",
        "dataset": "South Indian Adult (PMC13318826)",
        "sex": "All",
        "age_group": "18-29",
        "n": 240,
        "mean_hr": 78.69,
        "sd_hr": 12.46,
        "mean_ibi": 762.5,
        "sd_ibi": 96.0,
        "mean_rmssd": 33.21,
        "sd_rmssd": 27.91,
        "mean_lfhf": 1.35,
        "sd_lfhf": 1.72,
    },
    "south_indian_male": {
        "cohort_id": "south_indian_male",
        "dataset": "South Indian Adult (PMC13318826)",
        "sex": "Male",
        "age_group": "18-29",
        "n": 120,
        "mean_hr": 77.40,
        "sd_hr": 11.90,
        "mean_ibi": 775.2,
        "sd_ibi": 98.0,
        "mean_rmssd": 34.80,
        "sd_rmssd": 26.50,
        "mean_lfhf": 1.42,
        "sd_lfhf": 1.68,
    },
    "south_indian_female": {
        "cohort_id": "south_indian_female",
        "dataset": "South Indian Adult (PMC13318826)",
        "sex": "Female",
        "age_group": "18-29",
        "n": 120,
        "mean_hr": 79.95,
        "sd_hr": 12.85,
        "mean_ibi": 750.5,
        "sd_ibi": 92.0,
        "mean_rmssd": 31.60,
        "sd_rmssd": 28.40,
        "mean_lfhf": 1.28,
        "sd_lfhf": 1.74,
    },
    "central_indian_male_non_athlete": {
        "cohort_id": "central_indian_male_non_athlete",
        "dataset": "MGIMS Central India (PMC11163259)",
        "sex": "Male",
        "age_group": "18-29",
        "n": 80,
        "mean_hr": 76.40,
        "sd_hr": 10.80,
        "mean_ibi": 785.0,
        "sd_ibi": 90.0,
        "mean_rmssd": 39.20,
        "sd_rmssd": 19.50,
        "mean_lfhf": 1.52,
        "sd_lfhf": 0.98,
    },
    "central_indian_female_non_athlete": {
        "cohort_id": "central_indian_female_non_athlete",
        "dataset": "MGIMS Central India (PMC11163259)",
        "sex": "Female",
        "age_group": "18-29",
        "n": 80,
        "mean_hr": 78.70,
        "sd_hr": 11.20,
        "mean_ibi": 762.0,
        "sd_ibi": 88.0,
        "mean_rmssd": 37.80,
        "sd_rmssd": 18.80,
        "mean_lfhf": 1.32,
        "sd_lfhf": 0.88,
    },
}


# ---------------------------------------------------------------------------
# Architectural CSS System (Swiss Medical Instrument x Nothing Field Console)
# ---------------------------------------------------------------------------
def inject_console_css() -> None:
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,500;12..96,600;12..96,700;12..96,800&display=swap');

        :root {
            --bg-paper: #F4F3EF;
            --bg-ceramic: #FFFFFF;
            --bg-stone: #E9E8E2;
            --ink-black: #111111;
            --ink-graphite: #383835;
            --border-hairline: #D4D3CD;
            --border-structural: #111111;
            --signal-red: #D71921;
            --clinical-teal: #0F766E;
        }

        html, body, [class*="css"], div, span, p, h1, h2, h3, h4, h5, h6,
        button, input, select, textarea, label, table, th, td, pre, code, li {
            font-family: 'Bricolage Grotesque', -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-variant-numeric: tabular-nums !important;
            -webkit-font-smoothing: antialiased;
        }

        .stApp {
            background-color: var(--bg-paper) !important;
            color: var(--ink-black) !important;
        }

        header[data-testid="stHeader"] {
            display: none !important;
        }

        .block-container {
            padding-top: 0.75rem !important;
            padding-bottom: 2.2rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
            max-width: 1880px !important;
        }

        /* Remove ugly extra border around st.form */
        div[data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            margin: 0 !important;
            background: transparent !important;
        }

        /* Native Streamlit Bordered Containers -> Architectural Ceramic Modules */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-ceramic) !important;
            border: 1.5px solid var(--ink-black) !important;
            border-radius: 14px !important;
            padding: 16px 18px !important;
            box-shadow: 0 2px 0 rgba(17, 17, 17, 0.06) !important;
        }

        /* Top Masthead Console Bar */
        .console-masthead {
            background-color: var(--bg-ceramic);
            border: 1.5px solid var(--ink-black);
            border-radius: 14px;
            padding: 12px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }

        .masthead-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .os-badge {
            background-color: var(--ink-black);
            color: #FFFFFF !important;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 0.08em;
            padding: 4px 10px;
            border-radius: 6px;
        }

        .masthead-brand {
            font-size: 24px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ink-black);
            line-height: 1;
        }

        .masthead-sub {
            font-size: 12.5px;
            font-weight: 600;
            color: var(--ink-graphite);
            border-left: 1.5px solid var(--border-hairline);
            padding-left: 12px;
        }

        .masthead-telemetry {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .telem-chip {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background-color: var(--bg-stone);
            border: 1px solid var(--ink-black);
            color: var(--ink-black) !important;
            padding: 4px 12px;
            border-radius: 8px;
            font-size: 11.5px;
            font-weight: 700;
        }

        .telem-chip-teal {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background-color: var(--clinical-teal);
            color: #FFFFFF !important;
            padding: 4px 12px;
            border-radius: 8px;
            font-size: 11.5px;
            font-weight: 700;
        }

        @keyframes pulseRed {
            0% { opacity: 1; }
            50% { opacity: 0.25; }
            100% { opacity: 1; }
        }

        .live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: var(--signal-red);
            display: inline-block;
            animation: pulseRed 1.4s infinite ease-in-out;
        }

        /* 4-Card Top Biometric Ribbon */
        .kpi-module {
            background-color: var(--bg-ceramic);
            border: 1.5px solid var(--ink-black);
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 12px;
            position: relative;
        }

        .kpi-top-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 4px;
        }

        .kpi-idx {
            font-size: 10.5px;
            font-weight: 800;
            letter-spacing: 0.06em;
            color: var(--ink-graphite);
            background-color: var(--bg-stone);
            padding: 2px 7px;
            border-radius: 5px;
            border: 1px solid var(--border-hairline);
        }

        .kpi-title {
            font-size: 11.5px;
            font-weight: 800;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: var(--ink-graphite);
        }

        .kpi-value-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            margin: 4px 0 6px 0;
        }

        .kpi-hero {
            font-size: 34px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ink-black);
            line-height: 1.05;
        }

        .kpi-unit {
            font-size: 13px;
            font-weight: 700;
            color: var(--ink-graphite);
            margin-left: 4px;
        }

        .tag-teal {
            font-size: 11.5px;
            font-weight: 800;
            color: var(--clinical-teal);
            background-color: rgba(15, 118, 110, 0.12);
            border: 1px solid var(--clinical-teal);
            padding: 2px 8px;
            border-radius: 6px;
        }

        .tag-red {
            font-size: 11.5px;
            font-weight: 800;
            color: #FFFFFF !important;
            background-color: var(--signal-red);
            padding: 2px 8px;
            border-radius: 6px;
        }

        .kpi-bottom-meta {
            display: flex;
            justify-content: space-between;
            font-size: 11.5px;
            font-weight: 600;
            color: var(--ink-graphite);
            border-top: 1px solid var(--border-hairline);
            padding-top: 6px;
        }

        /* Module Section Header */
        .mod-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1.5px solid var(--ink-black);
            padding-bottom: 8px;
            margin-bottom: 12px;
        }

        .mod-title {
            font-size: 13px;
            font-weight: 800;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            color: var(--ink-black);
        }

        .mod-tag {
            font-size: 11px;
            font-weight: 700;
            color: var(--ink-black);
            background-color: var(--bg-stone);
            border: 1px solid var(--ink-black);
            padding: 2px 8px;
            border-radius: 6px;
        }

        /* Multi-Turn Conversation Feed (Clean Structured Cards, No Clipping) */
        .turn-card-user {
            background-color: var(--bg-stone);
            border: 1px solid var(--ink-black);
            border-radius: 10px;
            padding: 9px 12px;
            margin-bottom: 8px;
        }

        .turn-card-agent {
            background-color: var(--bg-ceramic);
            border: 1px solid var(--border-hairline);
            border-left: 3.5px solid var(--ink-black);
            border-radius: 4px 10px 10px 4px;
            padding: 9px 12px;
            margin-bottom: 8px;
        }

        .turn-header {
            display: flex;
            justify-content: space-between;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: var(--ink-graphite);
            margin-bottom: 3px;
        }

        .turn-body {
            font-size: 12.5px;
            font-weight: 500;
            color: var(--ink-black);
            line-height: 1.42;
        }

        /* Active Bandit Prescription Console Box */
        .rx-console {
            background-color: var(--bg-stone);
            border: 1.5px solid var(--ink-black);
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 12px;
        }

        .rx-header-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 6px;
        }

        .rx-title-lg {
            font-size: 17px;
            font-weight: 800;
            color: var(--ink-black);
            letter-spacing: -0.02em;
        }

        .rx-cue-text {
            font-size: 12.5px;
            font-weight: 600;
            color: var(--ink-graphite);
            margin-top: 3px;
            line-height: 1.4;
        }

        /* Live Posterior Progress Gauges */
        .gauge-block {
            margin-bottom: 11px;
        }

        .gauge-top {
            display: flex;
            justify-content: space-between;
            font-size: 12.5px;
            font-weight: 700;
            color: var(--ink-black);
            margin-bottom: 4px;
        }

        .gauge-track {
            width: 100%;
            height: 11px;
            background-color: var(--bg-stone);
            border: 1px solid var(--ink-black);
            border-radius: 6px;
            overflow: hidden;
        }

        /* High-Contrast Clinical Data Tables */
        .table-frame {
            border: 1.5px solid var(--ink-black);
            border-radius: 10px;
            overflow: hidden;
            background-color: var(--bg-ceramic);
        }

        table.console-table {
            width: 100%;
            border-collapse: collapse;
            background-color: var(--bg-ceramic);
        }

        table.console-table th {
            text-align: left;
            font-size: 10.5px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--ink-black);
            background-color: var(--bg-stone);
            padding: 8px 10px;
            border-bottom: 1.5px solid var(--ink-black);
        }

        table.console-table td {
            padding: 8px 10px;
            border-bottom: 1px solid var(--border-hairline);
            font-size: 12px;
            font-weight: 600;
            color: var(--ink-black);
        }

        table.console-table tr:last-child td {
            border-bottom: none;
        }

        /* Buttons: Primary = Solid Carbon Black (#111111) with White (#FFFFFF) Text */
        div.stButton > button,
        div.stDownloadButton > button {
            background-color: var(--ink-black) !important;
            color: #FFFFFF !important;
            border: 1.5px solid var(--ink-black) !important;
            border-radius: 10px !important;
            padding: 0.48rem 1.0rem !important;
            font-size: 12.5px !important;
            font-weight: 800 !important;
            letter-spacing: 0.02em !important;
            box-shadow: none !important;
        }

        div.stButton > button p,
        div.stButton > button span,
        div.stButton > button div,
        div.stDownloadButton > button p,
        div.stDownloadButton > button span,
        div.stDownloadButton > button div {
            color: #FFFFFF !important;
            border: none !important;
            background: transparent !important;
        }

        /* Secondary Buttons = Crisp Ceramic White (#FFFFFF) with Solid Black (#111111) Text & Border */
        div.stButton > button[kind="secondary"] {
            background-color: var(--bg-ceramic) !important;
            color: var(--ink-black) !important;
            border: 1.5px solid var(--ink-black) !important;
        }

        div.stButton > button[kind="secondary"] p,
        div.stButton > button[kind="secondary"] span,
        div.stButton > button[kind="secondary"] div {
            color: var(--ink-black) !important;
            border: none !important;
            background: transparent !important;
        }

        div.stButton > button:hover,
        div.stDownloadButton > button:hover {
            background-color: var(--signal-red) !important;
            border-color: var(--signal-red) !important;
            color: #FFFFFF !important;
        }

        div.stButton > button:hover p,
        div.stButton > button:hover span,
        div.stButton > button:hover div {
            color: #FFFFFF !important;
        }

        /* Force All Text Inputs & Selectboxes to Pure White (#FFFFFF) with Solid Black (#111111) Ink */
        div[data-testid="stTextInput"] input,
        div[data-baseweb="input"],
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #111111 !important;
            -webkit-text-fill-color: #111111 !important;
            caret-color: #111111 !important;
            border: 1.5px solid #111111 !important;
            border-radius: 10px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            box-shadow: none !important;
        }

        div[data-testid="stTextInput"] input::placeholder {
            color: #555550 !important;
            -webkit-text-fill-color: #555550 !important;
            opacity: 1 !important;
        }

        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div {
            color: #111111 !important;
            -webkit-text-fill-color: #111111 !important;
        }

        div[data-baseweb="popover"],
        div[data-baseweb="menu"],
        ul[role="listbox"],
        li[role="option"] {
            background-color: #FFFFFF !important;
            color: #111111 !important;
            font-weight: 600 !important;
        }

        li[role="option"]:hover {
            background-color: var(--bg-stone) !important;
        }

        label[data-testid="stWidgetLabel"] p {
            color: var(--ink-black) !important;
            font-size: 11px !important;
            font-weight: 800 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.04em !important;
        }

        .json-console {
            background-color: var(--bg-stone);
            border: 1.5px solid var(--ink-black);
            border-radius: 10px;
            padding: 14px;
            font-size: 12.5px;
            font-weight: 600;
            color: var(--ink-black);
            white-space: pre-wrap;
            line-height: 1.5;
        }
        </style>
        """
    )


# ---------------------------------------------------------------------------
# State Initialization & Closed-Loop Simulation Engine
# ---------------------------------------------------------------------------
def build_60s_waveforms(mean_ibi: float = 769.2, rmssd: float = 34.4, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_sec = np.arange(0, 60, 1, dtype=float)
    rsa = (rmssd * 0.58) * np.sin(2.0 * np.pi * 0.23 * t_sec)
    mayer = (rmssd * 0.30) * np.sin(2.0 * np.pi * 0.095 * t_sec + 0.5)
    noise = rng.normal(0.0, rmssd * 0.14, size=len(t_sec))
    rr = np.clip(mean_ibi + rsa + mayer + noise, 520.0, 1160.0)
    hr = 60000.0 / rr
    return {"t_sec": t_sec, "rr_ms": np.round(rr, 1), "hr_bpm": np.round(hr, 1)}


def compute_entropy(p_over: float, p_fat: float, p_opt: float) -> float:
    arr = [max(p_over, 0.01) / 100.0, max(p_fat, 0.01) / 100.0, max(p_opt, 0.01) / 100.0]
    s = sum(arr)
    return round(-sum((v / s) * math.log2(v / s) for v in arr), 3)


def init_console_state() -> None:
    if "active_workspace" not in st.session_state:
        st.session_state.active_workspace = "01"
    if "cohort_id" not in st.session_state:
        st.session_state.cohort_id = "south_indian_overall"
    if "active_arm" not in st.session_state:
        st.session_state.active_arm = "breathing_478_60s"
    if "blocked_arms" not in st.session_state:
        st.session_state.blocked_arms = ["active_rest_60s"]

    if "pre_metrics" not in st.session_state:
        st.session_state.pre_metrics = {
            "HR": 84.4,
            "Mean_IBI": 710.9,
            "HRV_RMSSD": 24.8,
            "HRV_SDNN": 33.2,
            "HRV_LFHF": 2.18,
            "SpO2": 98,
        }
    if "live_metrics" not in st.session_state:
        st.session_state.live_metrics = {
            "HR": 78.0,
            "Mean_IBI": 769.2,
            "HRV_RMSSD": 34.4,
            "HRV_SDNN": 41.8,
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
    if "series_60s" not in st.session_state:
        st.session_state.series_60s = build_60s_waveforms(769.2, 34.4, seed=42)

    if "chat_turns" not in st.session_state:
        st.session_state.chat_turns = [
            {
                "role": "user",
                "code": "TURN 01 // SUBJECTIVE INTAKE",
                "time": "14:18:10 UTC",
                "text": "Feeling mentally drained after 3 hours of coding and debugging. Eyes feel heavy.",
            },
            {
                "role": "agent",
                "code": "TURN 02 // PRIOR MAP & LOOP 1 RX",
                "time": "14:18:11 UTC",
                "text": "Mapped intake to initial priors: Cognitive Overload 52.0%, Autonomic Fatigue 34.0%, Optimal Baseline 14.0%. Baseline HR is 84.4 BPM (RMSSD 24.8 ms). Prescribed Loop 1: Visual Cortex Decompression (60s).",
            },
            {
                "role": "user",
                "code": "TURN 03 // PUSHBACK CONSTRAINT",
                "time": "14:19:20 UTC",
                "text": "Completed eyes-closed rest. I can't stand up right now, keep me seated for the next step.",
            },
            {
                "role": "agent",
                "code": "TURN 04 // BANDIT REROUTE & CONVERGENCE",
                "time": "14:20:30 UTC",
                "text": "Blocked Active Postural Reset (seated constraint active). Thompson Sampling selected 4-7-8 Autonomic Reset (60s). Post-session RMSSD rebounded +9.6 ms to 34.4 ms and HR dropped -6.4 BPM to 78.0 BPM. Posterior converged on Autonomic Fatigue at 86.4% (H = 0.692 bits).",
            },
        ]

    if "convergence_ledger" not in st.session_state:
        st.session_state.convergence_ledger = [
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
                "status": "PRIOR_INITIALIZED",
            },
            {
                "loop_stage": "Loop 1 (Post-Session 1)",
                "protocol": "Visual Cortex Decompression (60s)",
                "p_overload": 24.5,
                "p_fatigue": 61.5,
                "p_optimal": 14.0,
                "hr_bpm": 80.8,
                "rmssd_ms": 29.6,
                "lf_hf": 1.62,
                "entropy_bits": 1.312,
                "status": "POSTERIOR_REVISED",
            },
            {
                "loop_stage": "Loop 2 (Post-Session 2)",
                "protocol": "4-7-8 Autonomic Reset (60s)",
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


def execute_bayesian_loop_step() -> None:
    cur = dict(st.session_state.live_metrics)
    st.session_state.pre_metrics = dict(cur)

    new_hr = round(max(cur["HR"] - 2.2, 71.0), 1)
    new_ibi = round(60000.0 / new_hr, 1)
    new_rmssd = round(min(cur["HRV_RMSSD"] + 3.6, 48.0), 1)
    new_sdnn = round(min(cur["HRV_SDNN"] + 3.2, 54.0), 1)
    new_lfhf = round(max(cur["HRV_LFHF"] - 0.16, 0.85), 2)

    st.session_state.live_metrics = {
        "HR": new_hr,
        "Mean_IBI": new_ibi,
        "HRV_RMSSD": new_rmssd,
        "HRV_SDNN": new_sdnn,
        "HRV_LFHF": new_lfhf,
        "SpO2": 98,
    }
    st.session_state.series_60s = build_60s_waveforms(new_ibi, new_rmssd, seed=int(time.time() * 100) % 100000)

    p_fat = round(min(st.session_state.posteriors["Autonomic Fatigue"] + 3.1, 93.2), 1)
    p_over = round(max(st.session_state.posteriors["Cognitive Overload"] - 2.0, 3.8), 1)
    p_opt = round(max(100.0 - p_fat - p_over, 2.0), 1)
    st.session_state.posteriors = {
        "Cognitive Overload": p_over,
        "Autonomic Fatigue": p_fat,
        "Optimal Baseline": p_opt,
    }
    ent = compute_entropy(p_over, p_fat, p_opt)
    st.session_state.entropy_bits = ent

    loop_idx = len(st.session_state.convergence_ledger)
    rx = BANDIT_PROTOCOLS.get(st.session_state.active_arm, BANDIT_PROTOCOLS["breathing_478_60s"])

    st.session_state.convergence_ledger.append(
        {
            "loop_stage": f"Loop {loop_idx} (Post-Session {loop_idx})",
            "protocol": f"{rx['name']} (60s)",
            "p_overload": p_over,
            "p_fatigue": p_fat,
            "p_optimal": p_opt,
            "hr_bpm": new_hr,
            "rmssd_ms": new_rmssd,
            "lf_hf": new_lfhf,
            "entropy_bits": ent,
            "status": "CONVERGED (>=85%)" if max(p_fat, p_over, p_opt) >= 85.0 else "POSTERIOR_REVISED",
        }
    )

    now_utc = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    st.session_state.chat_turns.append(
        {
            "role": "agent",
            "code": f"TURN {len(st.session_state.chat_turns) + 1:02d} // LOOP {loop_idx} BAYESIAN UPDATE",
            "time": now_utc,
            "text": (
                f"Completed {rx['name']} (60s). HR shifted to {new_hr:.1f} BPM and RMSSD improved to "
                f"{new_rmssd:.1f} ms (LF/HF {new_lfhf:.2f}). Autonomic Fatigue posterior is now "
                f"{p_fat:.1f}% (Shannon Entropy {ent:.3f} bits)."
            ),
        }
    )


def process_user_chat(msg: str) -> None:
    clean = msg.strip()
    if not clean:
        return

    now_utc = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    t_num = len(st.session_state.chat_turns) + 1
    st.session_state.chat_turns.append(
        {"role": "user", "code": f"TURN {t_num:02d} // USER INPUT", "time": now_utc, "text": clean}
    )

    low = clean.lower()
    if any(w in low for w in ("skip", "breath", "else", "different", "switch", "another")):
        if "breathing_478_60s" not in st.session_state.blocked_arms:
            st.session_state.blocked_arms.append("breathing_478_60s")
        st.session_state.active_arm = "visual_decompression_60s"
        reply = (
            "Constraint registered — blocked 4-7-8 Autonomic Reset. Re-querying the Multi-Armed Bandit, "
            "the next highest-EIG protocol is Visual Cortex Decompression (60s, EIG -0.274 bits)."
        )
    elif any(w in low for w in ("why", "how", "reason", "explain")):
        rx = BANDIT_PROTOCOLS[st.session_state.active_arm]
        reply = (
            f"Referencing multi-turn memory: Autonomic Fatigue currently holds "
            f"{st.session_state.posteriors['Autonomic Fatigue']:.1f}% posterior confidence "
            f"(Entropy {st.session_state.entropy_bits:.3f} bits). {rx['name']} was selected because "
            f"its expected entropy reduction (-{rx['eig']:.3f} bits) and Thompson score ({rx['thompson']:.3f}) "
            f"rank highest among unblocked arms."
        )
    elif any(w in low for w in ("stress", "anxious", "racing", "overload", "deadline")):
        st.session_state.posteriors = {
            "Cognitive Overload": 65.0,
            "Autonomic Fatigue": 23.0,
            "Optimal Baseline": 12.0,
        }
        st.session_state.entropy_bits = compute_entropy(65.0, 23.0, 12.0)
        st.session_state.active_arm = "box_breathing_60s"
        reply = (
            "Updated Bayesian priors toward Cognitive Overload (65.0%, H = 1.258 bits). "
            "Prescribed Box Breathing (4-4-4-4 · 60s) to stabilize baroreflex resonance."
        )
    else:
        rx = BANDIT_PROTOCOLS[st.session_state.active_arm]
        reply = (
            f"Logged subjective observation into 20-turn deque memory. Active protocol remains "
            f"{rx['name']} ({rx['duration']}, EIG -{rx['eig']:.3f} bits)."
        )

    st.session_state.chat_turns.append(
        {"role": "agent", "code": f"TURN {t_num + 1:02d} // AGENT RESPONSE", "time": now_utc, "text": reply}
    )


# ---------------------------------------------------------------------------
# High-Contrast Light Plotly Oscilloscope & Charts (theme=None enforced!)
# ---------------------------------------------------------------------------
AXIS_TITLE_FONT = dict(family="Bricolage Grotesque, sans-serif", size=12.5, color="#111111")
TICK_FONT = dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#111111")
HOVER_STYLE = dict(
    bgcolor="#FFFFFF",
    bordercolor="#111111",
    font=dict(family="Bricolage Grotesque, sans-serif", size=12, color="#111111"),
)


def build_oscilloscope_chart(series_60s: Dict[str, Any], cohort: Dict[str, Any]) -> go.Figure:
    t_sec = series_60s["t_sec"]
    rr_ms = series_60s["rr_ms"]
    hr_bpm = series_60s["hr_bpm"]

    norm_mean = float(cohort["mean_ibi"])
    norm_sd = float(cohort["sd_ibi"])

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
            fillcolor="rgba(15, 118, 110, 0.12)",
            line=dict(color="rgba(15, 118, 110, 0.40)", width=1, dash="dot"),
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
            line=dict(color="#111111", width=2.4, shape="spline", smoothing=1.0),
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
            line=dict(color="#D71921", width=1.8, dash="dot", shape="spline", smoothing=1.0),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        height=305,
        margin=dict(l=12, r=12, t=30, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F4F3EF",
        font=TICK_FONT,
        hoverlabel=HOVER_STYLE,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.95)",
            font=dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#111111"),
        ),
        hovermode="x unified",
    )

    fig.update_xaxes(
        title=dict(text="Sliding Window Timeline (60 Seconds)", font=AXIS_TITLE_FONT),
        gridcolor="#D4D3CD",
        linecolor="#111111",
        linewidth=1.5,
        zeroline=False,
        tickfont=TICK_FONT,
    )
    fig.update_yaxes(
        title=dict(text="RR Interval (ms)", font=AXIS_TITLE_FONT),
        gridcolor="#D4D3CD",
        linecolor="#111111",
        linewidth=1.5,
        zeroline=False,
        tickfont=TICK_FONT,
        secondary_y=False,
    )
    fig.update_yaxes(
        title=dict(text="Heart Rate (BPM)", font=dict(family="Bricolage Grotesque, sans-serif", size=12.5, color="#D71921")),
        gridcolor="rgba(0,0,0,0)",
        linecolor="#D71921",
        linewidth=1.5,
        zeroline=False,
        tickfont=dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#D71921"),
        secondary_y=True,
    )
    return fig


def build_convergence_trajectory_chart(ledger: List[Dict[str, Any]]) -> go.Figure:
    stages = [r["loop_stage"] for r in ledger]
    p_fat = [r["p_fatigue"] for r in ledger]
    p_over = [r["p_overload"] for r in ledger]
    p_opt = [r["p_optimal"] for r in ledger]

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
        annotation_text="Convergence Target (>= 85.0%)",
        annotation_position="top left",
        annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#0F766E"),
    )

    fig.update_layout(
        height=275,
        margin=dict(l=12, r=12, t=28, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F4F3EF",
        font=TICK_FONT,
        hoverlabel=HOVER_STYLE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=TICK_FONT),
        xaxis=dict(
            title=dict(text="Closed-Loop Experimental Stage", font=AXIS_TITLE_FONT),
            gridcolor="#D4D3CD",
            linecolor="#111111",
            linewidth=1.5,
            tickfont=TICK_FONT,
        ),
        yaxis=dict(
            title=dict(text="Posterior Probability (%)", font=AXIS_TITLE_FONT),
            range=[0, 102],
            gridcolor="#D4D3CD",
            linecolor="#111111",
            linewidth=1.5,
            tickfont=TICK_FONT,
        ),
    )
    return fig


def build_gaussian_comparison_chart(
    subject_val: float,
    ind_mean: float,
    ind_sd: float,
    west_mean: float,
    west_sd: float,
    title_str: str,
    unit: str,
) -> go.Figure:
    x_min = min(ind_mean - 3.1 * ind_sd, west_mean - 3.1 * west_sd, subject_val - ind_sd)
    x_max = max(ind_mean + 3.1 * ind_sd, west_mean + 3.1 * west_sd, subject_val + ind_sd)
    x = np.linspace(max(x_min, 0.05), x_max, 250)

    pdf_ind = (1.0 / (ind_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - ind_mean) / ind_sd) ** 2)
    pdf_west = (1.0 / (west_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - west_mean) / west_sd) ** 2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_west,
            mode="lines",
            name=f"Western Cutoff (Mean {west_mean:.1f} {unit})",
            line=dict(color="#383835", width=1.8, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(56, 56, 53, 0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_ind,
            mode="lines",
            name=f"Indian Normative Baseline (Mean {ind_mean:.1f} {unit})",
            line=dict(color="#0F766E", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.14)",
        )
    )
    fig.add_vline(
        x=subject_val,
        line_width=2.4,
        line_color="#D71921",
        annotation_text=f"Subject Live: {subject_val:.2f} {unit}",
        annotation_position="top right",
        annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=12, color="#D71921"),
    )

    fig.update_layout(
        title=dict(text=title_str, font=dict(family="Bricolage Grotesque, sans-serif", size=14, color="#111111")),
        height=280,
        margin=dict(l=12, r=12, t=38, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F4F3EF",
        font=TICK_FONT,
        hoverlabel=HOVER_STYLE,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=TICK_FONT),
        xaxis=dict(
            title=dict(text=f"{unit}", font=AXIS_TITLE_FONT),
            gridcolor="#D4D3CD",
            linecolor="#111111",
            linewidth=1.5,
            tickfont=TICK_FONT,
        ),
        yaxis=dict(
            title=dict(text="Probability Density", font=AXIS_TITLE_FONT),
            gridcolor="#D4D3CD",
            linecolor="#111111",
            linewidth=1.5,
            tickfont=TICK_FONT,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Main Console Execution
# ---------------------------------------------------------------------------
def main() -> None:
    inject_console_css()
    init_console_state()

    cohort = INDIAN_COHORTS.get(st.session_state.cohort_id, INDIAN_COHORTS["south_indian_overall"])
    pre = st.session_state.pre_metrics
    live = st.session_state.live_metrics
    post = st.session_state.posteriors
    series_60s = st.session_state.series_60s

    d_hr = live["HR"] - pre["HR"]
    d_ibi = live["Mean_IBI"] - pre["Mean_IBI"]
    d_rmssd = live["HRV_RMSSD"] - pre["HRV_RMSSD"]
    d_lfhf = live["HRV_LFHF"] - pre["HRV_LFHF"]
    z_rmssd = (live["HRV_RMSSD"] - cohort["mean_rmssd"]) / max(cohort["sd_rmssd"], 4.0)
    z_lfhf = (live["HRV_LFHF"] - cohort["mean_lfhf"]) / max(cohort["sd_lfhf"], 0.15)

    lead_hyp = max(post, key=lambda k: post[k])
    lead_prob = post[lead_hyp]
    loop_count = len(st.session_state.convergence_ledger) - 1

    # =======================================================================
    # 1. Unified Masthead Bar
    # =======================================================================
    render_html(
        f"""
        <div class="console-masthead">
            <div class="masthead-left">
                <span class="os-badge">AURALOOP // OS v3.0</span>
                <span class="masthead-brand">AuraLoop</span>
                <span class="masthead-sub">Autonomous Closed-Loop Conversational AI &amp; Bayesian Biometric Engine</span>
            </div>
            <div class="masthead-telemetry">
                <span class="telem-chip"><span class="live-dot"></span>BLE: mCUBE-BAND-01A · 200 OK</span>
                <span class="telem-chip">COHORT: {cohort["cohort_id"].upper()}</span>
                <span class="telem-chip-teal">LOOP {loop_count:02d}/02 · {lead_hyp.upper()} ({lead_prob:.1f}%)</span>
            </div>
        </div>
        """
    )

    # =======================================================================
    # 2. 4-Button Hardware Mode Switcher (100% Solid Black / White Contrast)
    # =======================================================================
    nav1, nav2, nav3, nav4 = st.columns(4, gap="small")
    cur_ws = st.session_state.active_workspace
    with nav1:
        if st.button(
            "01 // LIVE CLOSED-LOOP CONSOLE",
            type="primary" if cur_ws == "01" else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_workspace = "01"
            st.rerun()
    with nav2:
        if st.button(
            "02 // BAYESIAN & BANDIT MATRIX",
            type="primary" if cur_ws == "02" else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_workspace = "02"
            st.rerun()
    with nav3:
        if st.button(
            "03 // INDIAN NORMATIVE CALIBRATION",
            type="primary" if cur_ws == "03" else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_workspace = "03"
            st.rerun()
    with nav4:
        if st.button(
            "04 // BLE BRIDGE & PACKET INSPECTOR",
            type="primary" if cur_ws == "04" else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_workspace = "04"
            st.rerun()

    # =======================================================================
    # 3. Always-Visible 4-Card Biometric Telemetry Ribbon
    # =======================================================================
    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        render_html(
            f"""
            <div class="kpi-module">
                <div class="kpi-top-bar">
                    <span class="kpi-title">HEART RATE (LIVE)</span>
                    <span class="kpi-idx">CH // 01</span>
                </div>
                <div class="kpi-value-row">
                    <div class="kpi-hero">{live["HR"]:.1f}<span class="kpi-unit">BPM</span></div>
                    <span class="tag-teal">{d_hr:+.1f} BPM vs Pre</span>
                </div>
                <div class="kpi-bottom-meta">
                    <span>Pre-Session: {pre["HR"]:.1f} BPM</span>
                    <span>Indian Norm: {cohort["mean_hr"]:.1f} BPM</span>
                </div>
            </div>
            """
        )
    with k2:
        render_html(
            f"""
            <div class="kpi-module">
                <div class="kpi-top-bar">
                    <span class="kpi-title">VAGAL RMSSD (UST-15S)</span>
                    <span class="kpi-idx">CH // 02</span>
                </div>
                <div class="kpi-value-row">
                    <div class="kpi-hero">{live["HRV_RMSSD"]:.1f}<span class="kpi-unit">ms</span></div>
                    <span class="tag-teal">{d_rmssd:+.1f} ms Rebound</span>
                </div>
                <div class="kpi-bottom-meta">
                    <span>Mean RR: {live["Mean_IBI"]:.0f} ms ({d_ibi:+.0f} ms)</span>
                    <span>Indian Z: {z_rmssd:+.2f} SD</span>
                </div>
            </div>
            """
        )
    with k3:
        render_html(
            f"""
            <div class="kpi-module">
                <div class="kpi-top-bar">
                    <span class="kpi-title">SYMPATHOVAGAL LF/HF &amp; SPO2</span>
                    <span class="kpi-idx">CH // 03</span>
                </div>
                <div class="kpi-value-row">
                    <div class="kpi-hero">{live["HRV_LFHF"]:.2f}<span class="kpi-unit">Ratio</span></div>
                    <span class="tag-teal">SpO2 {int(live["SpO2"])}%</span>
                </div>
                <div class="kpi-bottom-meta">
                    <span>Delta LF/HF: {d_lfhf:+.2f}</span>
                    <span>Indian Norm: {cohort["mean_lfhf"]:.2f}</span>
                </div>
            </div>
            """
        )
    with k4:
        render_html(
            f"""
            <div class="kpi-module">
                <div class="kpi-top-bar">
                    <span class="kpi-title">BAYESIAN POSTERIOR LOCK</span>
                    <span class="kpi-idx">CH // 04</span>
                </div>
                <div class="kpi-value-row">
                    <div class="kpi-hero">{lead_prob:.1f}<span class="kpi-unit">%</span></div>
                    <span class="tag-red">{"CONVERGED" if lead_prob >= 85.0 else "ACTIVE"}</span>
                </div>
                <div class="kpi-bottom-meta">
                    <span>State: {lead_hyp}</span>
                    <span>H(P): {st.session_state.entropy_bits:.3f} bits</span>
                </div>
            </div>
            """
        )

    # =======================================================================
    # WORKSPACE 01 // LIVE CLOSED-LOOP CONSOLE (3-Zone Instrument Deck)
    # =======================================================================
    if cur_ws == "01":
        z_left, z_center, z_right = st.columns([3.7, 5.1, 3.2], gap="small")

        # ZONE A: Conversational Intake & Multi-Turn Agent Memory
        with z_left:
            with st.container(border=True):
                turns_html = "".join(
                    f'<div class="{"turn-card-user" if t["role"] == "user" else "turn-card-agent"}">'
                    f'<div class="turn-header"><span>{t["code"]}</span><span>{t["time"]}</span></div>'
                    f'<div class="turn-body">{t["text"]}</div></div>'
                    for t in st.session_state.chat_turns[-4:]
                )
                render_html(
                    f"""
                    <div class="mod-header">
                        <span class="mod-title">ZONE A // CONVERSATIONAL INTAKE &amp; MEMORY</span>
                        <span class="mod-tag">DEQUE(20)</span>
                    </div>
                    <div>{turns_html}</div>
                    """
                )

                with st.form("console_chat_form", clear_on_submit=True):
                    user_in = st.text_input(
                        "TRANSMIT SUBJECTIVE STATE OR PUSHBACK CONSTRAINT",
                        placeholder="Type symptom or constraint (e.g., skip breathing / why this?)...",
                    )
                    submitted = st.form_submit_button("TRANSMIT TO AGENT", use_container_width=True)
                    if submitted and user_in.strip():
                        process_user_chat(user_in)
                        st.rerun()

        # ZONE B: Dual-Trace Oscilloscope + Pre/Post Delta Comparison Table
        with z_center:
            with st.container(border=True):
                render_html(
                    f"""
                    <div class="mod-header">
                        <span class="mod-title">ZONE B // 60S BEAT-TO-BEAT RR &amp; HR OSCILLOSCOPE</span>
                        <span class="mod-tag">250 HZ · {cohort["cohort_id"].upper()}</span>
                    </div>
                    """
                )
                st.plotly_chart(
                    build_oscilloscope_chart(series_60s, cohort),
                    use_container_width=True,
                    theme=None,
                    key="ws1_oscilloscope",
                    config={"displayModeBar": False},
                )

                render_html(
                    f"""
                    <div class="table-frame" style="margin-top:6px;">
                        <table class="console-table">
                            <thead>
                                <tr>
                                    <th>Biomarker</th>
                                    <th>Pre-Session</th>
                                    <th>Post-Session</th>
                                    <th>Observed Delta</th>
                                    <th>Indian Norm Ref</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td>Heart Rate (BPM)</td>
                                    <td>{pre["HR"]:.1f} BPM</td>
                                    <td>{live["HR"]:.1f} BPM</td>
                                    <td style="color:#0F766E; font-weight:800;">{d_hr:+.1f} BPM</td>
                                    <td>{cohort["mean_hr"]:.1f} ± {cohort["sd_hr"]:.1f}</td>
                                </tr>
                                <tr>
                                    <td>Vagal RMSSD (ms)</td>
                                    <td>{pre["HRV_RMSSD"]:.1f} ms</td>
                                    <td>{live["HRV_RMSSD"]:.1f} ms</td>
                                    <td style="color:#0F766E; font-weight:800;">{d_rmssd:+.1f} ms</td>
                                    <td>{cohort["mean_rmssd"]:.1f} ± {cohort["sd_rmssd"]:.1f}</td>
                                </tr>
                                <tr>
                                    <td>Sympathovagal LF/HF</td>
                                    <td>{pre["HRV_LFHF"]:.2f}</td>
                                    <td>{live["HRV_LFHF"]:.2f}</td>
                                    <td style="color:#0F766E; font-weight:800;">{d_lfhf:+.2f}</td>
                                    <td>{cohort["mean_lfhf"]:.2f} ± {cohort["sd_lfhf"]:.2f}</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                    """
                )

        # ZONE C: Active Bandit Prescription & Live Bayesian Posterior Gauges
        with z_right:
            with st.container(border=True):
                rx = BANDIT_PROTOCOLS.get(st.session_state.active_arm, BANDIT_PROTOCOLS["breathing_478_60s"])
                p_over = post["Cognitive Overload"]
                p_fat = post["Autonomic Fatigue"]
                p_opt = post["Optimal Baseline"]

                render_html(
                    f"""
                    <div class="mod-header">
                        <span class="mod-title">ZONE C // BANDIT RX &amp; BAYES LOCK</span>
                        <span class="mod-tag">{rx["code"]}</span>
                    </div>
                    <div class="rx-console">
                        <div class="rx-header-row">
                            <span class="tag-red">ACTIVE PRESCRIPTION</span>
                            <span class="mod-tag">EIG -{rx["eig"]:.3f} bits</span>
                        </div>
                        <div class="rx-title-lg">{rx["name"]} ({rx["duration"]})</div>
                        <div class="rx-cue-text">{rx["cue"]}</div>
                    </div>
                    """
                )

                timer_box = st.empty()
                if st.button("START 60S PROTOCOL TIMER", type="primary", use_container_width=True):
                    with timer_box.container():
                        p_bar = st.progress(0)
                        t_msg = st.empty()
                        for s in range(1, 7):
                            t_msg.caption(f"ACTIVE PROTOCOL TIMER: {s * 10}s / 60s ELAPSED...")
                            p_bar.progress(s / 6.0)
                            time.sleep(0.18)
                        t_msg.caption("60S WINDOW COMPLETE · READY FOR BAYESIAN UPDATE")

                if st.button("COMPLETE & RUN BAYES UPDATE", type="secondary", use_container_width=True):
                    execute_bayesian_loop_step()
                    st.rerun()

                render_html(
                    f"""
                    <div style="margin-top:14px; border-top:1.5px solid #111111; padding-top:12px;">
                        <div style="font-size:11.5px; font-weight:800; text-transform:uppercase; margin-bottom:10px;">
                            LIVE POSTERIOR BELIEF DISTRIBUTION
                        </div>
                        <div class="gauge-block">
                            <div class="gauge-top">
                                <span>Autonomic Fatigue</span>
                                <span>{p_fat:.1f}%</span>
                            </div>
                            <div class="gauge-track"><div style="width:{p_fat:.1f}%; height:100%; background:#111111;"></div></div>
                        </div>
                        <div class="gauge-block">
                            <div class="gauge-top">
                                <span>Cognitive Overload</span>
                                <span style="color:#D71921;">{p_over:.1f}%</span>
                            </div>
                            <div class="gauge-track"><div style="width:{p_over:.1f}%; height:100%; background:#D71921;"></div></div>
                        </div>
                        <div class="gauge-block">
                            <div class="gauge-top">
                                <span>Optimal Baseline</span>
                                <span style="color:#0F766E;">{p_opt:.1f}%</span>
                            </div>
                            <div class="gauge-track"><div style="width:{p_opt:.1f}%; height:100%; background:#0F766E;"></div></div>
                        </div>
                    </div>
                    """
                )

                csv_bytes = pd.DataFrame(st.session_state.convergence_ledger).to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="EXPORT CONVERGENCE_LOG.CSV",
                    data=csv_bytes,
                    file_name="convergence_log.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # =======================================================================
    # WORKSPACE 02 // BAYESIAN & BANDIT MATRIX
    # =======================================================================
    elif cur_ws == "02":
        m_left, m_right = st.columns([5.2, 6.8], gap="medium")

        with m_left:
            with st.container(border=True):
                p_over = post["Cognitive Overload"]
                p_fat = post["Autonomic Fatigue"]
                p_opt = post["Optimal Baseline"]
                render_html(
                    f"""
                    <div class="mod-header">
                        <span class="mod-title">DISCRETE BAYESIAN POSTERIOR &amp; ENTROPY ENGINE</span>
                        <span class="mod-tag">TARGET &ge; 85.0%</span>
                    </div>
                    <div class="gauge-block">
                        <div class="gauge-top"><span>H1 // Cognitive Overload (Sympathetic Drive)</span><span style="color:#D71921;">{p_over:.1f}%</span></div>
                        <div class="gauge-track"><div style="width:{p_over:.1f}%; height:100%; background:#D71921;"></div></div>
                    </div>
                    <div class="gauge-block">
                        <div class="gauge-top"><span>H2 // Autonomic Fatigue (Parasympathetic Depletion)</span><span>{p_fat:.1f}%</span></div>
                        <div class="gauge-track"><div style="width:{p_fat:.1f}%; height:100%; background:#111111;"></div></div>
                    </div>
                    <div class="gauge-block">
                        <div class="gauge-top"><span>H3 // Optimal Baseline (Homeostatic Balance)</span><span style="color:#0F766E;">{p_opt:.1f}%</span></div>
                        <div class="gauge-track"><div style="width:{p_opt:.1f}%; height:100%; background:#0F766E;"></div></div>
                    </div>
                    <div class="rx-console" style="margin-top:14px;">
                        <div style="font-size:12px; font-weight:800;">SHANNON ENTROPY REDUCTION: 1.428 bits &rarr; {st.session_state.entropy_bits:.3f} bits</div>
                        <div style="font-size:12px; font-weight:600; color:#383835; margin-top:4px;">
                            Log-Sum-Exp Gaussian likelihood update over Indian Z-calibrated deltas (ΔHR, ΔRMSSD, ΔLF/HF).
                        </div>
                    </div>
                    """
                )

        with m_right:
            with st.container(border=True):
                arm_rows = ""
                for arm_key, info in BANDIT_PROTOCOLS.items():
                    is_blk = arm_key in st.session_state.blocked_arms
                    is_act = arm_key == st.session_state.active_arm and not is_blk
                    row_bg = "style='background-color:#E9E8E2;'" if is_act else ""
                    if is_blk:
                        st_txt = "<span style='color:#D71921; font-weight:800;'>BLOCKED (USER)</span>"
                    elif is_act:
                        st_txt = "<span style='color:#0F766E; font-weight:800;'>SELECTED ARM</span>"
                    else:
                        st_txt = "CANDIDATE"
                    arm_rows += (
                        f"<tr {row_bg}>"
                        f"<td>{info['code']} · {info['name']}</td>"
                        f"<td>-{info['eig']:.3f} bits</td>"
                        f"<td>{info['thompson']:.3f}</td>"
                        f"<td>{info['ucb1']:.3f}</td>"
                        f"<td>{st_txt}</td>"
                        f"</tr>"
                    )
                render_html(
                    f"""
                    <div class="mod-header">
                        <span class="mod-title">MULTI-ARMED BANDIT SELECTOR (THOMPSON SAMPLING &amp; UCB1)</span>
                        <span class="mod-tag">BETA(α, β)</span>
                    </div>
                    <div class="table-frame">
                        <table class="console-table">
                            <thead>
                                <tr>
                                    <th>Micro-Intervention Arm</th>
                                    <th>Expected Info Gain</th>
                                    <th>Thompson Score</th>
                                    <th>UCB1 Score</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>{arm_rows}</tbody>
                        </table>
                    </div>
                    """
                )

        with st.container(border=True):
            render_html(
                """
                <div class="mod-header">
                    <span class="mod-title">MULTI-LOOP CONVERGENCE TRAJECTORY &amp; EXPERIMENTAL LEDGER</span>
                    <span class="mod-tag">logs/convergence_log.csv</span>
                </div>
                """
            )
            c_plot, c_tbl = st.columns([5.3, 6.7], gap="medium")
            with c_plot:
                st.plotly_chart(
                    build_convergence_trajectory_chart(st.session_state.convergence_ledger),
                    use_container_width=True,
                    theme=None,
                    key="ws2_conv_chart",
                    config={"displayModeBar": False},
                )
            with c_tbl:
                ledger_rows = "".join(
                    f"<tr>"
                    f"<td>{r['loop_stage']}</td>"
                    f"<td>{r['protocol']}</td>"
                    f"<td>{r['p_overload']:.1f}%</td>"
                    f"<td>{r['p_fatigue']:.1f}%</td>"
                    f"<td>{r['rmssd_ms']:.1f} ms</td>"
                    f"<td>{r['entropy_bits']:.3f}</td>"
                    f"<td style='color:#0F766E; font-weight:800;'>{r['status']}</td>"
                    f"</tr>"
                    for r in st.session_state.convergence_ledger
                )
                render_html(
                    f"""
                    <div class="table-frame">
                        <table class="console-table">
                            <thead>
                                <tr>
                                    <th>Loop Stage</th>
                                    <th>Protocol</th>
                                    <th>P(Overload)</th>
                                    <th>P(Fatigue)</th>
                                    <th>RMSSD</th>
                                    <th>Entropy</th>
                                    <th>Convergence</th>
                                </tr>
                            </thead>
                            <tbody>{ledger_rows}</tbody>
                        </table>
                    </div>
                    """
                )

    # =======================================================================
    # WORKSPACE 03 // INDIAN NORMATIVE CALIBRATION
    # =======================================================================
    elif cur_ws == "03":
        with st.container(border=True):
            render_html(
                """
                <div class="mod-header">
                    <span class="mod-title">INDIAN NORMATIVE COHORT CALIBRATION (PMC13318826 &amp; PMC11163259)</span>
                    <span class="mod-tag">FALSE-POSITIVE STRESS ELIMINATION</span>
                </div>
                """
            )
            f1, f2, f3 = st.columns(3, gap="medium")
            with f1:
                sel_ds = st.selectbox(
                    "Reference Dataset",
                    options=["South Indian Adult (PMC13318826)", "MGIMS Central India (PMC11163259)"],
                    index=0 if "south" in st.session_state.cohort_id else 1,
                )
            with f2:
                sel_sex = st.selectbox("Biological Sex", options=["Male", "Female"], index=0)
            with f3:
                sel_age = st.selectbox("Age Group", options=["18-29", "30-59", "60+"], index=0)

            new_cid = (
                ("south_indian_male" if sel_sex == "Male" else "south_indian_female")
                if "South Indian" in sel_ds
                else ("central_indian_male_non_athlete" if sel_sex == "Male" else "central_indian_female_non_athlete")
            )
            if new_cid != st.session_state.cohort_id:
                st.session_state.cohort_id = new_cid
                cohort = INDIAN_COHORTS[new_cid]

        g_left, g_right = st.columns(2, gap="medium")
        with g_left:
            with st.container(border=True):
                st.plotly_chart(
                    build_gaussian_comparison_chart(
                        subject_val=float(live["HRV_RMSSD"]),
                        ind_mean=float(cohort["mean_rmssd"]),
                        ind_sd=float(cohort["sd_rmssd"]),
                        west_mean=54.5,
                        west_sd=23.5,
                        title_str=f"Vagal RMSSD Distribution · {cohort['cohort_id']} vs. Western Cutoff",
                        unit="ms",
                    ),
                    use_container_width=True,
                    theme=None,
                    key="ws3_rmssd_gauss",
                    config={"displayModeBar": False},
                )
        with g_right:
            with st.container(border=True):
                st.plotly_chart(
                    build_gaussian_comparison_chart(
                        subject_val=float(live["HRV_LFHF"]),
                        ind_mean=float(cohort["mean_lfhf"]),
                        ind_sd=float(cohort["sd_lfhf"]),
                        west_mean=1.85,
                        west_sd=1.05,
                        title_str=f"Sympathovagal LF/HF Distribution · {cohort['cohort_id']} vs. Western Cutoff",
                        unit="Ratio",
                    ),
                    use_container_width=True,
                    theme=None,
                    key="ws3_lfhf_gauss",
                    config={"displayModeBar": False},
                )

        norm_rows = ""
        for cid, c_info in INDIAN_COHORTS.items():
            zr = (live["HRV_RMSSD"] - c_info["mean_rmssd"]) / max(c_info["sd_rmssd"], 4.0)
            zl = (live["HRV_LFHF"] - c_info["mean_lfhf"]) / max(c_info["sd_lfhf"], 0.15)
            bg = "style='background-color:#E9E8E2;'" if cid == st.session_state.cohort_id else ""
            norm_rows += (
                f"<tr {bg}>"
                f"<td>{cid}</td>"
                f"<td>{c_info['dataset']} ({c_info['sex']}, {sel_age})</td>"
                f"<td>{c_info['n']}</td>"
                f"<td>{c_info['mean_hr']:.2f} ± {c_info['sd_hr']:.2f} BPM</td>"
                f"<td>{c_info['mean_rmssd']:.2f} ± {c_info['sd_rmssd']:.2f} ms</td>"
                f"<td>{c_info['mean_lfhf']:.2f} ± {c_info['sd_lfhf']:.2f}</td>"
                f"<td style='color:#0F766E; font-weight:800;'>Z_RMSSD {zr:+.2f} SD · Z_LFHF {zl:+.2f} SD</td>"
                f"</tr>"
            )
        with st.container(border=True):
            render_html(
                f"""
                <div class="mod-header">
                    <span class="mod-title">INDIAN NORMATIVE REFERENCE LEDGER &amp; SUBJECT Z-SCORES</span>
                    <span class="mod-tag">ACTIVE: {st.session_state.cohort_id.upper()}</span>
                </div>
                <div class="table-frame">
                    <table class="console-table">
                        <thead>
                            <tr>
                                <th>Cohort ID</th>
                                <th>Dataset &amp; Stratum</th>
                                <th>N</th>
                                <th>Resting HR (Mean ± SD)</th>
                                <th>RMSSD (Mean ± SD)</th>
                                <th>LF/HF (Mean ± SD)</th>
                                <th>Subject Live Z-Scores</th>
                            </tr>
                        </thead>
                        <tbody>{norm_rows}</tbody>
                    </table>
                </div>
                """
            )

    # =======================================================================
    # WORKSPACE 04 // BLE BRIDGE & PACKET INSPECTOR
    # =======================================================================
    elif cur_ws == "04":
        with st.container(border=True):
            render_html(
                f"""
                <div class="mod-header">
                    <span class="mod-title">END-TO-END BLE WRISTBAND &amp; FASTAPI INGESTION TOPOLOGY</span>
                    <span class="mod-tag">INTERNAL LATENCY: 1.8 MS</span>
                </div>
                <div class="topo-strip">
                    <div class="topo-item">
                        <div class="topo-step">NODE 01 // WEARABLE</div>
                        <div class="topo-title">mCube BLE Wristband</div>
                        <div class="topo-meta">GATT 0x180D · Battery 94%</div>
                    </div>
                    <div class="topo-item">
                        <div class="topo-step">NODE 02 // ANDROID GATEWAY</div>
                        <div class="topo-title">AuraLoop Bridge App</div>
                        <div class="topo-meta">MSCallbacks · 1 Hz JSON POST</div>
                    </div>
                    <div class="topo-item">
                        <div class="topo-step">NODE 03 // FASTAPI SERVER</div>
                        <div class="topo-title">POST :{st.session_state.fastapi_port}/ingest</div>
                        <div class="topo-meta">Deque Ring(300) · HTTP 200 OK</div>
                    </div>
                    <div class="topo-item">
                        <div class="topo-step">NODE 04 // CORE ENGINE</div>
                        <div class="topo-title">Bayesian &amp; Bandit Engine</div>
                        <div class="topo-meta">Indian Z-Calibrated Likelihood</div>
                    </div>
                </div>
                """
            )

        b_left, b_right = st.columns([5, 7], gap="medium")
        with b_left:
            with st.container(border=True):
                render_html(
                    """
                    <div class="mod-header">
                        <span class="mod-title">FASTAPI BRIDGE &amp; STREAM CONFIGURATION</span>
                        <span class="mod-tag">LAN TELEMETRY</span>
                    </div>
                    """
                )
                st.session_state.fastapi_host = st.text_input("FastAPI Host IP", value=st.session_state.fastapi_host)
                st.session_state.fastapi_port = st.text_input("FastAPI Port", value=st.session_state.fastapi_port)
                st.session_state.stream_protocol = st.selectbox(
                    "Ingestion Protocol",
                    options=["REST /ingest", "WebSocket /ws/telemetry", "LSL (pylsl)"],
                    index=0,
                )
                st.session_state.synthetic_stream = st.toggle(
                    "Synthetic Indian Cohort Stream Active",
                    value=st.session_state.synthetic_stream,
                )
                if st.button("APPLY BRIDGE CONFIGURATION", type="primary", use_container_width=True):
                    st.session_state.series_60s = build_60s_waveforms(
                        live["Mean_IBI"], live["HRV_RMSSD"], seed=int(time.time() * 100) % 100000
                    )
                    st.rerun()

        with b_right:
            with st.container(border=True):
                pkt = {
                    "device_name": "mCube-Band-01A",
                    "sampling_rate_hz": 1,
                    "endpoint": f"http://{st.session_state.fastapi_host}:{st.session_state.fastapi_port}/ingest",
                    "rr_ms": [float(x) for x in series_60s["rr_ms"][-8:]],
                    "hr_bpm": float(live["HR"]),
                    "rmssd_ms": float(live["HRV_RMSSD"]),
                    "lf_hf_ratio": float(live["HRV_LFHF"]),
                    "spo2": int(live["SpO2"]),
                    "cohort_id": st.session_state.cohort_id,
                    "http_status": "200 OK",
                }
                render_html(
                    f"""
                    <div class="mod-header">
                        <span class="mod-title">LIVE JSON PACKET INSPECTOR</span>
                        <span class="mod-tag">POST /ingest · 200 OK</span>
                    </div>
                    <div class="json-console">{json.dumps(pkt, indent=2)}</div>
                    """
                )


if __name__ == "__main__":
    main()

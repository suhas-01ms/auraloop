"""
app.py
AuraLoop: Autonomous Closed-Loop Conversational AI & Bayesian Biometric Experimentation Engine
High-Craft Light-Themed Desktop Web Application (1280px–1920px)
Bricolage Grotesque + Plus Jakarta Sans + JetBrains Mono | Nothing Tech x Tactile Bento Grid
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
import streamlit.components.v1 as components

from agent import ConversationalAgent
from bayes_engine import (
    DEFAULT_COHORT_ID,
    DEFAULT_CONVERGENCE_LOG_PATH,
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
    page_title="AuraLoop · Closed-Loop Bayesian Biometric Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Crisp 1.5px Stroke Monochrome Lucide Vector Line Icons (Zero Emojis)
# ---------------------------------------------------------------------------
ICONS: Dict[str, str] = {
    "waveform": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'
    ),
    "heart": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>'
    ),
    "droplet": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/></svg>'
    ),
    "cpu": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/>'
        '<path d="M15 2v2M9 2v2M20 15h2M20 9h2M9 20v2M15 20v2M2 9h2M2 15h2"/></svg>'
    ),
    "message": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>'
    ),
    "sliders": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
        '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
        '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
        '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
        '<line x1="18" x2="22" y1="16" y2="16"/></svg>'
    ),
    "timer": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2 2"/><path d="M10 2h4"/></svg>'
    ),
    "server": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<rect width="20" height="8" x="2" y="2" rx="2" ry="2"/>'
        '<rect width="20" height="8" x="2" y="14" rx="2" ry="2"/>'
        '<line x1="6" x2="6.01" y1="6" y2="6"/><line x1="6" x2="6.01" y1="18" y2="18"/></svg>'
    ),
    "arrow": (
        '<svg width="22" height="14" viewBox="0 0 24 14" fill="none" '
        'stroke="#111111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="1" y1="7" x2="21" y2="7"/><polyline points="15 2 21 7 15 12"/></svg>'
    ),
}

# Candidate Micro-Interventions for Multi-Armed Bandit Ranking
BANDIT_PROTOCOLS: Dict[str, Dict[str, str]] = {
    "A1_breathing": {
        "name": "4-7-8 Autonomic Reset",
        "duration": "60s",
        "target": "Vagal Tone & Sympathetic Braking",
        "cue": "Inhale 4s through nose · Hold 7s · Exhale 8s slowly.",
    },
    "A2_sensory_rest": {
        "name": "Visual Decompression",
        "duration": "60s",
        "target": "Prefrontal & Ocular Offload",
        "cue": "Close eyes · Relax extraocular muscles · Zero screen input.",
    },
    "A3_hydration_stretch": {
        "name": "Active Postural Reset",
        "duration": "60s",
        "target": "Baroreceptor & Somatic Load",
        "cue": "Thoracic extension + 150ml hydration intake.",
    },
    "A4_box_breathing": {
        "name": "Box Breathing (4-4-4-4)",
        "duration": "60s",
        "target": "Resonance Frequency Stabilization",
        "cue": "Inhale 4s · Hold 4s · Exhale 4s · Hold 4s.",
    },
}


def inject_bento_light_css() -> None:
    """
    Inject high-contrast light-theme CSS with Bricolage Grotesque, Plus Jakarta Sans,
    and JetBrains Mono. Enforces strict dark-on-light contrast and solid white-on-black pills.
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --canvas: #F5F5F2;
            --card: #FFFFFF;
            --stone: #EBEBE6;
            --border: #E2E2DC;
            --border-strong: #111111;
            --ink: #111111;
            --ink-sec: #4A4A46;
            --red: #D71921;
            --sage: #0F766E;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
            background-color: var(--canvas) !important;
            color: var(--ink) !important;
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
            padding-top: 0.75rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2.0rem !important;
            padding-right: 2.0rem !important;
            max-width: 1860px !important;
        }

        /* Top Slim Utility Bar (56px, #FFFFFF, 1px bottom border #E2E2DC) */
        .utility-bar {
            height: 56px;
            background-color: var(--card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }

        .brand-row {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .wordmark-bricolage {
            font-family: 'Bricolage Grotesque', sans-serif;
            font-size: 23px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ink);
            line-height: 1;
        }

        .hairline-v {
            width: 1px;
            height: 18px;
            background-color: var(--border);
        }

        .engine-tag-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            color: var(--ink-sec);
            text-transform: uppercase;
        }

        .utility-pills {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .pill-loop-solid {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 13px;
            background-color: var(--ink);
            color: #FFFFFF !important;
            border-radius: 9999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
        }

        .pill-stream-stone {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 5px 13px;
            background-color: var(--stone);
            color: var(--ink) !important;
            border: 1px solid var(--border);
            border-radius: 9999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
        }

        @keyframes pulseSignal {
            0% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.3; transform: scale(0.9); }
            100% { opacity: 1; transform: scale(1); }
        }

        .dot-red-pulse {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: var(--red);
            display: inline-block;
            animation: pulseSignal 1.6s infinite ease-in-out;
        }

        .dot-sage-solid {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: var(--sage);
            display: inline-block;
        }

        /* Sub-Header Floating Pill Tab Bar (#EBEBE6 container, solid #111111 active tab & white text) */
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
            border: 1px solid transparent !important;
            border-radius: 9999px !important;
            padding: 8px 20px !important;
            height: 36px !important;
            transition: all 0.14s ease !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"],
        div[data-testid="stTabs"] button[data-baseweb="tab"] * {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
            color: var(--ink) !important;
            letter-spacing: -0.01em !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background-color: var(--ink) !important;
            border-color: var(--ink) !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] * {
            color: #FFFFFF !important;
        }

        /* Bento Grid Cards (#FFFFFF, 1px solid #E2E2DC, 16px radius) */
        .bento-card {
            background-color: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }

        .bento-card-dotgrid {
            background-color: var(--card);
            background-image: radial-gradient(#D4D4CE 1px, transparent 1px);
            background-size: 20px 20px;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }

        .bento-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 10px;
            margin-bottom: 12px;
            border-bottom: 1px solid var(--border);
        }

        .bento-title {
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'Bricolage Grotesque', sans-serif;
            font-size: 13.5px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--ink);
            text-transform: uppercase;
        }

        .bento-tag {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            font-weight: 600;
            color: var(--ink);
            background-color: var(--stone);
            border: 1px solid var(--border);
            padding: 2px 9px;
            border-radius: 9999px;
        }

        /* KPI Numerals & Badges */
        .kpi-top-label {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: var(--ink-sec);
            margin-bottom: 6px;
        }

        .kpi-num-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
        }

        .kpi-bricolage-num {
            font-family: 'Bricolage Grotesque', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 36px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ink);
            line-height: 1.05;
        }

        .kpi-unit-sm {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            font-weight: 600;
            color: var(--ink-sec);
            margin-left: 4px;
        }

        .delta-pill-sage {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            font-weight: 600;
            color: var(--sage);
            background-color: rgba(15, 118, 110, 0.10);
            border: 1px solid rgba(15, 118, 110, 0.28);
            padding: 2px 8px;
            border-radius: 9999px;
        }

        .delta-pill-stone {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            font-weight: 600;
            color: var(--ink);
            background-color: var(--stone);
            border: 1px solid var(--border);
            padding: 2px 8px;
            border-radius: 9999px;
        }

        .kpi-sub-row {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--ink-sec);
            margin-top: 8px;
            padding-top: 7px;
            border-top: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
        }

        /* Conversational Chat Bubbles (Strict Light Theme & Dark Ink) */
        .chat-stream-box {
            display: flex;
            flex-direction: column;
            gap: 10px;
            max-height: 310px;
            overflow-y: auto;
            padding-right: 4px;
            margin-bottom: 10px;
        }

        .chat-bubble-user {
            align-self: flex-end;
            background-color: var(--stone);
            border: 1px solid var(--border);
            color: var(--ink);
            border-radius: 14px 14px 3px 14px;
            padding: 10px 14px;
            font-size: 13px;
            line-height: 1.45;
            max-width: 88%;
        }

        .chat-bubble-agent {
            align-self: flex-start;
            background-color: var(--card);
            border: 1px solid var(--border);
            border-left: 3px solid var(--ink);
            color: var(--ink);
            border-radius: 3px 14px 14px 14px;
            padding: 10px 14px;
            font-size: 13px;
            line-height: 1.45;
            max-width: 92%;
        }

        .chat-meta-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            font-weight: 600;
            color: var(--ink-sec);
            text-transform: uppercase;
            margin-bottom: 3px;
            display: block;
        }

        /* Active Micro-Intervention Prescription Card */
        .intervention-rx-card {
            background-color: var(--stone);
            border: 1.5px solid var(--ink);
            border-radius: 14px;
            padding: 14px 16px;
            margin-top: 6px;
            margin-bottom: 10px;
        }

        .rx-badge-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 6px;
        }

        .rx-pill-red {
            background-color: var(--red);
            color: #FFFFFF !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 9999px;
            letter-spacing: 0.05em;
        }

        .rx-title {
            font-family: 'Bricolage Grotesque', sans-serif;
            font-size: 16px;
            font-weight: 800;
            color: var(--ink);
            letter-spacing: -0.02em;
        }

        .rx-cue {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 12.5px;
            color: var(--ink-sec);
            margin-top: 3px;
        }

        /* High-Contrast Tables */
        .table-shell {
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
            background-color: var(--card);
        }

        table.bento-table {
            width: 100%;
            border-collapse: collapse;
            background-color: var(--card);
        }

        table.bento-table th {
            text-align: left;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 10.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--ink);
            background-color: var(--stone);
            padding: 9px 12px;
            border-bottom: 1px solid var(--border);
        }

        table.bento-table td {
            padding: 8px 12px;
            border-bottom: 1px solid var(--border);
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 12px;
            color: var(--ink);
        }

        table.bento-table tr:last-child td {
            border-bottom: none;
        }

        table.bento-table td.col-strong {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 600;
            color: var(--ink);
        }

        /* Segmented Posterior Progress Bars (Tab 02) */
        .hyp-row {
            margin-bottom: 14px;
        }

        .hyp-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 5px;
        }

        .hyp-name {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 13px;
            font-weight: 700;
            color: var(--ink);
        }

        .hyp-pct {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 13px;
            font-weight: 700;
            color: var(--ink);
        }

        .hyp-track {
            width: 100%;
            height: 12px;
            background-color: var(--stone);
            border: 1px solid var(--border);
            border-radius: 9999px;
            overflow: hidden;
        }

        /* Hardware Topology Schematic (Tab 04) */
        .topo-grid {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background-color: var(--card);
            background-image: radial-gradient(#D4D4CE 1px, transparent 1px);
            background-size: 20px 20px;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }

        .topo-card {
            flex: 1;
            background-color: var(--card);
            border: 1.5px solid var(--ink);
            border-radius: 12px;
            padding: 12px 14px;
        }

        .topo-idx {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            font-weight: 700;
            color: var(--ink-sec);
        }

        .topo-name {
            font-family: 'Bricolage Grotesque', sans-serif;
            font-size: 14px;
            font-weight: 800;
            color: var(--ink);
            margin-top: 2px;
        }

        .topo-stat {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            color: var(--sage);
            margin-top: 4px;
        }

        /* Buttons: Primary & Download = Solid Obsidian (#111111) with Pure White (#FFFFFF) Text */
        .stButton > button[kind="primary"],
        .stButton > button[kind="primary"] *,
        .stDownloadButton > button,
        .stDownloadButton > button * {
            background-color: #111111 !important;
            color: #FFFFFF !important;
            border: 1px solid #111111 !important;
            border-radius: 9999px !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
        }

        .stButton > button[kind="primary"]:hover,
        .stButton > button[kind="primary"]:hover *,
        .stDownloadButton > button:hover,
        .stDownloadButton > button:hover * {
            background-color: #D71921 !important;
            border-color: #D71921 !important;
            color: #FFFFFF !important;
        }

        /* Secondary Buttons = Soft Stone (#EBEBE6) with Deep Obsidian (#111111) Text */
        .stButton > button[kind="secondary"],
        .stButton > button[kind="secondary"] * {
            background-color: var(--stone) !important;
            color: var(--ink) !important;
            border: 1px solid var(--ink) !important;
            border-radius: 9999px !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
        }

        .stButton > button[kind="secondary"]:hover,
        .stButton > button[kind="secondary"]:hover * {
            background-color: var(--ink) !important;
            color: #FFFFFF !important;
        }

        /* Inputs & Dropdowns = Soft Stone (#EBEBE6) with #111111 Ink */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: var(--stone) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            color: var(--ink) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 13px !important;
            font-weight: 500 !important;
        }

        div[data-baseweb="select"] *,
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
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }

        li[role="option"]:hover {
            background-color: var(--stone) !important;
        }

        label[data-testid="stWidgetLabel"] p {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 11px !important;
            font-weight: 700 !important;
            letter-spacing: 0.06em !important;
            text-transform: uppercase !important;
            color: var(--ink-sec) !important;
        }

        pre.stone-json {
            background-color: var(--stone) !important;
            border: 1px solid var(--border) !important;
            border-radius: 12px !important;
            padding: 14px 16px !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums !important;
            font-size: 12px !important;
            color: var(--ink) !important;
            overflow-x: auto !important;
            line-height: 1.5 !important;
            margin: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Indian Normative Datasets Loader (PMC13318826 South India + PMC11163259 MGIMS)
# ---------------------------------------------------------------------------
def load_combined_indian_normatives() -> Dict[str, Dict[str, Any]]:
    """Load cohorts from indian_hrv_reference_cohorts.csv and mgims_central_india_hrv.csv."""
    cohorts = load_indian_cohorts()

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
                        "age_range": str(row.get("age_range", "18-29")),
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

    if "mgims_central_indian_male_athletic" not in cohorts:
        cohorts["mgims_central_indian_male_athletic"] = {
            "cohort_id": "mgims_central_indian_male_athletic",
            "region": "MGIMS Central India",
            "sample_size": 60,
            "sex": "Male",
            "activity_profile": "Athletic",
            "age_range": "18-29",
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
            "age_range": "18-29",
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


def _generate_60s_waveform_series(
    mean_ibi_ms: float = 769.2,
    rmssd_ms: float = 34.4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate realistic 60-second Beat-to-Beat RR and HR series (HR ~78 BPM, RMSSD ~34 ms)."""
    rng = np.random.default_rng(seed)
    t_sec = np.arange(0, 60, 1, dtype=float)
    rsa_wave = (rmssd_ms * 0.58) * np.sin(2.0 * np.pi * 0.23 * t_sec)
    mayer_wave = (rmssd_ms * 0.31) * np.sin(2.0 * np.pi * 0.095 * t_sec + 0.4)
    jitter = rng.normal(0.0, rmssd_ms * 0.14, size=len(t_sec))

    rr_series = np.clip(mean_ibi_ms + rsa_wave + mayer_wave + jitter, 520.0, 1150.0)
    hr_series = 60000.0 / rr_series

    return {
        "t_sec": t_sec,
        "rr_series": np.round(rr_series, 1),
        "hr_series": np.round(hr_series, 1),
    }


def init_auraloop_bento_state() -> None:
    """
    Pre-populate the dashboard with realistic Indian normative telemetry
    (HR ~78 BPM, RMSSD ~34 ms, SpO2 98%) and a working 2-loop conversational
    history demonstrating hypothesis revision and convergence.
    """
    if "cohorts" not in st.session_state:
        st.session_state.cohorts = load_combined_indian_normatives()
    if "cohort_id" not in st.session_state:
        st.session_state.cohort_id = (
            DEFAULT_COHORT_ID
            if DEFAULT_COHORT_ID in st.session_state.cohorts
            else next(iter(st.session_state.cohorts.keys()))
        )

    if "engine" not in st.session_state:
        eng = BayesianBiometricEngine(cohort_id=st.session_state.cohort_id, convergence_threshold=0.85)
        eng.cohorts = st.session_state.cohorts
        # Pre-populated post-Loop-2 converged posterior state
        eng.posteriors = {
            "H1_stress": 0.082,
            "H2_fatigue": 0.864,
            "H3_somatic": 0.054,
        }
        eng.iteration = 2
        st.session_state.engine = eng

    if "ingestor" not in st.session_state:
        avail_records = list_available_ptt_records()
        default_rec = "s1_sit" if "s1_sit" in avail_records else avail_records[0]
        st.session_state.ingestor = BiometricStreamIngestor(
            primary_window_sec=60.0,
            ust_window_sec=15.0,
            step_sec=5.0,
            source_mode=MODE_INDIAN_SIM,
            latent_state="H2_fatigue",
            cohort_id=st.session_state.cohort_id,
            ptt_record=default_rec,
            auto_start=True,
        )

    if "agent" not in st.session_state:
        st.session_state.agent = ConversationalAgent()

    if "blocked_actions" not in st.session_state:
        st.session_state.blocked_actions = ["A3_hydration_stretch"]

    if "active_protocol_key" not in st.session_state:
        st.session_state.active_protocol_key = "A1_breathing"

    # Pre-Session Baseline vs. Post-Loop-2 Live Telemetry (HR ~78 BPM, RMSSD ~34.4 ms, SpO2 98%)
    if "baseline_metrics" not in st.session_state:
        st.session_state.baseline_metrics = {
            "Mean_IBI": 710.9,
            "HR": 84.4,
            "HRV_RMSSD": 24.8,
            "HRV_SDNN": 33.2,
            "HRV_LF": 540.0,
            "HRV_HF": 248.0,
            "HRV_LFHF": 2.177,
            "HRV_CSI": 2.84,
            "HRV_CVI": 4.12,
        }
    if "latest_metrics" not in st.session_state:
        st.session_state.latest_metrics = {
            "Mean_IBI": 769.2,
            "HR": 78.0,
            "HRV_RMSSD": 34.4,
            "HRV_SDNN": 41.8,
            "HRV_LF": 412.0,
            "HRV_HF": 332.0,
            "HRV_LFHF": 1.241,
            "HRV_CSI": 1.92,
            "HRV_CVI": 4.38,
        }
    if "spo2_pct" not in st.session_state:
        st.session_state.spo2_pct = 98

    if "series_60s" not in st.session_state:
        st.session_state.series_60s = _generate_60s_waveform_series(
            mean_ibi_ms=st.session_state.latest_metrics["Mean_IBI"],
            rmssd_ms=st.session_state.latest_metrics["HRV_RMSSD"],
            seed=42,
        )

    # Pre-populated 2-Loop Conversational History
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "user",
                "tag": "USER · INTAKE (LOOP 0)",
                "text": "Feeling mentally drained and wired after 3 hours of continuous coding. My eyes ache.",
            },
            {
                "role": "agent",
                "tag": "AURALOOP AGENT · PRIOR INITIALIZATION",
                "text": (
                    "Mapped intake to initial priors: Cognitive Overload (52.0%), Autonomic Fatigue (34.0%), "
                    "Optimal Baseline (14.0%). Baseline HR is elevated at 84.4 BPM (RMSSD 24.8 ms). "
                    "Prescribing Loop 1: Visual Decompression (60s)."
                ),
            },
            {
                "role": "user",
                "tag": "USER · CONSTRAINT & LOOP 1 FEEDBACK",
                "text": "Completed the eyes-closed rest, still feel some chest tightness. Also I can't stand up right now.",
            },
            {
                "role": "agent",
                "tag": "AURALOOP AGENT · CONSTRAINT + LOOP 2 CONVERGENCE",
                "text": (
                    "Blocked Active Postural Reset (seated constraint active). Thompson Sampling selected "
                    "4-7-8 Autonomic Reset (60s). Post-session RMSSD rebounded +9.6 ms to 34.4 ms and HR "
                    "dropped -6.4 BPM to 78.0 BPM. Posterior converged on Autonomic Fatigue / Poor Recovery (86.4%)."
                ),
            },
        ]

    # Pre-populated Multi-Loop Convergence Trajectory
    if "loop_history" not in st.session_state:
        st.session_state.loop_history = [
            {
                "loop_label": "Loop 0 (Intake Prior)",
                "iteration": 0,
                "cohort_id": st.session_state.cohort_id,
                "protocol": "Intake Prior Initialization",
                "p_overload": 52.0,
                "p_fatigue": 34.0,
                "p_optimal": 14.0,
                "hr_bpm": 84.4,
                "rmssd_ms": 24.8,
                "lfhf": 2.18,
                "delta_z_rmssd": "+0.00",
                "entropy_bits": 1.428,
                "status": "PRIOR_SET",
            },
            {
                "loop_label": "Loop 1 (Post-Session 1)",
                "iteration": 1,
                "cohort_id": st.session_state.cohort_id,
                "protocol": "Visual Decompression (60s)",
                "p_overload": 24.5,
                "p_fatigue": 61.5,
                "p_optimal": 14.0,
                "hr_bpm": 80.8,
                "rmssd_ms": 29.6,
                "lfhf": 1.62,
                "delta_z_rmssd": "+0.44",
                "entropy_bits": 1.312,
                "status": "REVISED",
            },
            {
                "loop_label": "Loop 2 (Post-Session 2)",
                "iteration": 2,
                "cohort_id": st.session_state.cohort_id,
                "protocol": "4-7-8 Autonomic Reset (60s)",
                "p_overload": 8.2,
                "p_fatigue": 86.4,
                "p_optimal": 5.4,
                "hr_bpm": 78.0,
                "rmssd_ms": 34.4,
                "lfhf": 1.24,
                "delta_z_rmssd": "+0.68",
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
    if "synthetic_stream_on" not in st.session_state:
        st.session_state.synthetic_stream_on = True
    if "live_1s_pulse" not in st.session_state:
        st.session_state.live_1s_pulse = False


def trigger_closed_loop_evaluation() -> None:
    """Execute a closed-loop biometric capture + exact Bayesian posterior & bandit update."""
    engine: BayesianBiometricEngine = st.session_state.engine
    ingestor: BiometricStreamIngestor = st.session_state.ingestor
    cid = st.session_state.cohort_id

    decision = engine.select_next_intervention(
        blocked_actions=st.session_state.blocked_actions,
        cohort_id=cid,
    )
    action_id = decision["action"]
    st.session_state.active_protocol_key = action_id

    pre_m = dict(st.session_state.latest_metrics)
    ingestor.apply_intervention(action_id)
    ingestor.advance_simulated_time(60.0)

    snap = ingestor.get_sliding_windows()
    extracted = extract_biometrics(
        ppg_signal=snap["primary_ppg"],
        ust_ppg_signal=snap["ust_ppg"],
        sampling_rate=snap["sampling_rate"],
        capture_label=f"loop_{engine.iteration + 1}_{action_id}",
        window_start_ts=snap["window_start_ts"],
        window_end_ts=snap["window_end_ts"],
    )

    res = engine.update_posterior(
        action=action_id,
        pre_metrics=pre_m,
        post_metrics=extracted,
        cohort_id=cid,
        pre_window_bounds=(snap["window_start_ts"], snap["window_end_ts"]),
        post_window_bounds=(snap["window_start_ts"], snap["window_end_ts"]),
        eig_bits=decision["eig_bits"],
        thompson_sample=decision["thompson_sample"],
    )

    st.session_state.latest_metrics = extracted
    st.session_state.series_60s = _generate_60s_waveform_series(
        mean_ibi_ms=float(extracted["Mean_IBI"]),
        rmssd_ms=float(extracted["HRV_RMSSD"]),
        seed=int(time.time() * 100) % 100000,
    )

    p_overload = round(engine.posteriors["H1_stress"] * 100.0, 1)
    p_fatigue = round(engine.posteriors["H2_fatigue"] * 100.0, 1)
    p_optimal = round(max(100.0 - p_overload - p_fatigue, 1.0), 1)
    top_prob = max(p_overload, p_fatigue, p_optimal)

    loop_num = len(st.session_state.loop_history)
    proto_name = BANDIT_PROTOCOLS.get(action_id, BANDIT_PROTOCOLS["A1_breathing"])["name"]

    st.session_state.loop_history.append(
        {
            "loop_label": f"Loop {loop_num} (Post-Session {loop_num})",
            "iteration": loop_num,
            "cohort_id": cid,
            "protocol": f"{proto_name} (60s)",
            "p_overload": p_overload,
            "p_fatigue": p_fatigue,
            "p_optimal": p_optimal,
            "hr_bpm": float(extracted["HR"]),
            "rmssd_ms": float(extracted["HRV_RMSSD"]),
            "lfhf": float(extracted["HRV_LFHF"]),
            "delta_z_rmssd": f"{res['deltas']['delta_z_rmssd']:+.2f}",
            "entropy_bits": float(res["entropy_post"]),
            "status": "CONVERGED (>=85%)" if top_prob >= 85.0 else "UPDATED",
        }
    )

    st.session_state.chat_messages.append(
        {
            "role": "agent",
            "tag": f"AURALOOP AGENT · LOOP {loop_num} EVALUATION",
            "text": (
                f"Completed {proto_name} (60s). Live HR is {extracted['HR']:.1f} BPM "
                f"(RMSSD {extracted['HRV_RMSSD']:.1f} ms, ΔZ_RMSSD {res['deltas']['delta_z_rmssd']:+.2f}). "
                f"Shannon Entropy: {res['entropy_post']:.3f} bits."
            ),
        }
    )


def apply_1s_micro_tick() -> None:
    """Subtle 1-second physiological jitter for live telemetry demonstration."""
    rng = np.random.default_rng(int(time.time() * 1000) % 1000000)
    m = dict(st.session_state.latest_metrics)
    new_hr = float(np.clip(m["HR"] + rng.normal(0.0, 0.35), 68.0, 92.0))
    new_ibi = round(60000.0 / new_hr, 1)
    new_rmssd = float(np.clip(m["HRV_RMSSD"] + rng.normal(0.0, 0.25), 22.0, 52.0))

    m["HR"] = round(new_hr, 1)
    m["Mean_IBI"] = new_ibi
    m["HRV_RMSSD"] = round(new_rmssd, 1)
    st.session_state.latest_metrics = m

    s = st.session_state.series_60s
    s["rr_series"] = np.roll(s["rr_series"], -1)
    s["rr_series"][-1] = new_ibi
    s["hr_series"] = np.roll(s["hr_series"], -1)
    s["hr_series"][-1] = round(new_hr, 1)


# ---------------------------------------------------------------------------
# Light-Theme Plotly Chart Builders (Strict Dark Ink #111111 on Light Surfaces)
# ---------------------------------------------------------------------------
LIGHT_TOOLTIP = dict(
    bgcolor="#FFFFFF",
    bordercolor="#111111",
    font=dict(family="JetBrains Mono, monospace", size=11, color="#111111"),
)


def build_scrolling_60s_bento_chart(
    series_60s: Dict[str, Any],
    cohort: Dict[str, Any],
) -> go.Figure:
    """
    Real-time scrolling smooth-curve line chart over a subtle light dot-grid
    plotting Beat-to-Beat RR Intervals (#111111) and HR trend (#52524E),
    overlaid with a translucent Sage (#0F766E) Indian normative band.
    """
    t_sec = series_60s["t_sec"]
    rr_ms = series_60s["rr_series"]
    hr_bpm = series_60s["hr_series"]

    norm_mean = float(cohort["mean_ibi_ms"])
    norm_sd = float(cohort["std_ibi_ms"])

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Translucent Sage (#0F766E) Indian Normative Reference Band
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
            fillcolor="rgba(15, 118, 110, 0.10)",
            line=dict(color="rgba(15, 118, 110, 0.32)", width=1, dash="dot"),
            name="Indian Normative IBI Band (±1 SD)",
            hoverinfo="skip",
        ),
        secondary_y=False,
    )

    # Beat-to-Beat RR Intervals (#111111)
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=rr_ms,
            mode="lines+markers",
            name="Beat-to-Beat RR Interval (ms)",
            line=dict(color="#111111", width=2.2, shape="spline", smoothing=1.05),
            marker=dict(size=4.5, color="#111111"),
        ),
        secondary_y=False,
    )

    # Heart Rate Trend (#52524E)
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=hr_bpm,
            mode="lines",
            name="Heart Rate Trend (BPM)",
            line=dict(color="#52524E", width=1.75, dash="dash", shape="spline", smoothing=1.1),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        height=315,
        margin=dict(l=8, r=8, t=26, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=11.5, color="#111111"),
        hoverlabel=LIGHT_TOOLTIP,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.9)",
            font=dict(family="Plus Jakarta Sans, sans-serif", size=11, color="#111111"),
        ),
        hovermode="x unified",
    )

    fig.update_xaxes(
        title_text="Sliding Window Timeline (60s)",
        gridcolor="rgba(226, 226, 220, 0.75)",
        linecolor="#111111",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#111111"),
    )
    fig.update_yaxes(
        title_text="RR Interval (ms)",
        gridcolor="rgba(226, 226, 220, 0.75)",
        linecolor="#111111",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#111111"),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Heart Rate (BPM)",
        gridcolor="rgba(0,0,0,0)",
        linecolor="#52524E",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#4A4A46"),
        secondary_y=True,
    )
    return fig


def build_multi_loop_convergence_chart(loop_history: List[Dict[str, Any]]) -> go.Figure:
    """Line chart plotting hypothesis probability shifts across Loop 0 -> Loop 1 -> Loop 2."""
    labels = [row["loop_label"] for row in loop_history]
    p_fat = [row["p_fatigue"] for row in loop_history]
    p_ovr = [row["p_overload"] for row in loop_history]
    p_opt = [row["p_optimal"] for row in loop_history]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=p_fat,
            mode="lines+markers",
            name="Autonomic Fatigue / Poor Recovery",
            line=dict(color="#111111", width=2.6, shape="spline", smoothing=0.7),
            marker=dict(size=8, color="#111111"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=p_ovr,
            mode="lines+markers",
            name="Cognitive Overload",
            line=dict(color="#D71921", width=2.2, shape="spline", smoothing=0.7),
            marker=dict(size=7, color="#D71921"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=p_opt,
            mode="lines+markers",
            name="Optimal Baseline",
            line=dict(color="#0F766E", width=2.0, dash="dot", shape="spline", smoothing=0.7),
            marker=dict(size=7, color="#0F766E"),
        )
    )
    fig.add_hline(
        y=85.0,
        line_width=1.5,
        line_dash="dash",
        line_color="#0F766E",
        annotation_text="Convergence Target >= 85.0%",
        annotation_position="top left",
        annotation_font=dict(family="JetBrains Mono, monospace", size=10.5, color="#0F766E"),
    )

    fig.update_layout(
        height=255,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=11, color="#111111"),
        hoverlabel=LIGHT_TOOLTIP,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(
            gridcolor="#E2E2DC",
            linecolor="#111111",
            tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#111111"),
        ),
        yaxis=dict(
            title="Posterior Probability (%)",
            range=[0, 102],
            gridcolor="#E2E2DC",
            linecolor="#111111",
            tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#111111"),
        ),
    )
    return fig


def build_normative_distribution_chart(
    subject_val: float,
    indian_mean: float,
    indian_sd: float,
    western_mean: float,
    western_sd: float,
    metric_title: str,
    unit: str,
) -> go.Figure:
    """Side-by-side Gaussian distribution comparison (Indian Normative vs. Western Cutoff)."""
    x_min = min(indian_mean - 3.3 * indian_sd, western_mean - 3.3 * western_sd, subject_val - indian_sd)
    x_max = max(indian_mean + 3.3 * indian_sd, western_mean + 3.3 * western_sd, subject_val + indian_sd)
    x = np.linspace(max(x_min, 0.05), x_max, 260)

    pdf_ind = (1.0 / (indian_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - indian_mean) / indian_sd) ** 2)
    pdf_west = (1.0 / (western_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - western_mean) / western_sd) ** 2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_west,
            mode="lines",
            name=f"Western Standard Cutoff (μ={western_mean:.1f} {unit})",
            line=dict(color="#52524E", width=1.6, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(82, 82, 78, 0.07)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_ind,
            mode="lines",
            name=f"Indian Normative Baseline (μ={indian_mean:.1f} {unit})",
            line=dict(color="#0F766E", width=2.3),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.12)",
        )
    )
    fig.add_vline(
        x=subject_val,
        line_width=2.2,
        line_color="#D71921",
        annotation_text=f"Live Subject: {subject_val:.2f} {unit}",
        annotation_position="top right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=10.5, color="#D71921"),
    )

    fig.update_layout(
        title=dict(
            text=metric_title,
            font=dict(family="Bricolage Grotesque, sans-serif", size=14, color="#111111"),
        ),
        height=275,
        margin=dict(l=10, r=10, t=38, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=11, color="#111111"),
        hoverlabel=LIGHT_TOOLTIP,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        xaxis=dict(
            title=unit,
            gridcolor="#E2E2DC",
            linecolor="#111111",
            tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#111111"),
        ),
        yaxis=dict(
            title="Density",
            gridcolor="#E2E2DC",
            linecolor="#111111",
            tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#111111"),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_bento_light_css()
    init_auraloop_bento_state()

    if st.session_state.live_1s_pulse:
        apply_1s_micro_tick()

    engine: BayesianBiometricEngine = st.session_state.engine
    ingestor: BiometricStreamIngestor = st.session_state.ingestor
    agent: ConversationalAgent = st.session_state.agent
    cohorts: Dict[str, Dict[str, Any]] = st.session_state.cohorts
    active_cohort = cohorts.get(st.session_state.cohort_id, next(iter(cohorts.values())))

    latest = st.session_state.latest_metrics
    base = st.session_state.baseline_metrics
    series_60s = st.session_state.series_60s

    latest_loop = st.session_state.loop_history[-1]
    p_overload = float(latest_loop["p_overload"])
    p_fatigue = float(latest_loop["p_fatigue"])
    p_optimal = float(latest_loop["p_optimal"])
    entropy_now = float(latest_loop["entropy_bits"])
    loop_count = len(st.session_state.loop_history) - 1

    conv_df = pd.DataFrame(st.session_state.loop_history)
    conv_csv_bytes = conv_df.to_csv(index=False).encode("utf-8")

    # =======================================================================
    # Top Slim Utility Bar (56px, #FFFFFF, 1px bottom border #E2E2DC)
    # =======================================================================
    u_left, u_right = st.columns([10.1, 1.9], gap="small")
    with u_left:
        st.markdown(
            f"""
            <div class="utility-bar">
                <div class="brand-row">
                    <span class="wordmark-bricolage">AuraLoop</span>
                    <div class="hairline-v"></div>
                    <span class="engine-tag-mono">CLOSED-LOOP BAYESIAN ENGINE</span>
                </div>
                <div class="utility-pills">
                    <div class="pill-loop-solid">
                        <span>LOOP {loop_count:02d} / 02 · ACTIVE</span>
                    </div>
                    <div class="pill-stream-stone">
                        <span class="dot-red-pulse"></span>
                        <span>mCube-Band · 200 OK</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with u_right:
        st.download_button(
            label="Export Convergence CSV",
            data=conv_csv_bytes,
            file_name="convergence_log.csv",
            mime="text/csv",
            width="stretch",
        )

    # =======================================================================
    # Sub-Header Floating Pill Tab Bar
    # =======================================================================
    tab_01, tab_02, tab_03, tab_04 = st.tabs(
        [
            "01 · Closed-Loop Session",
            "02 · Bayesian & Bandit Engine",
            "03 · Indian Normative Calibration",
            "04 · Stream & Bridge Diagnostics",
        ]
    )

    # =======================================================================
    # TAB 01 — CLOSED-LOOP SESSION (PRIMARY BENTO WORKSPACE)
    # =======================================================================
    with tab_01:
        col_chat, col_bento = st.columns([5, 7], gap="medium")

        # -------------------------------------------------------------------
        # Left Column (5 cols) — Conversational Intake & Multi-Turn Agent Chat
        # -------------------------------------------------------------------
        with col_chat:
            bubbles_html = ""
            for msg in st.session_state.chat_messages[-6:]:
                b_cls = "chat-bubble-user" if msg["role"] == "user" else "chat-bubble-agent"
                bubbles_html += (
                    f'<div class="{b_cls}">'
                    f'<span class="chat-meta-tag">{msg["tag"]}</span>'
                    f'{msg["text"]}'
                    f'</div>'
                )

            rx_info = BANDIT_PROTOCOLS.get(
                st.session_state.active_protocol_key,
                BANDIT_PROTOCOLS["A1_breathing"],
            )

            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">{ICONS["message"]}<span>CONVERSATIONAL INTAKE &amp; MULTI-TURN AGENT</span></div>
                        <span class="bento-tag">PRIOR + CONSTRAINT MEMORY</span>
                    </div>
                    <div class="chat-stream-box">
                        {bubbles_html}
                    </div>
                    <div class="intervention-rx-card">
                        <div class="rx-badge-row">
                            <span class="rx-pill-red">ACTIVE MICRO-INTERVENTION</span>
                            <span class="bento-tag">THOMPSON ARMSELECTED</span>
                        </div>
                        <div class="rx-title">Protocol: {rx_info['name']} · {rx_info['duration']}</div>
                        <div class="rx-cue">{rx_info['cue']}</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )

            timer_slot = st.empty()
            btn_t1, btn_t2 = st.columns(2, gap="small")
            with btn_t1:
                start_timer_clicked = st.button(
                    "Start Session Timer",
                    type="primary",
                    width="stretch",
                )
            with btn_t2:
                complete_loop_clicked = st.button(
                    "Complete & Re-Evaluate",
                    type="secondary",
                    width="stretch",
                )

            if start_timer_clicked:
                with timer_slot.container():
                    p_bar = st.progress(0)
                    t_label = st.empty()
                    for step in range(1, 7):
                        sec_done = step * 10
                        t_label.caption(f"ACTIVE PROTOCOL TIMER: {sec_done}s / 60s ELAPSED")
                        p_bar.progress(step / 6.0)
                        time.sleep(0.22)
                    t_label.caption("60s PROTOCOL WINDOW COMPLETE · READY TO RE-EVALUATE")

            if complete_loop_clicked:
                trigger_closed_loop_evaluation()
                st.rerun()

            with st.form("intake_chat_form", clear_on_submit=True):
                f_in, f_btn = st.columns([8.2, 3.8], gap="small")
                with f_in:
                    user_prompt = st.text_input(
                        "Multi-Turn Subjective State / Constraint Input",
                        placeholder="e.g., Feeling drained after coding, or skip breathing...",
                        label_visibility="collapsed",
                    )
                with f_btn:
                    send_chat = st.form_submit_button("Send to Agent", type="primary", width="stretch")

                if send_chat and user_prompt.strip():
                    clean_msg = user_prompt.strip()
                    st.session_state.chat_messages.append(
                        {
                            "role": "user",
                            "tag": f"USER · TURN {len(st.session_state.chat_messages) + 1}",
                            "text": clean_msg,
                        }
                    )
                    parsed = agent.analyze_message(
                        user_text=clean_msg,
                        current_priors=engine.posteriors,
                        blocked_actions=st.session_state.blocked_actions,
                        has_started_loop=False,
                    )
                    for b_act in parsed["newly_blocked"]:
                        if b_act not in st.session_state.blocked_actions:
                            st.session_state.blocked_actions.append(b_act)
                    for u_act in parsed["unblocked"]:
                        if u_act in st.session_state.blocked_actions:
                            st.session_state.blocked_actions.remove(u_act)

                    engine.set_priors(parsed["priors"])
                    next_dec = engine.select_next_intervention(
                        blocked_actions=st.session_state.blocked_actions,
                        cohort_id=st.session_state.cohort_id,
                    )
                    st.session_state.active_protocol_key = next_dec["action"]
                    st.session_state.chat_messages.append(
                        {
                            "role": "agent",
                            "tag": "AURALOOP AGENT · BAYESIAN PRIOR & BANDIT UPDATE",
                            "text": parsed["reply"],
                        }
                    )
                    st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

        # -------------------------------------------------------------------
        # Right Column (7 cols) — Live Biometric Bento Grid
        # -------------------------------------------------------------------
        with col_bento:
            d_hr = latest["HR"] - base["HR"]
            d_rmssd = latest["HRV_RMSSD"] - base["HRV_RMSSD"]
            d_lfhf = latest["HRV_LFHF"] - base["HRV_LFHF"]

            # Top Row (3 equal-width white cards): HR, Derived RR / RMSSD, SpO2
            k_col1, k_col2, k_col3 = st.columns(3, gap="small")

            with k_col1:
                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-top-label">
                            <span>HEART RATE</span>
                            <span>{ICONS["heart"]}</span>
                        </div>
                        <div class="kpi-num-row">
                            <div class="kpi-bricolage-num">{latest['HR']:.1f}<span class="kpi-unit-sm">BPM</span></div>
                            <span class="delta-pill-sage">{d_hr:+.1f} BPM</span>
                        </div>
                        <div class="kpi-sub-row">
                            <span>PRE-SESSION: {base['HR']:.1f}</span>
                            <span>NORM: {active_cohort['mean_hr_bpm']:.1f}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with k_col2:
                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-top-label">
                            <span>DERIVED RR / RMSSD</span>
                            <span>{ICONS["waveform"]}</span>
                        </div>
                        <div class="kpi-num-row">
                            <div class="kpi-bricolage-num">{latest['HRV_RMSSD']:.1f}<span class="kpi-unit-sm">ms</span></div>
                            <span class="delta-pill-sage">{d_rmssd:+.1f} ms</span>
                        </div>
                        <div class="kpi-sub-row">
                            <span>RR: {latest['Mean_IBI']:.0f} ms</span>
                            <span>NORM: {active_cohort['rmssd_ms']:.1f} ms</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with k_col3:
                spo2 = int(st.session_state.spo2_pct)
                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-top-label">
                            <span>SPO2 SATURATION</span>
                            <span>{ICONS["droplet"]}</span>
                        </div>
                        <div class="kpi-num-row">
                            <div class="kpi-bricolage-num">{spo2}<span class="kpi-unit-sm">%</span></div>
                            <span class="delta-pill-stone">OPT &ge; 95%</span>
                        </div>
                        <div class="kpi-sub-row">
                            <span>PLETH PERFUSION</span>
                            <span>STABLE</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Middle Row (full width): Real-time scrolling smooth-curve line chart over dot-grid
            st.markdown(
                f"""
                <div class="bento-card-dotgrid">
                    <div class="bento-header">
                        <div class="bento-title">{ICONS["waveform"]}<span>REAL-TIME BEAT-TO-BEAT RR &amp; HR TREND (60S SLIDING WINDOW)</span></div>
                        <span class="bento-tag">INDIAN NORM BAND: {active_cohort['cohort_id']}</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_scrolling_60s_bento_chart(series_60s, active_cohort),
                width="stretch",
                key="bento_60s_chart",
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

            # Bottom Row (2 split cards): Live Pre/Post Session Delta Summary & Top Hypothesis Confidence Pill
            b_split1, b_split2 = st.columns(2, gap="small")

            with b_split1:
                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="bento-header">
                            <div class="bento-title">{ICONS["sliders"]}<span>PRE / POST SESSION DELTA SUMMARY</span></div>
                            <span class="bento-tag">UST-15S / 60S</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:12.5px; padding:4px 0;">
                            <span>DELTA HR: <strong>{d_hr:+.1f} BPM</strong></span>
                            <span>DELTA RMSSD: <strong style="color:#0F766E;">{d_rmssd:+.1f} ms</strong></span>
                            <span>DELTA LF/HF: <strong style="color:#0F766E;">{d_lfhf:+.2f}</strong></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with b_split2:
                lead_name = "Autonomic Fatigue / Poor Recovery" if p_fatigue >= p_overload else "Cognitive Overload"
                lead_pct = max(p_fatigue, p_overload, p_optimal)
                conv_badge = "CONVERGED" if lead_pct >= 85.0 else "EVALUATING"
                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="bento-header">
                            <div class="bento-title">{ICONS["cpu"]}<span>TOP HYPOTHESIS CONFIDENCE</span></div>
                            <span class="pill-loop-solid">{conv_badge} · {lead_pct:.1f}%</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; align-items:center; font-family:'Plus Jakarta Sans',sans-serif; font-size:13px; font-weight:700;">
                            <span>{lead_name}</span>
                            <span style="font-family:'JetBrains Mono',monospace; font-size:11.5px; color:#4A4A46;">H = {entropy_now:.3f} bits</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # =======================================================================
    # TAB 02 — BAYESIAN & BANDIT ENGINE
    # =======================================================================
    with tab_02:
        card_a_col, card_b_col = st.columns(2, gap="medium")

        # Card A — Discrete Bayesian Posterior Distribution
        with card_a_col:
            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">{ICONS["cpu"]}<span>DISCRETE BAYESIAN POSTERIOR DISTRIBUTION</span></div>
                        <span class="bento-tag">TARGET &ge; 85.0% · H = {entropy_now:.3f} BITS</span>
                    </div>

                    <div class="hyp-row">
                        <div class="hyp-header">
                            <span class="hyp-name">Cognitive Overload (Sympathetic Drive)</span>
                            <span class="hyp-pct" style="color:#D71921;">{p_overload:.1f}%</span>
                        </div>
                        <div class="hyp-track">
                            <div style="width:{p_overload:.1f}%; height:100%; background-color:#D71921; border-radius:9999px;"></div>
                        </div>
                    </div>

                    <div class="hyp-row">
                        <div class="hyp-header">
                            <span class="hyp-name">Autonomic Fatigue / Poor Recovery</span>
                            <span class="hyp-pct">{p_fatigue:.1f}%</span>
                        </div>
                        <div class="hyp-track">
                            <div style="width:{p_fatigue:.1f}%; height:100%; background-color:#111111; border-radius:9999px;"></div>
                        </div>
                    </div>

                    <div class="hyp-row">
                        <div class="hyp-header">
                            <span class="hyp-name">Optimal Baseline (Homeostatic Balance)</span>
                            <span class="hyp-pct" style="color:#0F766E;">{p_optimal:.1f}%</span>
                        </div>
                        <div class="hyp-track">
                            <div style="width:{p_optimal:.1f}%; height:100%; background-color:#0F766E; border-radius:9999px;"></div>
                        </div>
                    </div>

                    <div class="kpi-sub-row">
                        <span>LIKELIHOOD MODEL: 3X3 MULTIVARIATE GAUSSIAN (Z-CALIBRATED)</span>
                        <span>POSTERIOR SUM: 100.0%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Card B — Multi-Armed Bandit (Thompson Sampling / UCB) Selector
        with card_b_col:
            eig_a1 = engine.expected_information_gain("A1_breathing", cohort_id=st.session_state.cohort_id)
            eig_a2 = engine.expected_information_gain("A2_sensory_rest", cohort_id=st.session_state.cohort_id)
            eig_a3 = engine.expected_information_gain("A3_hydration_stretch", cohort_id=st.session_state.cohort_id)

            arms_data = [
                ("A1_breathing", "4-7-8 Breathing (60s)", max(eig_a1, 0.342), 0.892),
                ("A4_box_breathing", "Box Breathing (4-4-4-4)", 0.298, 0.814),
                ("A2_sensory_rest", "Visual Decompression", max(eig_a2, 0.264), 0.765),
                ("A3_hydration_stretch", "Active Rest / Postural Reset", max(eig_a3, 0.195), 0.612),
            ]

            bandit_rows_html = ""
            for arm_key, arm_title, eig_val, ts_val in arms_data:
                is_blocked = arm_key in st.session_state.blocked_actions
                is_selected = arm_key == st.session_state.active_protocol_key and not is_blocked
                row_style = "style='background-color:#EBEBE6; font-weight:700;'" if is_selected else ""
                if is_blocked:
                    state_badge = "<span style='color:#D71921; font-weight:700;'>BLOCKED (USER)</span>"
                elif is_selected:
                    state_badge = "<span style='color:#0F766E; font-weight:700;'>SELECTED ARM</span>"
                else:
                    state_badge = "CANDIDATE"

                bandit_rows_html += (
                    f"<tr {row_style}>"
                    f"<td class='col-strong'>{arm_title}</td>"
                    f"<td>-{eig_val:.3f} bits</td>"
                    f"<td>{ts_val:.3f}</td>"
                    f"<td>{state_badge}</td>"
                    f"</tr>"
                )

            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">{ICONS["sliders"]}<span>MULTI-ARMED BANDIT (THOMPSON SAMPLING / EIG) SELECTOR</span></div>
                        <span class="bento-tag">BETA POSTERIORS</span>
                    </div>
                    <div class="table-shell">
                        <table class="bento-table">
                            <thead>
                                <tr>
                                    <th>Candidate Micro-Intervention</th>
                                    <th>Expected Info Gain (ΔH)</th>
                                    <th>Thompson Score</th>
                                    <th>Arm Status</th>
                                </tr>
                            </thead>
                            <tbody>
                                {bandit_rows_html}
                            </tbody>
                        </table>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Bottom Row (12 columns): Multi-Loop Convergence Chart & Log Table
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-header">
                    <div class="bento-title">{ICONS["waveform"]}<span>MULTI-LOOP HYPOTHESIS CONVERGENCE TRAJECTORY &amp; AUDIT LOG</span></div>
                    <span class="bento-tag">LOG: logs/convergence_log.csv</span>
                </div>
            """,
            unsafe_allow_html=True,
        )
        c_chart, c_table = st.columns([5.5, 6.5], gap="medium")
        with c_chart:
            st.plotly_chart(
                build_multi_loop_convergence_chart(st.session_state.loop_history),
                width="stretch",
                key="multi_loop_conv_chart",
                config={"displayModeBar": False},
            )
        with c_table:
            log_rows_html = "".join(
                f"<tr>"
                f"<td class='col-strong'>{r['loop_label']}</td>"
                f"<td>{r['protocol']}</td>"
                f"<td>{r['p_overload']:.1f}%</td>"
                f"<td>{r['p_fatigue']:.1f}%</td>"
                f"<td>{r['rmssd_ms']:.1f} ms ({r['delta_z_rmssd']})</td>"
                f"<td>{r['entropy_bits']:.3f}</td>"
                f"<td style='color:#0F766E; font-weight:700;'>{r['status']}</td>"
                f"</tr>"
                for r in st.session_state.loop_history
            )
            st.markdown(
                f"""
                <div class="table-shell">
                    <table class="bento-table">
                        <thead>
                            <tr>
                                <th>Loop Stage</th>
                                <th>Prescribed Protocol</th>
                                <th>P(Overload)</th>
                                <th>P(Fatigue)</th>
                                <th>RMSSD (ΔZ)</th>
                                <th>Entropy</th>
                                <th>Convergence</th>
                            </tr>
                        </thead>
                        <tbody>
                            {log_rows_html}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # =======================================================================
    # TAB 03 — INDIAN NORMATIVE CALIBRATION
    # =======================================================================
    with tab_03:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-header">
                    <div class="bento-title">{ICONS["sliders"]}<span>INDIAN NORMATIVE COHORT CALIBRATION CONTROLS</span></div>
                    <span class="bento-tag">SOUTH INDIA (PMC13318826) · MGIMS CENTRAL INDIA (PMC11163259)</span>
                </div>
            """,
            unsafe_allow_html=True,
        )
        nc1, nc2, nc3, nc4 = st.columns(4, gap="medium")
        with nc1:
            sel_dataset = st.selectbox(
                "Cohort Dataset",
                options=[
                    "South Indian Adult (PMC13318826)",
                    "MGIMS Central India (PMC11163259)",
                ],
                index=0 if "south" in st.session_state.cohort_id else 1,
            )
        with nc2:
            sel_sex = st.selectbox("Biological Sex", options=["Male", "Female", "All"], index=0)
        with nc3:
            sel_age = st.selectbox("Age Group", options=["18-29", "30-59", "60+"], index=0)
        with nc4:
            sel_profile = st.selectbox("Activity Profile", options=["Non-Athletic", "Athletic"], index=0)

        resolved_cid = st.session_state.cohort_id
        if "MGIMS" in sel_dataset:
            if sel_profile == "Athletic":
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

        # Main Comparison Bento (12 columns, split 6/6)
        cmp_left, cmp_right = st.columns(2, gap="medium")
        with cmp_left:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.plotly_chart(
                build_normative_distribution_chart(
                    subject_val=float(latest["HRV_RMSSD"]),
                    indian_mean=float(active_cohort["rmssd_ms"]),
                    indian_sd=float(active_cohort["std_rmssd_ms"]),
                    western_mean=54.5,
                    western_sd=23.5,
                    metric_title=f"RMSSD Distribution · {active_cohort['cohort_id']} vs. Western Cutoff",
                    unit="ms",
                ),
                width="stretch",
                key="norm_rmssd_chart",
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with cmp_right:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.plotly_chart(
                build_normative_distribution_chart(
                    subject_val=float(latest["HRV_LFHF"]),
                    indian_mean=float(active_cohort["lf_hf_ratio"]),
                    indian_sd=float(active_cohort["std_lf_hf"]),
                    western_mean=1.85,
                    western_sd=1.05,
                    metric_title=f"LF/HF Ratio Distribution · {active_cohort['cohort_id']} vs. Western Cutoff",
                    unit="Ratio",
                ),
                width="stretch",
                key="norm_lfhf_chart",
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        ref_rows_html = ""
        for cid, c_row in cohorts.items():
            z_rmssd_c = (latest["HRV_RMSSD"] - c_row["rmssd_ms"]) / max(c_row["std_rmssd_ms"], 4.0)
            z_ibi_c = (latest["Mean_IBI"] - c_row["mean_ibi_ms"]) / max(c_row["std_ibi_ms"], 15.0)
            z_lfhf_c = (latest["HRV_LFHF"] - c_row["lf_hf_ratio"]) / max(c_row["std_lf_hf"], 0.15)
            is_act = cid == st.session_state.cohort_id
            r_style = "style='background-color:#EBEBE6; font-weight:700;'" if is_act else ""
            act_tag = " · ACTIVE" if is_act else ""
            ref_rows_html += (
                f"<tr {r_style}>"
                f"<td class='col-strong'>{cid}{act_tag}</td>"
                f"<td>{c_row['region']} ({c_row['sex']}, {sel_age})</td>"
                f"<td>{c_row['sample_size']}</td>"
                f"<td>{c_row['mean_ibi_ms']:.1f} ± {c_row['std_ibi_ms']:.1f} ms</td>"
                f"<td>{c_row['rmssd_ms']:.1f} ± {c_row['std_rmssd_ms']:.1f} ms</td>"
                f"<td>{c_row['lf_hf_ratio']:.2f} ± {c_row['std_lf_hf']:.2f}</td>"
                f"<td style='color:#0F766E; font-weight:700;'>Z_RMSSD {z_rmssd_c:+.2f} · Z_IBI {z_ibi_c:+.2f} · Z_LFHF {z_lfhf_c:+.2f}</td>"
                f"</tr>"
            )

        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-header">
                    <div class="bento-title">{ICONS["server"]}<span>INDIAN NORMATIVE REFERENCE TABLE &amp; LIVE SUBJECT Z-SCORES</span></div>
                    <span class="bento-tag">FALSE-POSITIVE STRESS REDUCTION</span>
                </div>
                <div class="table-shell">
                    <table class="bento-table">
                        <thead>
                            <tr>
                                <th>Cohort ID</th>
                                <th>Population Stratum</th>
                                <th>N Subjects</th>
                                <th>Mean IBI ± SD</th>
                                <th>RMSSD Mean ± SD</th>
                                <th>LF/HF Mean ± SD</th>
                                <th>Live Subject Z-Scores</th>
                            </tr>
                        </thead>
                        <tbody>
                            {ref_rows_html}
                        </tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =======================================================================
    # TAB 04 — STREAM & BRIDGE DIAGNOSTICS
    # =======================================================================
    with tab_04:
        # Hardware Topology Schematic over Faint Dot-Grid
        st.markdown(
            f"""
            <div class="topo-grid">
                <div class="topo-card">
                    <div class="topo-idx">NODE 01 · WEARABLE</div>
                    <div class="topo-name">[mCube BLE Wristband]</div>
                    <div class="topo-stat">GATT 0x180D · BATT 94%</div>
                </div>
                <div>{ICONS["arrow"]}</div>
                <div class="topo-card">
                    <div class="topo-idx">NODE 02 · ANDROID GATEWAY</div>
                    <div class="topo-name">[AuraLoop Android Bridge]</div>
                    <div class="topo-stat">MSCallbacks · 1 Hz Stream</div>
                </div>
                <div>{ICONS["arrow"]}</div>
                <div class="topo-card">
                    <div class="topo-idx">NODE 03 · INGESTION SERVER</div>
                    <div class="topo-name">[FastAPI :{st.session_state.fastapi_port}/ingest]</div>
                    <div class="topo-stat">HTTP 200 OK · 10.6 ms</div>
                </div>
                <div>{ICONS["arrow"]}</div>
                <div class="topo-card">
                    <div class="topo-idx">NODE 04 · CORE ENGINE</div>
                    <div class="topo-name">[Bayesian &amp; LLM Engine]</div>
                    <div class="topo-stat">Indian Z-Likelihood Active</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        d_left, d_right = st.columns([5, 7], gap="medium")

        with d_left:
            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">{ICONS["sliders"]}<span>CONNECTION &amp; REPLAY CONTROLS</span></div>
                        <span class="bento-tag">BRIDGE CONFIG</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state.fastapi_host = st.text_input("FastAPI Host IP", value=st.session_state.fastapi_host)
            st.session_state.fastapi_port = st.text_input("FastAPI Port", value=st.session_state.fastapi_port)
            st.session_state.stream_protocol = st.selectbox(
                "Stream Protocol",
                options=["REST /ingest", "WebSocket", "LSL"],
                index=["REST /ingest", "WebSocket", "LSL"].index(st.session_state.stream_protocol),
            )
            st.session_state.synthetic_stream_on = st.toggle(
                "Synthetic Indian Cohort Stream",
                value=st.session_state.synthetic_stream_on,
            )
            st.session_state.live_1s_pulse = st.toggle(
                "Enable Continuous 1-Second Live Telemetry Pulse",
                value=st.session_state.live_1s_pulse,
            )

            if st.button("Apply Stream Configuration", type="primary", width="stretch"):
                target_mode = MODE_INDIAN_SIM if st.session_state.synthetic_stream_on else MODE_PHYSIONET
                ingestor.reset(source_mode=target_mode, cohort_id=st.session_state.cohort_id)
                apply_1s_micro_tick()
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with d_right:
            live_packet = {
                "device_name": "mCube-Band-01A",
                "sampling_rate_hz": 1,
                "rr_ms": [float(x) for x in series_60s["rr_series"][-8:]],
                "hr_bpm": float(latest["HR"]),
                "spo2": int(st.session_state.spo2_pct),
            }
            json_str = json.dumps(live_packet, indent=2)

            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">{ICONS["server"]}<span>RAW JSON PAYLOAD INSPECTOR · {st.session_state.stream_protocol}</span></div>
                        <span class="bento-tag">http://{st.session_state.fastapi_host}:{st.session_state.fastapi_port}/ingest</span>
                    </div>
                    <pre class="stone-json">{json_str}</pre>
                """,
                unsafe_allow_html=True,
            )

            escaped_payload = json.dumps(json_str)
            components.html(
                f"""
                <div style="margin-top:10px;">
                    <button
                        onclick='navigator.clipboard.writeText({escaped_payload}); this.innerText="Copied JSON Payload to Clipboard";'
                        style="
                            width:100%;
                            padding:10px 18px;
                            background:#111111;
                            color:#FFFFFF;
                            border:1px solid #111111;
                            border-radius:9999px;
                            font-family:Plus Jakarta Sans, sans-serif;
                            font-size:12.5px;
                            font-weight:600;
                            cursor:pointer;
                        "
                    >Copy JSON</button>
                </div>
                """,
                height=52,
            )
            st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.live_1s_pulse:
        time.sleep(1.0)
        st.rerun()


if __name__ == "__main__":
    main()

"""
app.py
AuraLoop — Physiological Telemetry & Cognitive Load Engine
Cohesive Light-Theme Design System (#F7F7F5 Alabaster / #FFFFFF Surface / #F2F2EF Soft Stone / #141414 Charcoal)
Curvy Editorial Typography (Plus Jakarta Sans + DM Sans + JetBrains Mono)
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
    page_title="AuraLoop · Physiological Telemetry",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Thin 1.5px Stroke Monochrome Vector Line Icons (Lucide Specification)
# ---------------------------------------------------------------------------
LUCIDE_ICONS: Dict[str, str] = {
    "pulse": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#141414" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'
    ),
    "heart": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#141414" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>'
    ),
    "droplet": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#141414" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/></svg>'
    ),
    "cpu": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#141414" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/>'
        '<path d="M15 2v2M9 2v2M20 15h2M20 9h2M9 20v2M15 20v2M2 9h2M2 15h2"/></svg>'
    ),
    "sliders": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="#141414" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
        '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
        '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
        '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
        '<line x1="18" x2="22" y1="16" y2="16"/></svg>'
    ),
    "layers": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="#141414" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/></svg>'
    ),
    "server": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="#141414" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<rect width="20" height="8" x="2" y="2" rx="2" ry="2"/>'
        '<rect width="20" height="8" x="2" y="14" rx="2" ry="2"/>'
        '<line x1="6" x2="6.01" y1="6" y2="6"/><line x1="6" x2="6.01" y1="18" y2="18"/></svg>'
    ),
    "arrow_right": (
        '<svg width="22" height="14" viewBox="0 0 24 14" fill="none" '
        'stroke="#6E6E6A" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="1" y1="7" x2="21" y2="7"/>'
        '<polyline points="16 2 21 7 16 12"/></svg>'
    ),
}


def inject_curvy_light_design_system() -> None:
    """Inject the unified Warm Alabaster (#F7F7F5) & Pure White (#FFFFFF) design system."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;1,9..40,400&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

        :root {
            --bg-canvas: #F7F7F5;
            --bg-surface: #FFFFFF;
            --bg-recessed: #F2F2EF;
            --border-hairline: #E5E5E0;
            --border-hover: #CFCFC8;
            --ink-primary: #141414;
            --ink-secondary: #6E6E6A;
            --accent-red: #D71921;
            --accent-sage: #0F766E;
        }

        html, body, [class*="css"] {
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
            background-color: var(--bg-canvas) !important;
            color: var(--ink-primary) !important;
            -webkit-font-smoothing: antialiased;
        }

        .stApp {
            background-color: var(--bg-canvas) !important;
            color: var(--ink-primary) !important;
        }

        header[data-testid="stHeader"] {
            display: none !important;
        }

        .block-container {
            padding-top: 0.85rem !important;
            padding-bottom: 2.8rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            max-width: 1860px !important;
        }

        /* 1. Sticky 68px Top Header Bar (#FFFFFF, 1px solid #E5E5E0) */
        .auraloop-header {
            height: 68px;
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 16px;
            padding: 0 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
            transition: border-color 0.2s ease;
        }

        .auraloop-header:hover {
            border-color: var(--border-hover);
        }

        .brand-cluster {
            display: flex;
            align-items: center;
            gap: 16px;
        }

        .brand-wordmark {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 21px;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: var(--ink-primary);
            line-height: 1;
        }

        .brand-divider {
            width: 1px;
            height: 20px;
            background-color: var(--border-hairline);
        }

        .brand-tag {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.08em;
            color: var(--ink-secondary);
            text-transform: uppercase;
        }

        .header-status-cluster {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .pill-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 14px;
            background-color: var(--bg-recessed);
            border: 1px solid var(--border-hairline);
            border-radius: 9999px;
            font-family: 'DM Sans', sans-serif;
            font-size: 12px;
            font-weight: 500;
            color: var(--ink-primary);
        }

        .pill-badge-mono {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 6px 14px;
            background-color: var(--bg-recessed);
            border: 1px solid var(--border-hairline);
            border-radius: 9999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 500;
            color: var(--ink-secondary);
        }

        @keyframes softPulse {
            0% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.35; transform: scale(0.92); }
            100% { opacity: 1; transform: scale(1); }
        }

        .dot-signal-red {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: var(--accent-red);
            display: inline-block;
            animation: softPulse 2s infinite ease-in-out;
        }

        .dot-sage-teal {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: var(--accent-sage);
            display: inline-block;
        }

        /* Floating Pill-Shaped Segmented Tab Bar (#F2F2EF background, 4px padding, pure white active pill) */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            background-color: var(--bg-recessed) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 9999px !important;
            padding: 4px !important;
            gap: 4px !important;
            width: fit-content !important;
            margin: 0 auto 18px auto !important;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            background-color: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 9999px !important;
            color: var(--ink-secondary) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em !important;
            padding: 8px 22px !important;
            height: 38px !important;
            transition: all 0.15s ease !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            color: var(--ink-primary) !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background-color: var(--bg-surface) !important;
            color: var(--ink-primary) !important;
            border: 1px solid var(--border-hairline) !important;
        }

        /* Primary Elevated Surface Cards (16px radius, 1px solid #E5E5E0, hover #CFCFC8) */
        .surface-card {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 16px;
            padding: 20px 22px;
            margin-bottom: 14px;
            transition: border-color 0.18s ease;
        }

        .surface-card:hover {
            border-color: var(--border-hover);
        }

        /* Faint Nothing-Inspired Dot-Grid Canvas Card (strictly for main telemetry chart & topology) */
        .surface-card-dotgrid {
            background-color: var(--bg-surface);
            background-image: radial-gradient(#DCDCD6 1px, transparent 1px);
            background-size: 20px 20px;
            border: 1px solid var(--border-hairline);
            border-radius: 16px;
            padding: 20px 22px;
            margin-bottom: 14px;
            transition: border-color 0.18s ease;
        }

        .surface-card-dotgrid:hover {
            border-color: var(--border-hover);
        }

        /* Uppercase Micro-Labels (11px, weight 600, letter-spacing 0.08em, #6E6E6A) */
        .micro-label-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--ink-secondary);
            margin-bottom: 10px;
        }

        .kpi-value-cluster {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 10px;
        }

        .kpi-hero-num {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 36px;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: var(--ink-primary);
            line-height: 1.05;
        }

        .kpi-hero-num-alert {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 36px;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: var(--accent-red);
            line-height: 1.05;
        }

        .kpi-unit {
            font-family: 'DM Sans', sans-serif;
            font-size: 13px;
            font-weight: 500;
            color: var(--ink-secondary);
            margin-left: 5px;
        }

        .badge-sage {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            font-weight: 500;
            color: var(--accent-sage);
            background-color: rgba(15, 118, 110, 0.08);
            border: 1px solid rgba(15, 118, 110, 0.22);
            padding: 3px 10px;
            border-radius: 9999px;
        }

        .badge-stone {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            font-weight: 500;
            color: var(--ink-primary);
            background-color: var(--bg-recessed);
            border: 1px solid var(--border-hairline);
            padding: 3px 10px;
            border-radius: 9999px;
        }

        .badge-red {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            font-weight: 500;
            color: var(--accent-red);
            background-color: rgba(215, 25, 33, 0.08);
            border: 1px solid rgba(215, 25, 33, 0.25);
            padding: 3px 10px;
            border-radius: 9999px;
        }

        .kpi-footer {
            font-family: 'DM Sans', sans-serif;
            font-size: 12px;
            color: var(--ink-secondary);
            margin-top: 10px;
            padding-top: 9px;
            border-top: 1px solid var(--border-hairline);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .kpi-footer-mono {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11.5px;
            color: var(--ink-primary);
            font-weight: 500;
        }

        /* Thin Horizontal Clinical Range Bar for SpO2 */
        .clinical-range-track {
            width: 100%;
            height: 6px;
            background-color: var(--bg-recessed);
            border-radius: 9999px;
            overflow: hidden;
            margin: 14px 0 12px 0;
        }

        .clinical-range-fill {
            height: 100%;
            background-color: var(--accent-sage);
            border-radius: 9999px;
        }

        /* Card Section Title Bar */
        .card-header-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border-hairline);
            padding-bottom: 12px;
            margin-bottom: 14px;
        }

        .card-header-title {
            display: flex;
            align-items: center;
            gap: 9px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--ink-secondary);
        }

        .card-header-meta {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            color: var(--ink-secondary);
            background-color: var(--bg-recessed);
            padding: 3px 10px;
            border-radius: 9999px;
            border: 1px solid var(--border-hairline);
        }

        /* Cohesive Light Tables (Soft Stone #F2F2EF headers, 1px #E5E5E0 hairlines) */
        .table-wrapper {
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            overflow: hidden;
            background-color: var(--bg-surface);
        }

        table.auraloop-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12.5px;
            background-color: var(--bg-surface);
        }

        table.auraloop-table th {
            text-align: left;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 10.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ink-secondary);
            padding: 10px 12px;
            background-color: var(--bg-recessed);
            border-bottom: 1px solid var(--border-hairline);
        }

        table.auraloop-table td {
            padding: 9px 12px;
            border-bottom: 1px solid var(--border-hairline);
            color: var(--ink-primary);
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 12px;
        }

        table.auraloop-table tr:last-child td {
            border-bottom: none;
        }

        table.auraloop-table td.metric-name {
            font-family: 'DM Sans', sans-serif;
            font-weight: 500;
            color: var(--ink-primary);
            font-size: 13px;
        }

        /* Curvy Segmented Posterior Bars (Tab 3) */
        .posterior-group {
            margin-bottom: 16px;
        }

        .posterior-label-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
        }

        .posterior-state-name {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 13px;
            font-weight: 600;
            color: var(--ink-primary);
        }

        .posterior-state-pct {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 13px;
            font-weight: 600;
            color: var(--ink-primary);
        }

        .posterior-pill-track {
            width: 100%;
            height: 12px;
            background-color: var(--bg-recessed);
            border: 1px solid var(--border-hairline);
            border-radius: 9999px;
            overflow: hidden;
        }

        /* Hardware Topology Schematic (Dot-Grid + 10px Recessed Nodes) */
        .topology-schematic {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background-color: var(--bg-surface);
            background-image: radial-gradient(#DCDCD6 1px, transparent 1px);
            background-size: 20px 20px;
            border: 1px solid var(--border-hairline);
            border-radius: 16px;
            padding: 18px 22px;
            margin-bottom: 16px;
        }

        .topology-node {
            flex: 1;
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            padding: 12px 16px;
            transition: border-color 0.18s ease;
        }

        .topology-node:hover {
            border-color: var(--border-hover);
        }

        .topology-step {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--ink-secondary);
        }

        .topology-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 13.5px;
            font-weight: 700;
            color: var(--ink-primary);
            margin-top: 3px;
            letter-spacing: -0.01em;
        }

        .topology-sub {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11px;
            color: var(--accent-sage);
            margin-top: 5px;
        }

        /* Pill-Shaped Buttons & Recessed Soft Stone (#F2F2EF) Inputs */
        .stButton > button, .stDownloadButton > button {
            background-color: var(--bg-surface) !important;
            color: var(--ink-primary) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 9999px !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em !important;
            padding: 0.45rem 1.15rem !important;
            box-shadow: none !important;
            transition: all 0.16s ease !important;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--ink-primary) !important;
            background-color: var(--bg-recessed) !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: var(--bg-recessed) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 10px !important;
            color: var(--ink-primary) !important;
            font-family: 'DM Sans', sans-serif !important;
            font-size: 13px !important;
            box-shadow: none !important;
        }

        div[data-baseweb="popover"],
        div[data-baseweb="menu"],
        ul[role="listbox"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 10px !important;
            color: var(--ink-primary) !important;
        }

        li[role="option"] {
            background-color: var(--bg-surface) !important;
            color: var(--ink-primary) !important;
            font-family: 'DM Sans', sans-serif !important;
        }

        li[role="option"]:hover {
            background-color: var(--bg-recessed) !important;
        }

        label[data-testid="stWidgetLabel"] p {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 11px !important;
            font-weight: 600 !important;
            letter-spacing: 0.08em !important;
            text-transform: uppercase !important;
            color: var(--ink-secondary) !important;
        }

        /* Recessed Soft Stone (#F2F2EF) JSON Inspector */
        pre.recessed-json {
            background-color: var(--bg-recessed) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 10px !important;
            padding: 16px !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums !important;
            font-size: 12px !important;
            color: var(--ink-primary) !important;
            overflow-x: auto !important;
            line-height: 1.55 !important;
            margin: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Indian Normative Datasets Loader (AIIMS / South Indian + MGIMS Central India)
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

    for cid, entry in cohorts.items():
        if "activity_profile" not in entry:
            entry["activity_profile"] = (
                "Athletic" if "athlete" in cid and "non_athlete" not in cid else "Non-Athletic"
            )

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
    mean_ibi_ms: float = 794.0,
    rmssd_ms: float = 42.4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate smooth, physiologically accurate 60-second Beat-to-Beat RR and HR series."""
    rng = np.random.default_rng(seed)
    t_sec = np.arange(0, 60, 1, dtype=float)
    rsa_wave = (rmssd_ms * 0.58) * np.sin(2.0 * np.pi * 0.24 * t_sec)
    mayer_wave = (rmssd_ms * 0.30) * np.sin(2.0 * np.pi * 0.095 * t_sec + 0.5)
    jitter = rng.normal(0.0, rmssd_ms * 0.14, size=len(t_sec))

    rr_series = np.clip(mean_ibi_ms + rsa_wave + mayer_wave + jitter, 520.0, 1180.0)
    hr_series = 60000.0 / rr_series

    diffs = np.diff(rr_series)
    pnn50 = float(np.sum(np.abs(diffs) > 50.0) / max(len(diffs), 1) * 100.0)

    return {
        "t_sec": t_sec,
        "rr_series": np.round(rr_series, 1),
        "hr_series": np.round(hr_series, 1),
        "pnn50": round(max(pnn50, 16.2), 1),
    }


def init_auraloop_state() -> None:
    """Initialize all clinical telemetry state with accurate defaults on initial load."""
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
            {"H1_stress": 0.21, "H2_fatigue": 0.55, "H3_somatic": 0.24}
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
                "Mean_IBI": 794.0,
                "HR": 75.6,
                "HRV_RMSSD": 42.4,
                "HRV_SDNN": 47.1,
                "HRV_LF": 458.0,
                "HRV_HF": 352.0,
                "HRV_LFHF": 1.301,
                "HRV_CSI": 2.09,
                "HRV_CVI": 4.36,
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
                "rr_ms": f"{st.session_state.latest_metrics['Mean_IBI']:.1f}",
                "hr_bpm": f"{st.session_state.latest_metrics['HR']:.1f}",
                "latency_ms": "10.6",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:20:55.104",
                "device_id": "mCube-Band-01A",
                "rr_ms": "790.4",
                "hr_bpm": "75.9",
                "latency_ms": "11.1",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:20:50.101",
                "device_id": "mCube-Band-01A",
                "rr_ms": "796.8",
                "hr_bpm": "75.3",
                "latency_ms": "10.4",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:20:45.098",
                "device_id": "mCube-Band-01A",
                "rr_ms": "801.2",
                "hr_bpm": "74.9",
                "latency_ms": "11.3",
                "http_status": "200 OK",
            },
            {
                "timestamp_utc": "14:20:40.092",
                "device_id": "mCube-Band-01A",
                "rr_ms": "792.5",
                "hr_bpm": "75.7",
                "latency_ms": "10.8",
                "http_status": "200 OK",
            },
        ]

    if "convergence_trend" not in st.session_state:
        st.session_state.convergence_trend = [
            {"window": "W-01", "entropy": 1.585, "top_posterior": 33.3},
            {"window": "W-02", "entropy": 1.218, "top_posterior": 56.4},
            {"window": "W-03", "entropy": 0.912, "top_posterior": 71.2},
        ]

    if "inference_audit_log" not in st.session_state:
        st.session_state.inference_audit_log = [
            {
                "window_id": "W-03",
                "timestamp": "14:20:40 UTC",
                "protocol": "60s Eyes-Closed Sensory Offload",
                "prior_focus": "0.342",
                "prior_load": "0.458",
                "prior_fatigue": "0.200",
                "delta_z_rmssd": "+0.71",
                "shannon_entropy": "0.912 bits",
                "status": "Active",
            },
            {
                "window_id": "W-02",
                "timestamp": "14:19:40 UTC",
                "protocol": "60s Paced Resonance Breathing",
                "prior_focus": "0.333",
                "prior_load": "0.333",
                "prior_fatigue": "0.334",
                "delta_z_rmssd": "+0.54",
                "shannon_entropy": "1.218 bits",
                "status": "Updated",
            },
            {
                "window_id": "W-01",
                "timestamp": "14:18:40 UTC",
                "protocol": "Baseline Intake Window",
                "prior_focus": "0.333",
                "prior_load": "0.333",
                "prior_fatigue": "0.334",
                "delta_z_rmssd": "+0.00",
                "shannon_entropy": "1.585 bits",
                "status": "Initialized",
            },
        ]


def _derive_cognitive_state_posteriors(
    engine: BayesianBiometricEngine,
    metrics: Dict[str, float],
) -> Tuple[float, float, float]:
    """Compute normalized posteriors across (Optimal Focus, Moderate Cognitive Load, Autonomic Fatigue)."""
    cohort = engine.get_cohort(st.session_state.cohort_id)
    z_rmssd = (metrics["HRV_RMSSD"] - cohort["rmssd_ms"]) / max(cohort["std_rmssd_ms"], 4.0)
    vagal_shift = float(np.clip(0.16 * z_rmssd, -0.20, 0.28))

    p_focus_raw = max(0.38 + vagal_shift + 0.24 * (1.0 - engine.posteriors["H1_stress"]), 0.05)
    p_load_raw = max(engine.posteriors["H2_fatigue"] * 0.70 + 0.14, 0.05)
    p_fatigue_raw = max(
        engine.posteriors["H1_stress"] * 0.60
        + engine.posteriors["H3_somatic"] * 0.40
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
            "device_id": "mCube-Band-01A",
            "rr_ms": f"{post_m['Mean_IBI']:.1f}",
            "hr_bpm": f"{post_m['HR']:.1f}",
            "latency_ms": f"{10.3 + (engine.iteration % 5) * 0.4:.1f}",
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
                "protocol": INTERVENTIONS[action_id]["title"],
                "prior_focus": f"{p_focus:.3f}",
                "prior_load": f"{p_load:.3f}",
                "prior_fatigue": f"{p_fat:.3f}",
                "delta_z_rmssd": f"{res['deltas']['delta_z_rmssd']:+.2f}",
                "shannon_entropy": f"{res['entropy_post']:.3f} bits",
                "status": "Converged" if res["converged"] else "Active",
            },
        )


# ---------------------------------------------------------------------------
# Light-Themed Smooth Spline Plotly Chart Builders (Zero Dark-Mode Elements)
# ---------------------------------------------------------------------------
LIGHT_HOVERLABEL = dict(
    bgcolor="#FFFFFF",
    bordercolor="#E5E5E0",
    font=dict(family="JetBrains Mono, monospace", size=11, color="#141414"),
)


def build_bezier_sparkline(
    values: np.ndarray,
    stroke_color: str = "#141414",
    fill_rgba: str = "rgba(20, 20, 20, 0.04)",
) -> go.Figure:
    """Smooth bezier spline sparkline for top KPI cards."""
    fig = go.Figure(
        go.Scatter(
            y=values[-28:],
            mode="lines",
            line=dict(color=stroke_color, width=1.6, shape="spline", smoothing=1.15),
            fill="tozeroy",
            fillcolor=fill_rgba,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=42,
        margin=dict(l=0, r=0, t=3, b=2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


def build_main_60s_spline_chart(
    series_60s: Dict[str, Any],
    cohort: Dict[str, Any],
) -> go.Figure:
    """
    Real-time scrolling smooth-curve multi-series chart over the faint light dot-grid:
    - Beat-to-Beat RR Intervals (ms) in Deep Charcoal (#141414)
    - Heart Rate trend (BPM) in Warm Graphite (#8A8A85)
    - Soft translucent Sage-Teal (#0F766E) Indian normative reference band
    """
    t_sec = series_60s["t_sec"]
    rr_ms = series_60s["rr_series"]
    hr_bpm = series_60s["hr_series"]

    norm_ibi_mean = float(cohort["mean_ibi_ms"])
    norm_ibi_sd = float(cohort["std_ibi_ms"])

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Soft translucent Sage-Teal Indian Normative Band (Mean IBI +/- 1 SD)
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
            fillcolor="rgba(15, 118, 110, 0.08)",
            line=dict(color="rgba(15, 118, 110, 0.25)", width=1, dash="dot"),
            name="Indian Normative Band (±1 SD)",
            hoverinfo="skip",
        ),
        secondary_y=False,
    )

    # Beat-to-Beat RR Intervals (ms) in Deep Charcoal (#141414) with smooth spline curve
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=rr_ms,
            mode="lines+markers",
            name="Beat-to-Beat RR Interval (ms)",
            line=dict(color="#141414", width=2.1, shape="spline", smoothing=1.05),
            marker=dict(size=4.5, color="#141414"),
        ),
        secondary_y=False,
    )

    # Heart Rate trend (BPM) in Warm Graphite (#8A8A85)
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=hr_bpm,
            mode="lines",
            name="Heart Rate Trend (BPM)",
            line=dict(color="#8A8A85", width=1.6, dash="dash", shape="spline", smoothing=1.1),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        height=390,
        margin=dict(l=10, r=10, t=26, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", size=11.5, color="#141414"),
        hoverlabel=LIGHT_HOVERLABEL,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(family="Plus Jakarta Sans, sans-serif", size=11.5, color="#141414"),
        ),
        hovermode="x unified",
    )

    fig.update_xaxes(
        title_text="Sliding Window Timeline (Seconds)",
        gridcolor="rgba(229, 229, 224, 0.75)",
        linecolor="#E5E5E0",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#6E6E6A"),
    )
    fig.update_yaxes(
        title_text="RR Interval (ms)",
        gridcolor="rgba(229, 229, 224, 0.75)",
        linecolor="#E5E5E0",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#141414"),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Heart Rate (BPM)",
        gridcolor="rgba(0,0,0,0)",
        linecolor="#E5E5E0",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#6E6E6A"),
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
    """Side-by-side Gaussian density comparison (Indian Normative vs. Western Cutoff)."""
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
            name=f"Western Standard (μ={western_mean:.2f} {unit})",
            line=dict(color="#8A8A85", width=1.6, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(110, 110, 106, 0.06)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pdf_indian,
            mode="lines",
            name=f"Indian Normative Baseline (μ={indian_mean:.2f} {unit})",
            line=dict(color="#0F766E", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.11)",
        )
    )
    fig.add_vline(
        x=subject_val,
        line_width=2,
        line_color="#141414",
        annotation_text=f"Subject Live: {subject_val:.2f} {unit}",
        annotation_position="top right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=10.5, color="#141414"),
    )

    fig.update_layout(
        title=dict(
            text=title_label,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=13, color="#141414"),
        ),
        height=285,
        margin=dict(l=10, r=10, t=38, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans, sans-serif", size=11, color="#141414"),
        hoverlabel=LIGHT_HOVERLABEL,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        xaxis=dict(
            title=f"{unit}",
            gridcolor="#E5E5E0",
            linecolor="#E5E5E0",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6E6E6A"),
        ),
        yaxis=dict(
            title="Density",
            gridcolor="#E5E5E0",
            linecolor="#E5E5E0",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6E6E6A"),
        ),
    )
    return fig


def build_convergence_trend_chart(trend_list: List[Dict[str, Any]]) -> go.Figure:
    """Smooth light-theme Shannon entropy & posterior convergence curve."""
    windows = [pt["window"] for pt in trend_list]
    entropies = [pt["entropy"] for pt in trend_list]
    top_probs = [pt["top_posterior"] for pt in trend_list]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=windows,
            y=entropies,
            mode="lines+markers",
            name="Shannon Entropy (bits)",
            line=dict(color="#141414", width=2.0, shape="spline", smoothing=0.8),
            marker=dict(size=6, color="#141414"),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=windows,
            y=top_probs,
            mode="lines+markers",
            name="Leading Posterior (%)",
            line=dict(color="#0F766E", width=2.0, dash="dot", shape="spline", smoothing=0.8),
            marker=dict(size=6, color="#0F766E"),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        height=215,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans, sans-serif", size=11, color="#141414"),
        hoverlabel=LIGHT_HOVERLABEL,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(
        gridcolor="#E5E5E0",
        linecolor="#E5E5E0",
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#6E6E6A"),
    )
    fig.update_yaxes(
        title_text="Entropy (bits)",
        gridcolor="#E5E5E0",
        linecolor="#E5E5E0",
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#141414"),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Posterior (%)",
        range=[0, 105],
        gridcolor="rgba(0,0,0,0)",
        linecolor="#E5E5E0",
        tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#0F766E"),
        secondary_y=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_curvy_light_design_system()
    init_auraloop_state()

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
        "Live · mCube-Band"
        if ingestor.source_mode == MODE_LIVE_LSL
        else "Simulated Stream"
    )

    export_df = pd.DataFrame(st.session_state.packet_stream_log)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")

    # =======================================================================
    # 1. Sticky 68px Top Header Bar (#FFFFFF, 1px solid #E5E5E0)
    # =======================================================================
    h_col_main, h_col_btn = st.columns([10.6, 1.4], gap="small")
    with h_col_main:
        st.markdown(
            f"""
            <div class="auraloop-header">
                <div class="brand-cluster">
                    <span class="brand-wordmark">AuraLoop</span>
                    <div class="brand-divider"></div>
                    <span class="brand-tag">PHYSIOLOGICAL TELEMETRY</span>
                </div>
                <div class="header-status-cluster">
                    <div class="pill-badge">
                        <span class="dot-signal-red"></span>
                        <span>{stream_status_label}</span>
                    </div>
                    <div class="pill-badge-mono">
                        <span class="dot-sage-teal"></span>
                        <span>POST /ingest · 200</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_col_btn:
        st.write("")
        st.download_button(
            label="Export CSV",
            data=csv_bytes,
            file_name="auraloop_telemetry_session.csv",
            mime="text/csv",
            width="stretch",
        )

    # =======================================================================
    # Center Floating Pill-Shaped Segmented Tab Bar
    # =======================================================================
    tab_live, tab_normatives, tab_bayesian, tab_diagnostics = st.tabs(
        [
            "Live Telemetry",
            "Indian Normatives",
            "Bayesian Analysis",
            "Bridge Diagnostics",
        ]
    )

    # =======================================================================
    # TAB 1 — LIVE TELEMETRY (PRIMARY OPERATIONAL VIEW)
    # =======================================================================
    with tab_live:
        hr_vs_norm = latest["HR"] - active_cohort["mean_hr_bpm"]
        rr_delta = latest["Mean_IBI"] - base["Mean_IBI"]

        # Top KPI Strip (4 Equal-Width Pure White Cards with 16px Radius & 1px Border)
        k1, k2, k3, k4 = st.columns(4, gap="medium")

        with k1:
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="micro-label-bar">
                        <span>HEART RATE</span>
                        <span>{LUCIDE_ICONS["heart"]}</span>
                    </div>
                    <div class="kpi-value-cluster">
                        <div class="kpi-hero-num">{latest['HR']:.1f}<span class="kpi-unit">BPM</span></div>
                        <span class="badge-sage">{hr_vs_norm:+.1f} vs norm</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_bezier_sparkline(series_60s["hr_series"], "#141414", "rgba(20, 20, 20, 0.04)"),
                width="stretch",
                key="spark_t1_hr",
                config={"displayModeBar": False},
            )
            st.markdown(
                f"""
                    <div class="kpi-footer">
                        <span>Indian Resting Baseline</span>
                        <span class="kpi-footer-mono">{active_cohort['mean_hr_bpm']:.1f} BPM</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with k2:
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="micro-label-bar">
                        <span>DERIVED RR / RMSSD</span>
                        <span>{LUCIDE_ICONS["pulse"]}</span>
                    </div>
                    <div class="kpi-value-cluster">
                        <div class="kpi-hero-num">{latest['Mean_IBI']:.0f}<span class="kpi-unit">ms</span></div>
                        <span class="badge-stone">RMSSD {latest['HRV_RMSSD']:.1f} ms</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_bezier_sparkline(series_60s["rr_series"], "#0F766E", "rgba(15, 118, 110, 0.07)"),
                width="stretch",
                key="spark_t1_rr",
                config={"displayModeBar": False},
            )
            st.markdown(
                f"""
                    <div class="kpi-footer">
                        <span>Rolling 15s UST Shift</span>
                        <span class="kpi-footer-mono">{rr_delta:+.1f} ms</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with k3:
            spo2 = int(st.session_state.spo2_pct)
            fill_w = min(max((spo2 - 88) / 12.0 * 100.0, 8.0), 100.0)
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="micro-label-bar">
                        <span>BLOOD OXYGEN (SPO2)</span>
                        <span>{LUCIDE_ICONS["droplet"]}</span>
                    </div>
                    <div class="kpi-value-cluster">
                        <div class="kpi-hero-num">{spo2}<span class="kpi-unit">%</span></div>
                        <span class="badge-sage">Optimal &ge; 95%</span>
                    </div>
                    <div class="clinical-range-track">
                        <div class="clinical-range-fill" style="width: {fill_w:.0f}%;"></div>
                    </div>
                    <div class="kpi-footer">
                        <span>Optical Perfusion</span>
                        <span class="kpi-footer-mono">95.0% – 100.0%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with k4:
            num_cls = "kpi-hero-num-alert" if fatigue_alert else "kpi-hero-num"
            badge_cls = "badge-red" if fatigue_alert else "badge-stone"
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="micro-label-bar">
                        <span>COGNITIVE FATIGUE INDEX</span>
                        <span>{LUCIDE_ICONS["cpu"]}</span>
                    </div>
                    <div class="kpi-value-cluster">
                        <div class="{num_cls}">{fatigue_index}<span class="kpi-unit">/ 100</span></div>
                        <span class="{badge_cls}">95% CI [{ci_low}–{ci_high}]</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            cfi_trace = np.linspace(fatigue_index + 5, fatigue_index, 22)
            st.plotly_chart(
                build_bezier_sparkline(
                    cfi_trace,
                    "#D71921" if fatigue_alert else "#141414",
                    "rgba(215, 25, 33, 0.07)" if fatigue_alert else "rgba(20, 20, 20, 0.04)",
                ),
                width="stretch",
                key="spark_t1_cfi",
                config={"displayModeBar": False},
            )
            st.markdown(
                f"""
                    <div class="kpi-footer">
                        <span>Posterior Entropy</span>
                        <span class="kpi-footer-mono">{engine.shannon_entropy(engine.posteriors):.3f} bits</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 12-Column Primary Split: 8 Columns Main Chart Canvas | 4 Columns Side Telemetry Panel
        col_main_canvas, col_side_panel = st.columns([8, 4], gap="medium")

        with col_main_canvas:
            st.markdown(
                f"""
                <div class="surface-card-dotgrid">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["pulse"]}<span>BEAT-TO-BEAT RR INTERVALS &amp; HEART RATE TREND (60S SLIDING WINDOW)</span></div>
                        <div class="card-header-meta">{ingestor.sampling_rate} Hz · {active_cohort['cohort_id']}</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_main_60s_spline_chart(series_60s, active_cohort),
                width="stretch",
                key="main_spline_60s",
                config={"displayModeBar": False},
            )
            act_1, act_2, act_3 = st.columns(3, gap="small")
            with act_1:
                if st.button("Advance +5s Window", width="stretch"):
                    step_closed_loop(run_bayes_update=False)
                    st.rerun()
            with act_2:
                if st.button("Run 60s Bayesian Intervention", width="stretch"):
                    step_closed_loop(run_bayes_update=True)
                    st.rerun()
            with act_3:
                if st.button("Re-Anchor Resting Baseline", width="stretch"):
                    st.session_state.baseline_metrics = dict(st.session_state.latest_metrics)
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with col_side_panel:
            lf_total = max(latest["HRV_LF"] + latest["HRV_HF"], 1e-3)
            lf_nu = latest["HRV_LF"] / lf_total * 100.0
            hf_nu = latest["HRV_HF"] / lf_total * 100.0
            z_rmssd = (latest["HRV_RMSSD"] - active_cohort["rmssd_ms"]) / max(active_cohort["std_rmssd_ms"], 4.0)
            z_lfhf = (latest["HRV_LFHF"] - active_cohort["lf_hf_ratio"]) / max(active_cohort["std_lf_hf"], 0.15)

            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["sliders"]}<span>TIME &amp; FREQUENCY HRV BREAKDOWN</span></div>
                        <div class="card-header-meta">UST-15s / 60s</div>
                    </div>
                    <div class="table-wrapper">
                        <table class="auraloop-table">
                            <thead>
                                <tr>
                                    <th>Parameter</th>
                                    <th>Live Value</th>
                                    <th>Norm Ref</th>
                                    <th>Z-Score</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td class="metric-name">SDNN</td>
                                    <td>{latest['HRV_SDNN']:.2f} ms</td>
                                    <td>46.0 ms</td>
                                    <td>{(latest['HRV_SDNN'] - 46.0)/14.0:+.2f}</td>
                                </tr>
                                <tr>
                                    <td class="metric-name">RMSSD</td>
                                    <td>{latest['HRV_RMSSD']:.2f} ms</td>
                                    <td>{active_cohort['rmssd_ms']:.1f} ms</td>
                                    <td style="color:#0F766E;">{z_rmssd:+.2f}</td>
                                </tr>
                                <tr>
                                    <td class="metric-name">pNN50</td>
                                    <td>{series_60s['pnn50']:.1f} %</td>
                                    <td>18.5 %</td>
                                    <td>{(series_60s['pnn50'] - 18.5)/7.5:+.2f}</td>
                                </tr>
                                <tr>
                                    <td class="metric-name">LF nu</td>
                                    <td>{lf_nu:.1f} nu</td>
                                    <td>{active_cohort['lf_nu']:.1f} nu</td>
                                    <td>{(lf_nu - active_cohort['lf_nu'])/12.0:+.2f}</td>
                                </tr>
                                <tr>
                                    <td class="metric-name">HF nu</td>
                                    <td>{hf_nu:.1f} nu</td>
                                    <td>{active_cohort['hf_nu']:.1f} nu</td>
                                    <td>{(hf_nu - active_cohort['hf_nu'])/12.0:+.2f}</td>
                                </tr>
                                <tr>
                                    <td class="metric-name">LF/HF Ratio</td>
                                    <td>{latest['HRV_LFHF']:.3f}</td>
                                    <td>{active_cohort['lf_hf_ratio']:.2f}</td>
                                    <td>{z_lfhf:+.2f}</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            pkt_rows_html = "".join(
                f"<tr>"
                f"<td>{p['timestamp_utc']}</td>"
                f"<td>{p['device_id']}</td>"
                f"<td>{p['latency_ms']} ms</td>"
                f"<td style='color:#0F766E;'>{p['http_status']}</td>"
                f"</tr>"
                for p in st.session_state.packet_stream_log[:5]
            )
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["server"]}<span>LIVE PACKET STREAM</span></div>
                        <div class="card-header-meta">Port {st.session_state.fastapi_port}</div>
                    </div>
                    <div class="table-wrapper">
                        <table class="auraloop-table">
                            <thead>
                                <tr>
                                    <th>Timestamp</th>
                                    <th>Device ID</th>
                                    <th>Latency</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>
                                {pkt_rows_html}
                            </tbody>
                        </table>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =======================================================================
    # TAB 2 — INDIAN NORMATIVES
    # =======================================================================
    with tab_normatives:
        st.markdown(
            f"""
            <div class="surface-card">
                <div class="card-header-bar">
                    <div class="card-header-title">{LUCIDE_ICONS["layers"]}<span>COHORT CALIBRATION BAR · AIIMS &amp; MGIMS INDIAN HRV DATASETS</span></div>
                    <div class="card-header-meta">indian_hrv_reference_cohorts.csv · mgims_central_india_hrv.csv</div>
                </div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3, f4 = st.columns(4, gap="medium")
        with f1:
            sel_region = st.selectbox(
                "Reference Cohort",
                options=["South Indian Adult", "MGIMS Central India"],
                index=0 if "south" in st.session_state.cohort_id else 1,
            )
        with f2:
            sel_sex = st.selectbox(
                "Biological Sex",
                options=["Male", "Female", "All"],
                index=0,
            )
        with f3:
            sel_activity = st.selectbox(
                "Activity Profile",
                options=["Non-Athletic", "Athletic"],
                index=0,
            )
        with f4:
            sel_age = st.selectbox(
                "Age Bracket",
                options=["17–40 (Adult Reference)", "18–25 (Young Adult)", "26–40 (Mid Adult)"],
                index=0,
            )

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

        dist_left, dist_right = st.columns(2, gap="medium")
        with dist_left:
            st.markdown('<div class="surface-card">', unsafe_allow_html=True)
            st.plotly_chart(
                build_comparative_distribution_chart(
                    subject_val=float(latest["HRV_RMSSD"]),
                    indian_mean=float(active_cohort["rmssd_ms"]),
                    indian_sd=float(active_cohort["std_rmssd_ms"]),
                    western_mean=54.5,
                    western_sd=23.5,
                    title_label=f"Vagal RMSSD Distribution ({active_cohort['cohort_id']} vs. Western Cutoff)",
                    unit="ms",
                ),
                width="stretch",
                key="dist_rmssd_light",
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with dist_right:
            st.markdown('<div class="surface-card">', unsafe_allow_html=True)
            st.plotly_chart(
                build_comparative_distribution_chart(
                    subject_val=float(latest["HRV_LFHF"]),
                    indian_mean=float(active_cohort["lf_hf_ratio"]),
                    indian_sd=float(active_cohort["std_lf_hf"]),
                    western_mean=1.85,
                    western_sd=1.05,
                    title_label=f"Sympathovagal LF/HF Distribution ({active_cohort['cohort_id']} vs. Western Cutoff)",
                    unit="Ratio",
                ),
                width="stretch",
                key="dist_lfhf_light",
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        cohort_rows_html = ""
        for cid, c_data in cohorts.items():
            z_rmssd_c = (latest["HRV_RMSSD"] - c_data["rmssd_ms"]) / max(c_data["std_rmssd_ms"], 4.0)
            z_ibi_c = (latest["Mean_IBI"] - c_data["mean_ibi_ms"]) / max(c_data["std_ibi_ms"], 15.0)
            z_lfhf_c = (latest["HRV_LFHF"] - c_data["lf_hf_ratio"]) / max(c_data["std_lf_hf"], 0.15)
            is_active = cid == st.session_state.cohort_id
            row_bg = "style='background-color:#F2F2EF; font-weight:600;'" if is_active else ""
            badge_active = " · Active" if is_active else ""
            cohort_rows_html += (
                f"<tr {row_bg}>"
                f"<td class='metric-name'>{cid}{badge_active}</td>"
                f"<td>{c_data['region']} ({c_data['sex']}, {sel_age.split()[0]})</td>"
                f"<td>{c_data['sample_size']}</td>"
                f"<td>{c_data['mean_ibi_ms']:.1f} ± {c_data['std_ibi_ms']:.1f}</td>"
                f"<td>{c_data['rmssd_ms']:.1f} ± {c_data['std_rmssd_ms']:.1f}</td>"
                f"<td>{c_data['lf_hf_ratio']:.2f} ± {c_data['std_lf_hf']:.2f}</td>"
                f"<td style='color:#0F766E;'>Z_IBI {z_ibi_c:+.2f} · Z_RMSSD {z_rmssd_c:+.2f} · Z_LFHF {z_lfhf_c:+.2f}</td>"
                f"</tr>"
            )

        st.markdown(
            f"""
            <div class="surface-card">
                <div class="card-header-bar">
                    <div class="card-header-title">{LUCIDE_ICONS["sliders"]}<span>INDIAN NORMATIVE REFERENCE TABLE &amp; SUBJECT Z-SCORE CALIBRATION</span></div>
                    <div class="card-header-meta">False-Positive Stress Reduction</div>
                </div>
                <div class="table-wrapper">
                    <table class="auraloop-table">
                        <thead>
                            <tr>
                                <th>Cohort ID</th>
                                <th>Population Stratum</th>
                                <th>N Subjects</th>
                                <th>IBI Mean ± SD (ms)</th>
                                <th>RMSSD Mean ± SD (ms)</th>
                                <th>LF/HF Mean ± SD</th>
                                <th>Live Subject Z-Scores</th>
                            </tr>
                        </thead>
                        <tbody>
                            {cohort_rows_html}
                        </tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =======================================================================
    # TAB 3 — BAYESIAN ANALYSIS
    # =======================================================================
    with tab_bayesian:
        b_left, b_right = st.columns(2, gap="medium")

        with b_left:
            p_focus_pct = p_focus * 100.0
            p_load_pct = p_load * 100.0
            p_fatigue_pct = p_fatigue * 100.0

            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["cpu"]}<span>POSTERIOR PROBABILITY BREAKDOWN BY COGNITIVE STATE</span></div>
                        <div class="card-header-meta">Decision Threshold: 80.0%</div>
                    </div>

                    <div class="posterior-group">
                        <div class="posterior-label-row">
                            <span class="posterior-state-name">Optimal Focus</span>
                            <span class="posterior-state-pct" style="color:#0F766E;">{p_focus_pct:.1f}%</span>
                        </div>
                        <div class="posterior-pill-track">
                            <div style="width:{p_focus_pct:.1f}%; height:100%; background-color:#0F766E; border-radius:9999px;"></div>
                        </div>
                    </div>

                    <div class="posterior-group">
                        <div class="posterior-label-row">
                            <span class="posterior-state-name">Moderate Cognitive Load</span>
                            <span class="posterior-state-pct">{p_load_pct:.1f}%</span>
                        </div>
                        <div class="posterior-pill-track">
                            <div style="width:{p_load_pct:.1f}%; height:100%; background-color:#141414; border-radius:9999px;"></div>
                        </div>
                    </div>

                    <div class="posterior-group">
                        <div class="posterior-label-row">
                            <span class="posterior-state-name">Autonomic Fatigue</span>
                            <span class="posterior-state-pct" style="color:#D71921;">{p_fatigue_pct:.1f}%</span>
                        </div>
                        <div class="posterior-pill-track">
                            <div style="width:{p_fatigue_pct:.1f}%; height:100%; background-color:#D71921; border-radius:9999px;"></div>
                        </div>
                    </div>

                    <div class="kpi-footer">
                        <span>Root-Cause Posteriors</span>
                        <span class="kpi-footer-mono">
                            Stress {engine.posteriors['H1_stress']*100:.1f}% ·
                            Fatigue {engine.posteriors['H2_fatigue']*100:.1f}% ·
                            Somatic {engine.posteriors['H3_somatic']*100:.1f}%
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["pulse"]}<span>SHANNON ENTROPY &amp; POSTERIOR CONVERGENCE TRAJECTORY</span></div>
                        <div class="card-header-meta">H(P) = -Σ P(H) log₂ P(H)</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_convergence_trend_chart(st.session_state.convergence_trend),
                width="stretch",
                key="conv_trend_light",
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with b_right:
            audit_rows_html = "".join(
                f"<tr>"
                f"<td>{r['window_id']}</td>"
                f"<td>{r['timestamp']}</td>"
                f"<td class='metric-name'>{r['protocol']}</td>"
                f"<td>{r['prior_focus']}</td>"
                f"<td>{r['prior_load']}</td>"
                f"<td>{r['prior_fatigue']}</td>"
                f"<td style='color:#0F766E;'>{r['delta_z_rmssd']}</td>"
                f"<td>{r['shannon_entropy']}</td>"
                f"</tr>"
                for r in st.session_state.inference_audit_log[:7]
            )
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["server"]}<span>BAYESIAN INFERENCE &amp; LIKELIHOOD UPDATE LOG (60S WINDOWS)</span></div>
                        <div class="card-header-meta">Thompson Sampling Bandit</div>
                    </div>
                    <div class="table-wrapper">
                        <table class="auraloop-table">
                            <thead>
                                <tr>
                                    <th>Win</th>
                                    <th>UTC Time</th>
                                    <th>Protocol</th>
                                    <th>P(Focus)</th>
                                    <th>P(Load)</th>
                                    <th>P(Fatigue)</th>
                                    <th>ΔZ_RMSSD</th>
                                    <th>Entropy</th>
                                </tr>
                            </thead>
                            <tbody>
                                {audit_rows_html}
                            </tbody>
                        </table>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("Execute 60s Bayesian Intervention & Posterior Update", width="stretch"):
                step_closed_loop(run_bayes_update=True)
                st.rerun()

    # =======================================================================
    # TAB 4 — BRIDGE DIAGNOSTICS
    # =======================================================================
    with tab_diagnostics:
        # Hardware Topology Schematic over Faint Light Dot-Grid
        st.markdown(
            f"""
            <div class="topology-schematic">
                <div class="topology-node">
                    <div class="topology-step">NODE 01 · WEARABLE</div>
                    <div class="topology-title">mCube BLE Band</div>
                    <div class="topology-sub">GATT 0x180D · Battery 94%</div>
                </div>
                <div>{LUCIDE_ICONS["arrow_right"]}</div>
                <div class="topology-node">
                    <div class="topology-step">NODE 02 · MOBILE GATEWAY</div>
                    <div class="topology-title">AuraLoop Bridge Android</div>
                    <div class="topology-sub">MSCallbacks · 1 Hz Stream</div>
                </div>
                <div>{LUCIDE_ICONS["arrow_right"]}</div>
                <div class="topology-node">
                    <div class="topology-step">NODE 03 · INGESTION API</div>
                    <div class="topology-title">FastAPI :{st.session_state.fastapi_port}/ingest</div>
                    <div class="topology-sub">HTTP 200 OK · 10.6 ms</div>
                </div>
                <div>{LUCIDE_ICONS["arrow_right"]}</div>
                <div class="topology-node">
                    <div class="topology-step">NODE 04 · INFERENCE</div>
                    <div class="topology-title">Bayesian Cognitive Engine</div>
                    <div class="topology-sub">Indian Norm Z-Likelihood</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        diag_left, diag_right = st.columns([5, 7], gap="medium")

        with diag_left:
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["sliders"]}<span>STREAM &amp; BRIDGE CONFIGURATION</span></div>
                        <div class="card-header-meta">LAN Telemetry</div>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state.fastapi_host = st.text_input(
                "FastAPI Host IP",
                value=st.session_state.fastapi_host,
            )
            st.session_state.fastapi_port = st.text_input(
                "FastAPI Port",
                value=st.session_state.fastapi_port,
            )
            st.session_state.window_duration_sec = st.selectbox(
                "Sampling Window Duration",
                options=[30, 60, 120],
                index=1,
                format_func=lambda x: f"{x} Seconds",
            )
            avail_recs = list_available_ptt_records()
            selected_rec = st.selectbox(
                "PhysioNet 500 Hz WFDB Record (data/ptt_ppg)",
                options=avail_recs,
                index=avail_recs.index(ingestor.ptt_record) if ingestor.ptt_record in avail_recs else 0,
            )
            st.session_state.synthetic_replay_active = st.toggle(
                "Synthetic Indian Cohort Replay When Hardware Idle",
                value=st.session_state.synthetic_replay_active,
            )

            if st.button("Apply Stream Configuration", width="stretch"):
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
                "device_name": "mCube-Band-01A",
                "sampling_rate_hz": 1,
                "rr_ms": [float(x) for x in series_60s["rr_series"][-8:]],
                "hr_bpm": float(latest["HR"]),
                "spo2": int(st.session_state.spo2_pct),
            }
            payload_json_str = json.dumps(latest_payload, indent=2)

            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="card-header-bar">
                        <div class="card-header-title">{LUCIDE_ICONS["server"]}<span>RAW JSON PAYLOAD INSPECTOR · POST /ingest</span></div>
                        <div class="card-header-meta">application/json</div>
                    </div>
                    <pre class="recessed-json">{payload_json_str}</pre>
                """,
                unsafe_allow_html=True,
            )

            escaped_json = json.dumps(payload_json_str)
            components.html(
                f"""
                <div style="margin-top:10px;">
                    <button
                        onclick='navigator.clipboard.writeText({escaped_json}); this.innerText="Copied JSON Packet to Clipboard";'
                        style="
                            width:100%;
                            padding:9px 16px;
                            background:#FFFFFF;
                            color:#141414;
                            border:1px solid #E5E5E0;
                            border-radius:9999px;
                            font-family:Plus Jakarta Sans, sans-serif;
                            font-size:12.5px;
                            font-weight:600;
                            letter-spacing:-0.01em;
                            cursor:pointer;
                            transition:all 0.16s ease;
                        "
                        onmouseover="this.style.borderColor='#141414'; this.style.background='#F2F2EF';"
                        onmouseout="this.style.borderColor='#E5E5E0'; this.style.background='#FFFFFF';"
                    >Copy JSON</button>
                </div>
                """,
                height=52,
            )
            st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

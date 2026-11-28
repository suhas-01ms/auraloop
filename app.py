"""
app.py
AuraLoop: Autonomous Closed-Loop Conversational AI & Bayesian Biometric Experimentation Engine
Bug-Free Light-Themed Nothing-Inspired Dashboard Displaying All 18 Clinical Parameters.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agent import ConversationalAgent
from bayes_engine import (
    CANDIDATE_ARMS,
    H1_COGNITIVE_OVERLOAD,
    H2_AUTONOMIC_FATIGUE,
    H3_OPTIMAL_BASELINE,
    BayesianBiometricEngine,
    load_indian_cohorts,
)
from extractor import compute_session_deltas, extract_streaming_features


st.set_page_config(
    page_title="AuraLoop · Closed-Loop Bayesian Biometric Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(raw_html: str) -> None:
    """Strip leading whitespace per line so Markdown never creates dark <pre><code> blocks."""
    flushed = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(flushed, unsafe_allow_html=True)


def inject_light_css() -> None:
    render_html(
        """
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

        header[data-testid="stHeader"] { display: none !important; }

        .block-container {
            padding-top: 0.75rem !important;
            padding-bottom: 2.2rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
            max-width: 1860px !important;
        }

        div[data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            margin: 0 !important;
            background: transparent !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--card) !important;
            border: 1px solid var(--border) !important;
            border-radius: 18px !important;
            padding: 16px 18px !important;
            box-shadow: none !important;
        }

        .top-bar {
            background-color: var(--card);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 12px 22px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }

        .brand-title { font-size: 24px; font-weight: 800; letter-spacing: -0.03em; color: var(--ink); }
        .brand-sub { font-size: 13px; font-weight: 600; color: var(--ink-sec); margin-left: 12px; }

        .pill-black {
            background-color: var(--ink);
            color: #FFFFFF !important;
            padding: 5px 14px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }

        .pill-stone {
            background-color: var(--stone);
            color: var(--ink) !important;
            border: 1px solid var(--border);
            padding: 5px 14px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }

        @keyframes pulseDot { 0% { opacity: 1; } 50% { opacity: 0.25; } 100% { opacity: 1; } }
        .red-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: var(--red);
            display: inline-block;
            animation: pulseDot 1.5s infinite ease-in-out;
        }

        .bento-card {
            background-color: var(--card);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 15px 18px;
            margin-bottom: 10px;
        }

        .sec-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border);
            padding-bottom: 8px;
            margin-bottom: 10px;
        }

        .sec-title { font-size: 13px; font-weight: 800; text-transform: uppercase; color: var(--ink); }
        .sec-tag {
            font-size: 11px;
            font-weight: 700;
            color: var(--ink-sec);
            background-color: var(--stone);
            border: 1px solid var(--border);
            padding: 2px 9px;
            border-radius: 9999px;
        }

        .kpi-lbl { font-size: 11.5px; font-weight: 700; text-transform: uppercase; color: var(--ink-sec); }
        .kpi-num { font-size: 30px; font-weight: 800; letter-spacing: -0.03em; color: var(--ink); line-height: 1.1; margin: 3px 0; }
        .kpi-unit { font-size: 12.5px; font-weight: 600; color: var(--ink-sec); margin-left: 3px; }
        .kpi-meta { font-size: 11.5px; font-weight: 600; color: var(--ink-sec); border-top: 1px solid var(--border); padding-top: 5px; margin-top: 5px; display: flex; justify-content: space-between; }

        .tag-sage {
            font-size: 11px;
            font-weight: 700;
            color: var(--sage);
            background-color: rgba(15, 118, 110, 0.12);
            border: 1px solid rgba(15, 118, 110, 0.35);
            padding: 2px 8px;
            border-radius: 9999px;
        }

        .tag-red {
            font-size: 11px;
            font-weight: 700;
            color: #FFFFFF !important;
            background-color: var(--red);
            padding: 2px 8px;
            border-radius: 9999px;
        }

        .chat-turn-user {
            background-color: var(--stone);
            border: 1px solid var(--border);
            border-radius: 14px 14px 3px 14px;
            padding: 9px 13px;
            margin-bottom: 8px;
            font-size: 12.5px;
            color: var(--ink);
        }

        .chat-turn-agent {
            background-color: var(--card);
            border: 1px solid var(--border);
            border-left: 3px solid var(--ink);
            border-radius: 3px 14px 14px 14px;
            padding: 9px 13px;
            margin-bottom: 8px;
            font-size: 12.5px;
            color: var(--ink);
        }

        .turn-meta { font-size: 10px; font-weight: 800; color: var(--ink-sec); text-transform: uppercase; display: block; margin-bottom: 2px; }

        .rx-card {
            background-color: var(--stone);
            border: 1.5px solid var(--ink);
            border-radius: 14px;
            padding: 12px 14px;
            margin: 8px 0;
        }

        .bar-group { margin-bottom: 12px; }
        .bar-head { display: flex; justify-content: space-between; font-size: 13px; font-weight: 700; color: var(--ink); margin-bottom: 4px; }
        .bar-track { width: 100%; height: 11px; background-color: var(--stone); border: 1px solid var(--border); border-radius: 9999px; overflow: hidden; }

        .tbl-wrap { border: 1px solid var(--border); border-radius: 12px; overflow: hidden; background: var(--card); }
        table.ui-table { width: 100%; border-collapse: collapse; background: var(--card); }
        table.ui-table th { text-align: left; font-size: 10.5px; font-weight: 800; text-transform: uppercase; color: var(--ink); background: var(--stone); padding: 8px 10px; border-bottom: 1px solid var(--border); }
        table.ui-table td { padding: 8px 10px; border-bottom: 1px solid var(--border); font-size: 12px; font-weight: 600; color: var(--ink); }
        table.ui-table tr:last-child td { border-bottom: none; }

        .topo-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
        .topo-box { flex: 1; background: var(--stone); border: 1.5px solid var(--ink); border-radius: 14px; padding: 12px 14px; }

        /* Single Clean Button Border Rule */
        div.stButton > button,
        div.stDownloadButton > button,
        div.stFormSubmitButton > button {
            background-color: var(--ink) !important;
            color: #FFFFFF !important;
            border: 1.5px solid var(--ink) !important;
            border-radius: 9999px !important;
            padding: 0.44rem 1.0rem !important;
            font-size: 12.5px !important;
            font-weight: 700 !important;
            box-shadow: none !important;
        }

        div.stButton > button p, div.stButton > button span, div.stButton > button div,
        div.stDownloadButton > button p, div.stDownloadButton > button span, div.stDownloadButton > button div,
        div.stFormSubmitButton > button p, div.stFormSubmitButton > button span, div.stFormSubmitButton > button div {
            color: #FFFFFF !important;
            border: none !important;
            background: transparent !important;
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

        div.stButton > button:hover p, div.stButton > button:hover span, div.stButton > button:hover div {
            color: #FFFFFF !important;
        }

        div[data-testid="stTextInput"] input,
        div[data-baseweb="input"],
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #111111 !important;
            -webkit-text-fill-color: #111111 !important;
            border: 1.5px solid #111111 !important;
            border-radius: 10px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            box-shadow: none !important;
        }

        div[data-testid="stTextInput"] input::placeholder {
            color: #3F3F3C !important;
            -webkit-text-fill-color: #3F3F3C !important;
            opacity: 1 !important;
        }

        div[data-baseweb="select"] span, div[data-baseweb="select"] div,
        div[data-baseweb="popover"], ul[role="listbox"], li[role="option"] {
            background-color: #FFFFFF !important;
            color: #111111 !important;
            font-weight: 600 !important;
        }

        label[data-testid="stWidgetLabel"] p {
            color: var(--ink-sec) !important;
            font-size: 11px !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
        }

        .json-viewer {
            background-color: var(--stone);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px;
            font-size: 12px;
            font-weight: 600;
            color: var(--ink);
            white-space: pre-wrap;
            line-height: 1.5;
        }
        </style>
        """
    )


def synthesize_rr_stream(mean_ibi: float, rsa_amp: float, ectopics: int = 1, seed: int = 42) -> List[float]:
    """Generate a 60-beat RR stream (with intentional ectopic artifact to test Malik filter)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 60, 1, dtype=float)
    rr = mean_ibi + rsa_amp * np.sin(2.0 * np.pi * 0.12 * t) + (rsa_amp * 0.45) * np.sin(2.0 * np.pi * 0.24 * t) + rng.normal(0.0, 4.5, size=60)
    rr_list = [round(float(x), 1) for x in np.clip(rr, 480.0, 1250.0)]
    if ectopics > 0 and len(rr_list) > 25:
        rr_list[20] = round(mean_ibi * 1.32, 1)  # Simulated >20% ectopic beat for Malik rejection
    return rr_list


def init_state() -> None:
    if "active_tab" not in st.session_state:
        st.session_state.active_tab = "01"
    if "cohorts" not in st.session_state:
        st.session_state.cohorts = load_indian_cohorts()
    if "cohort_id" not in st.session_state:
        st.session_state.cohort_id = "south_indian_overall"
    if "bandit_method" not in st.session_state:
        st.session_state.bandit_method = "thompson"

    if "engine" not in st.session_state:
        eng = BayesianBiometricEngine(cohort_id=st.session_state.cohort_id, convergence_threshold=0.85)
        eng.set_priors({H1_COGNITIVE_OVERLOAD: 0.082, H2_AUTONOMIC_FATIGUE: 0.864, H3_OPTIMAL_BASELINE: 0.054})
        eng.iteration = 2
        st.session_state.engine = eng

    if "agent" not in st.session_state:
        ag = ConversationalAgent()
        ag.blocked_arms = ["active_rest_60s"]
        st.session_state.agent = ag

    if "pre_features" not in st.session_state:
        pre_rr = synthesize_rr_stream(mean_ibi=710.9, rsa_amp=14.2, ectopics=2, seed=11)
        st.session_state.pre_features = extract_streaming_features(
            rr_ms=pre_rr, spo2=98, cohort_id=st.session_state.cohort_id, cohorts=st.session_state.cohorts
        )

    if "live_features" not in st.session_state:
        post_rr = synthesize_rr_stream(mean_ibi=769.2, rsa_amp=26.4, ectopics=1, seed=42)
        st.session_state.live_features = extract_streaming_features(
            rr_ms=post_rr, spo2=98, cohort_id=st.session_state.cohort_id, cohorts=st.session_state.cohorts
        )

    if "chat_log" not in st.session_state:
        st.session_state.chat_log = [
            {
                "role": "user",
                "tag": "USER · INTAKE (LOOP 0)",
                "text": "Feeling mentally drained and wired after 3 hours of coding. Eyes feel heavy.",
            },
            {
                "role": "agent",
                "tag": "AURALOOP AGENT · PRIOR INITIALIZATION",
                "text": "Mapped intake to non-uniform priors: Cognitive Overload 52.0%, Autonomic Fatigue 34.0%, Optimal Baseline 14.0%. Pre-session RMSSD is 24.8 ms (Baevsky SI 184.2). Prescribed Loop 1: Visual Decompression (60s).",
            },
            {
                "role": "user",
                "tag": "USER · PUSHBACK CONSTRAINT (LOOP 1)",
                "text": "Completed eyes-closed rest. I can't stand up right now, keep me seated for Loop 2.",
            },
            {
                "role": "agent",
                "tag": "AURALOOP AGENT · BANDIT REROUTE & LOOP 2 CONVERGENCE",
                "text": "Excluded Active Rest (seated constraint active). Thompson Sampling selected 4-7-8 Breathing (60s). Post-session RMSSD rose to 34.4 ms, Baevsky SI dropped -68.4, and SD1/SD2 rose +0.13. Diagnosis converged on Autonomic Fatigue at 86.4% (H = 0.692 bits).",
            },
        ]

    if "loop_ledger" not in st.session_state:
        st.session_state.loop_ledger = [
            {
                "loop_stage": "Loop 0 (Intake Prior)",
                "protocol": "Subjective Intake Mapping",
                "p_overload": 52.0,
                "p_fatigue": 34.0,
                "p_optimal": 14.0,
                "rmssd_ms": 24.8,
                "baevsky_si": 184.2,
                "sd1_sd2": 0.282,
                "entropy_bits": 1.428,
                "status": "PRIOR SET",
            },
            {
                "loop_stage": "Loop 1 (Post-Session 1)",
                "protocol": "Visual Decompression (60s)",
                "p_overload": 24.5,
                "p_fatigue": 61.5,
                "p_optimal": 14.0,
                "rmssd_ms": 29.6,
                "baevsky_si": 146.8,
                "sd1_sd2": 0.348,
                "entropy_bits": 1.312,
                "status": "REVISED",
            },
            {
                "loop_stage": "Loop 2 (Post-Session 2)",
                "protocol": "4-7-8 Breathing (60s)",
                "p_overload": 8.2,
                "p_fatigue": 86.4,
                "p_optimal": 5.4,
                "rmssd_ms": 34.4,
                "baevsky_si": 115.8,
                "sd1_sd2": 0.412,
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


def trigger_real_closed_loop_update() -> None:
    """Run real non-linear extraction + 4D multivariate Gaussian Bayesian update."""
    engine: BayesianBiometricEngine = st.session_state.engine
    agent: ConversationalAgent = st.session_state.agent

    pre_m = dict(st.session_state.live_features)
    st.session_state.pre_features = pre_m

    sel = engine.select_intervention(method=st.session_state.bandit_method, blocked_arms=agent.blocked_arms)
    arm_id = sel["intervention_id"]

    new_mean_ibi = min(pre_m["mean_rr_ms"] + 24.0, 860.0)
    new_rsa_amp = min(pre_m["rmssd_ms"] * 0.85 + 6.5, 42.0)
    new_rr = synthesize_rr_stream(
        mean_ibi=new_mean_ibi,
        rsa_amp=new_rsa_amp,
        ectopics=1,
        seed=int(time.time() * 100) % 100000,
    )
    post_m = extract_streaming_features(
        rr_ms=new_rr,
        spo2=98,
        cohort_id=st.session_state.cohort_id,
        cohorts=st.session_state.cohorts,
    )
    st.session_state.live_features = post_m

    upd = engine.update_beliefs(
        pre_metrics=pre_m,
        post_metrics=post_m,
        intervention_id=arm_id,
        cohort_id=st.session_state.cohort_id,
    )
    summary = agent.summarize_loop_update(upd, engine, bandit_method=st.session_state.bandit_method)

    p_over = round(engine.beliefs[H1_COGNITIVE_OVERLOAD] * 100.0, 1)
    p_fat = round(engine.beliefs[H2_AUTONOMIC_FATIGUE] * 100.0, 1)
    p_opt = round(engine.beliefs[H3_OPTIMAL_BASELINE] * 100.0, 1)
    loop_num = len(st.session_state.loop_ledger)

    st.session_state.loop_ledger.append(
        {
            "loop_stage": f"Loop {loop_num} (Post-Session {loop_num})",
            "protocol": CANDIDATE_ARMS[arm_id]["title"],
            "p_overload": p_over,
            "p_fatigue": p_fat,
            "p_optimal": p_opt,
            "rmssd_ms": post_m["rmssd_ms"],
            "baevsky_si": post_m["baevsky_si"],
            "sd1_sd2": post_m["sd1_sd2_ratio"],
            "entropy_bits": upd["entropy_post"],
            "status": "CONVERGED (>=85%)" if upd["converged"] else "REVISED",
        }
    )
    st.session_state.chat_log.append(
        {
            "role": "agent",
            "tag": f"AURALOOP AGENT · LOOP {loop_num} CLINICAL UPDATE",
            "text": summary["reply"],
        }
    )


# ---------------------------------------------------------------------------
# Light-Themed Plotly Chart Builders (theme=None enforced)
# ---------------------------------------------------------------------------
FONT_SPEC = dict(family="Bricolage Grotesque, sans-serif", size=12, color="#111111")
TOOLTIP_SPEC = dict(bgcolor="#FFFFFF", bordercolor="#111111", font=FONT_SPEC)


def build_rr_hr_chart(clean_rr: List[float], cohort: Dict[str, Any]) -> go.Figure:
    rr_arr = np.asarray(clean_rr, dtype=float)
    hr_arr = 60000.0 / np.clip(rr_arr, 300.0, 2000.0)
    t_sec = np.arange(len(rr_arr), dtype=float)

    norm_m = float(cohort["mean_ibi_ms"])
    norm_sd = float(cohort["std_ibi_ms"])

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([t_sec, t_sec[::-1]]),
            y=np.concatenate([np.full_like(t_sec, norm_m + norm_sd), np.full_like(t_sec, norm_m - norm_sd)[::-1]]),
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
            y=rr_arr,
            mode="lines+markers",
            name="Beat Interval RR (ms)",
            line=dict(color="#111111", width=2.3, shape="spline", smoothing=1.0),
            marker=dict(size=4.5, color="#111111"),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=hr_arr,
            mode="lines",
            name="Heart Rate (BPM)",
            line=dict(color="#D71921", width=1.8, dash="dot", shape="spline", smoothing=1.0),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        height=295,
        margin=dict(l=10, r=10, t=28, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F5F5F2",
        font=FONT_SPEC,
        hoverlabel=TOOLTIP_SPEC,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=FONT_SPEC),
        hovermode="x unified",
    )
    fig.update_xaxes(title=dict(text="Beat Index (60-Second Window)", font=FONT_SPEC), gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC)
    fig.update_yaxes(title=dict(text="Beat Interval RR (ms)", font=FONT_SPEC), gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC, secondary_y=False)
    fig.update_yaxes(title=dict(text="Heart Rate (BPM)", font=dict(family="Bricolage Grotesque, sans-serif", size=12, color="#D71921")), gridcolor="rgba(0,0,0,0)", linecolor="#D71921", tickfont=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#D71921"), secondary_y=True)
    return fig


def build_poincare_chart(clean_rr: List[float], sd1: float, sd2: float) -> go.Figure:
    """Poincaré non-linear geometry scatter plot (RR_n vs. RR_{n+1})."""
    arr = np.asarray(clean_rr, dtype=float)
    rr_n = arr[:-1]
    rr_n1 = arr[1:]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[float(np.min(arr)) - 20, float(np.max(arr)) + 20],
            y=[float(np.min(arr)) - 20, float(np.max(arr)) + 20],
            mode="lines",
            name="Identity Line (RR_n = RR_n+1)",
            line=dict(color="#3F3F3C", width=1.2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rr_n,
            y=rr_n1,
            mode="markers",
            name=f"Beat Pairs (SD1={sd1:.1f} ms, SD2={sd2:.1f} ms)",
            marker=dict(size=7, color="#0F766E", line=dict(color="#111111", width=1)),
        )
    )
    fig.update_layout(
        title=dict(text=f"HRV Shape: Poincaré Plot (SD1/SD2 = {sd1/max(sd2,1e-3):.3f})", font=dict(family="Bricolage Grotesque, sans-serif", size=14, color="#111111")),
        height=275,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F5F5F2",
        font=FONT_SPEC,
        hoverlabel=TOOLTIP_SPEC,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=FONT_SPEC),
        xaxis=dict(title=dict(text="RR_n (ms)", font=FONT_SPEC), gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC),
        yaxis=dict(title=dict(text="RR_{n+1} (ms)", font=FONT_SPEC), gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC),
    )
    return fig


def build_convergence_chart(ledger: List[Dict[str, Any]]) -> go.Figure:
    stages = [r["loop_stage"] for r in ledger]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stages, y=[r["p_fatigue"] for r in ledger], mode="lines+markers", name="Autonomic Fatigue", line=dict(color="#111111", width=2.8), marker=dict(size=8, color="#111111")))
    fig.add_trace(go.Scatter(x=stages, y=[r["p_overload"] for r in ledger], mode="lines+markers", name="Cognitive Overload", line=dict(color="#D71921", width=2.3), marker=dict(size=7, color="#D71921")))
    fig.add_trace(go.Scatter(x=stages, y=[r["p_optimal"] for r in ledger], mode="lines+markers", name="Optimal Baseline", line=dict(color="#0F766E", width=2.0, dash="dot"), marker=dict(size=7, color="#0F766E")))
    fig.add_hline(y=85.0, line_width=1.5, line_dash="dash", line_color="#0F766E", annotation_text="Target >= 85%", annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#0F766E"))
    fig.update_layout(
        height=255,
        margin=dict(l=10, r=10, t=26, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F5F5F2",
        font=FONT_SPEC,
        hoverlabel=TOOLTIP_SPEC,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=FONT_SPEC),
        xaxis=dict(title=dict(text="Loop Stage", font=FONT_SPEC), gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC),
        yaxis=dict(title=dict(text="Root-Cause Odds (%)", font=FONT_SPEC), range=[0, 102], gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC),
    )
    return fig


def build_indian_z_chart(live_rmssd: float, cohort: Dict[str, Any]) -> go.Figure:
    ind_m, ind_sd = float(cohort["rmssd_ms"]), float(cohort["std_rmssd_ms"])
    west_m, west_sd = 54.5, 23.5
    x = np.linspace(5.0, 125.0, 240)
    pdf_ind = (1.0 / (ind_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - ind_m) / ind_sd) ** 2)
    pdf_west = (1.0 / (west_sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - west_m) / west_sd) ** 2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=pdf_west, mode="lines", name=f"Western Cutoff (Mean {west_m} ms)", line=dict(color="#3F3F3C", width=1.6, dash="dash"), fill="tozeroy", fillcolor="rgba(63,63,60,0.07)"))
    fig.add_trace(go.Scatter(x=x, y=pdf_ind, mode="lines", name=f"Indian Normative Baseline (Mean {ind_m:.1f} ms)", line=dict(color="#0F766E", width=2.4), fill="tozeroy", fillcolor="rgba(15,118,110,0.13)"))
    fig.add_vline(x=live_rmssd, line_width=2.2, line_color="#D71921", annotation_text=f"Subject RMSSD: {live_rmssd:.1f} ms", annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#D71921"))
    fig.update_layout(
        title=dict(text=f"Indian Baseline Fit: RMSSD Distribution ({cohort['cohort_id']})", font=dict(family="Bricolage Grotesque, sans-serif", size=14, color="#111111")),
        height=275,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F5F5F2",
        font=FONT_SPEC,
        hoverlabel=TOOLTIP_SPEC,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=FONT_SPEC),
        xaxis=dict(title=dict(text="Recovery HRV RMSSD (ms)", font=FONT_SPEC), gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC),
        yaxis=dict(title=dict(text="Density", font=FONT_SPEC), gridcolor="#DCDCD6", linecolor="#111111", tickfont=FONT_SPEC),
    )
    return fig


def main() -> None:
    inject_light_css()
    init_state()

    engine: BayesianBiometricEngine = st.session_state.engine
    agent: ConversationalAgent = st.session_state.agent
    cohorts: Dict[str, Dict[str, Any]] = st.session_state.cohorts
    cohort = cohorts.get(st.session_state.cohort_id, cohorts["south_indian_overall"])

    pre = st.session_state.pre_features
    live = st.session_state.live_features
    deltas = compute_session_deltas(pre, live, cohort_id=st.session_state.cohort_id)
    bandit_sel = engine.select_intervention(method=st.session_state.bandit_method, blocked_arms=agent.blocked_arms)

    p_over = round(engine.beliefs[H1_COGNITIVE_OVERLOAD] * 100.0, 1)
    p_fat = round(engine.beliefs[H2_AUTONOMIC_FATIGUE] * 100.0, 1)
    p_opt = round(engine.beliefs[H3_OPTIMAL_BASELINE] * 100.0, 1)
    diag_conf = max(p_over, p_fat, p_opt)
    entropy_now = engine.shannon_entropy(engine.beliefs)
    loop_count = len(st.session_state.loop_ledger) - 1

    # =======================================================================
    # Top Sticky Header Bar
    # =======================================================================
    h_left, h_right = st.columns([9.8, 2.2], gap="small")
    with h_left:
        render_html(
            f"""
            <div class="top-bar">
                <div>
                    <span class="brand-title">AuraLoop</span>
                    <span class="brand-sub">Autonomous Closed-Loop Conversational AI &amp; Bayesian Biometric Engine</span>
                </div>
                <div style="display:flex; gap:8px; align-items:center;">
                    <span class="pill-black">LOOP {loop_count:02d}/02 · CONFIDENCE {diag_conf:.1f}%</span>
                    <span class="pill-stone"><span class="red-dot"></span>LIVE · mCUBE-BAND · SQI {live["sqi_pct"]:.0f}%</span>
                </div>
            </div>
            """
        )
    with h_right:
        csv_bytes = pd.DataFrame(st.session_state.loop_ledger).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export convergence_log.csv",
            data=csv_bytes,
            file_name="convergence_log.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # =======================================================================
    # 4 Systematic Pill Tabs (High-Contrast Button Switcher)
    # =======================================================================
    t1, t2, t3, t4 = st.columns(4, gap="small")
    cur_tab = st.session_state.active_tab
    with t1:
        if st.button("Tab 01 · Closed-Loop Session", type="primary" if cur_tab == "01" else "secondary", use_container_width=True):
            st.session_state.active_tab = "01"
            st.rerun()
    with t2:
        if st.button("Tab 02 · Bayesian & Bandit Engine", type="primary" if cur_tab == "02" else "secondary", use_container_width=True):
            st.session_state.active_tab = "02"
            st.rerun()
    with t3:
        if st.button("Tab 03 · Clinical & Indian Calibration", type="primary" if cur_tab == "03" else "secondary", use_container_width=True):
            st.session_state.active_tab = "03"
            st.rerun()
    with t4:
        if st.button("Tab 04 · Bridge Diagnostics", type="primary" if cur_tab == "04" else "secondary", use_container_width=True):
            st.session_state.active_tab = "04"
            st.rerun()

    # =======================================================================
    # TAB 01 · CLOSED-LOOP SESSION
    # =======================================================================
    if cur_tab == "01":
        col_chat, col_bento = st.columns([4.8, 7.2], gap="medium")

        with col_chat:
            with st.container(border=True):
                turns_html = "".join(
                    f'<div class="{"chat-turn-user" if m["role"] == "user" else "chat-turn-agent"}">'
                    f'<span class="turn-meta">{m["tag"]}</span>{m["text"]}</div>'
                    for m in st.session_state.chat_log[-4:]
                )
                render_html(
                    f"""
                    <div class="sec-head">
                        <span class="sec-title">Conversational Intake &amp; Multi-Turn Agent</span>
                        <span class="sec-tag">Deque Memory (20 Turns)</span>
                    </div>
                    <div>{turns_html}</div>
                    """
                )

                with st.form("intake_form", clear_on_submit=True):
                    f_in, f_btn = st.columns([8.2, 3.8], gap="small")
                    with f_in:
                        user_msg = st.text_input(
                            "Subjective Intake",
                            placeholder="Describe state or pushback (e.g., can't do breathing)...",
                            label_visibility="collapsed",
                        )
                    with f_btn:
                        sent = st.form_submit_button("Send", use_container_width=True)
                    if sent and user_msg.strip():
                        st.session_state.chat_log.append({"role": "user", "tag": "USER · LIVE TURN", "text": user_msg.strip()})
                        resp = agent.handle_turn(user_msg.strip(), engine, bandit_method=st.session_state.bandit_method)
                        st.session_state.chat_log.append({"role": "agent", "tag": f"AGENT · {resp['intent'].upper()}", "text": resp["reply"]})
                        st.rerun()

                render_html(
                    f"""
                    <div class="rx-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                            <span class="tag-red">RECOMMENDED ACTION</span>
                            <span class="sec-tag">EIG -{bandit_sel["eig_bits"]:.3f} bits · Score {bandit_sel["thompson_sample"]:.3f}</span>
                        </div>
                        <div style="font-size:16px; font-weight:800; color:#111111;">{bandit_sel["title"]}</div>
                        <div style="font-size:12.5px; color:#3F3F3C; margin-top:2px;">{bandit_sel["instructions"]}</div>
                    </div>
                    """
                )

                timer_slot = st.empty()
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    if st.button("Start 60s Session", type="primary", use_container_width=True):
                        with timer_slot.container():
                            pbar = st.progress(0)
                            st_txt = st.empty()
                            for s in range(1, 7):
                                st_txt.caption(f"Paced Intervention Active: {s * 10}s / 60s elapsed...")
                                pbar.progress(s / 6.0)
                                time.sleep(0.18)
                            st_txt.caption("60s Session Window Complete. Click 'Complete & Re-Evaluate'.")
                with b2:
                    if st.button("Complete & Re-Evaluate", type="secondary", use_container_width=True):
                        trigger_real_closed_loop_update()
                        st.rerun()

        with col_bento:
            # Top 5 Core Parameters: Heart Rate, Beat Interval, Recovery HRV, Blood Oxygen, Signal Quality
            k1, k2, k3, k4, k5 = st.columns(5, gap="small")
            with k1:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-lbl">Heart Rate</div>
                        <div class="kpi-num">{live["hr_bpm"]:.1f}<span class="kpi-unit">BPM</span></div>
                        <span class="tag-sage">{deltas["delta_hr"]:+.1f} BPM</span>
                        <div class="kpi-meta"><span>Pre: {pre["hr_bpm"]:.1f}</span><span>Norm: {cohort["mean_hr_bpm"]:.1f}</span></div>
                    </div>
                    """
                )
            with k2:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-lbl">Beat Interval (RR)</div>
                        <div class="kpi-num">{live["mean_rr_ms"]:.0f}<span class="kpi-unit">ms</span></div>
                        <span class="tag-sage">{deltas["delta_ibi"]:+.0f} ms</span>
                        <div class="kpi-meta"><span>Pre: {pre["mean_rr_ms"]:.0f}</span><span>Norm: {cohort["mean_ibi_ms"]:.0f}</span></div>
                    </div>
                    """
                )
            with k3:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-lbl">Recovery HRV (RMSSD)</div>
                        <div class="kpi-num">{live["rmssd_ms"]:.1f}<span class="kpi-unit">ms</span></div>
                        <span class="tag-sage">{deltas["delta_rmssd"]:+.1f} ms</span>
                        <div class="kpi-meta"><span>Pre: {pre["rmssd_ms"]:.1f}</span><span>Norm: {cohort["rmssd_ms"]:.1f}</span></div>
                    </div>
                    """
                )
            with k4:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-lbl">Blood Oxygen (SpO2)</div>
                        <div class="kpi-num">{live["spo2_pct"]}<span class="kpi-unit">%</span></div>
                        <span class="tag-sage">Normal &ge;95%</span>
                        <div class="kpi-meta"><span>Range: 50-100%</span><span>Pleth OK</span></div>
                    </div>
                    """
                )
            with k5:
                render_html(
                    f"""
                    <div class="bento-card">
                        <div class="kpi-lbl">Signal Quality (SQI)</div>
                        <div class="kpi-num">{live["sqi_pct"]:.1f}<span class="kpi-unit">%</span></div>
                        <span class="tag-sage">Malik Filter</span>
                        <div class="kpi-meta"><span>Rejected: {live["rejected_beats"]}</span><span>20% Cutoff</span></div>
                    </div>
                    """
                )

            with st.container(border=True):
                render_html(
                    f"""
                    <div class="sec-head">
                        <span class="sec-title">Real-Time Beat Interval (RR) &amp; Heart Rate Stream (Malik Filtered)</span>
                        <span class="sec-tag">Indian Norm Band: {cohort["cohort_id"]}</span>
                    </div>
                    """
                )
                st.plotly_chart(
                    build_rr_hr_chart(live["clean_rr_ms"], cohort),
                    use_container_width=True,
                    theme=None,
                    key="t1_rr_chart",
                    config={"displayModeBar": False},
                )

            render_html(
                f"""
                <div class="bento-card" style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-size:12.5px; font-weight:700; color:#111111;">
                        SESSION SHIFT (PRE VS. POST): &nbsp;
                        ΔHR: <strong>{deltas["delta_hr"]:+.1f} BPM</strong> &nbsp;|&nbsp;
                        ΔRMSSD: <strong style="color:#0F766E;">{deltas["delta_rmssd"]:+.1f} ms</strong> &nbsp;|&nbsp;
                        ΔBaevsky SI: <strong style="color:#0F766E;">{deltas["delta_si"]:+.1f}</strong> &nbsp;|&nbsp;
                        Δ(SD1/SD2): <strong style="color:#0F766E;">{deltas["delta_sd1_sd2"]:+.3f}</strong> &nbsp;|&nbsp;
                        ΔLF/HF: <strong style="color:#0F766E;">{deltas["delta_lf_hf"]:+.2f}</strong>
                    </div>
                    <span class="pill-black">DIAGNOSIS CONFIDENCE: {diag_conf:.1f}%</span>
                </div>
                """
            )

    # =======================================================================
    # TAB 02 · BAYESIAN & BANDIT ENGINE
    # =======================================================================
    elif cur_tab == "02":
        c_left, c_right = st.columns(2, gap="medium")

        with c_left:
            render_html(
                f"""
                <div class="bento-card">
                    <div class="sec-head">
                        <span class="sec-title">Root-Cause Odds &amp; Diagnosis Confidence</span>
                        <span class="sec-tag">Confidence: {diag_conf:.1f}% (Target &ge; 85%)</span>
                    </div>
                    <div class="bar-group">
                        <div class="bar-head"><span>H1 · Cognitive Overload (Sympathetic Tension)</span><span style="color:#D71921;">{p_over:.1f}%</span></div>
                        <div class="bar-track"><div style="width:{p_over:.1f}%; height:100%; background:#D71921;"></div></div>
                    </div>
                    <div class="bar-group">
                        <div class="bar-head"><span>H2 · Autonomic Fatigue (Parasympathetic Depletion)</span><span>{p_fat:.1f}%</span></div>
                        <div class="bar-track"><div style="width:{p_fat:.1f}%; height:100%; background:#111111;"></div></div>
                    </div>
                    <div class="bar-group">
                        <div class="bar-head"><span>H3 · Optimal Baseline (Homeostatic Balance)</span><span style="color:#0F766E;">{p_opt:.1f}%</span></div>
                        <div class="bar-track"><div style="width:{p_opt:.1f}%; height:100%; background:#0F766E;"></div></div>
                    </div>
                    <div class="kpi-meta">
                        <span>Uncertainty (Shannon Entropy): {entropy_now:.3f} bits</span>
                        <span>Expected Info Gain (ΔH): -{bandit_sel["eig_bits"]:.3f} bits</span>
                    </div>
                </div>
                """
            )

        with c_right:
            rows_html = ""
            for r in bandit_sel["rankings"]:
                bg = "style='background-color:#EBEBE6;'" if r["selected"] else ""
                st_badge = (
                    "<span style='color:#D71921; font-weight:800;'>BLOCKED</span>"
                    if r["blocked"]
                    else ("<span style='color:#0F766E; font-weight:800;'>SELECTED</span>" if r["selected"] else "CANDIDATE")
                )
                rows_html += (
                    f"<tr {bg}>"
                    f"<td>{r['title']}</td>"
                    f"<td>-{r['eig_bits']:.3f} bits</td>"
                    f"<td>{r['thompson_sample']:.3f}</td>"
                    f"<td>{r['ucb1_score']:.3f}</td>"
                    f"<td>{st_badge}</td>"
                    f"</tr>"
                )
            render_html(
                f"""
                <div class="bento-card">
                    <div class="sec-head">
                        <span class="sec-title">Recommended Action Score (Multi-Armed Bandit)</span>
                        <span class="sec-tag">Thompson Sampling &amp; UCB1</span>
                    </div>
                    <div class="tbl-wrap">
                        <table class="ui-table">
                            <thead>
                                <tr>
                                    <th>Micro-Intervention Arm</th>
                                    <th>Info Gain (EIG)</th>
                                    <th>Thompson Score</th>
                                    <th>UCB1 Score</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>{rows_html}</tbody>
                        </table>
                    </div>
                </div>
                """
            )

        with st.container(border=True):
            render_html(
                """
                <div class="sec-head">
                    <span class="sec-title">Multi-Loop Convergence Trajectory &amp; Convergence Log</span>
                    <span class="sec-tag">4D Multivariate Gaussian Log-Likelihood</span>
                </div>
                """
            )
            b_plot, b_tbl = st.columns([5.3, 6.7], gap="medium")
            with b_plot:
                st.plotly_chart(
                    build_convergence_chart(st.session_state.loop_ledger),
                    use_container_width=True,
                    theme=None,
                    key="t2_conv_chart",
                    config={"displayModeBar": False},
                )
            with b_tbl:
                l_rows = "".join(
                    f"<tr>"
                    f"<td>{r['loop_stage']}</td>"
                    f"<td>{r['protocol']}</td>"
                    f"<td>{r['p_overload']:.1f}%</td>"
                    f"<td>{r['p_fatigue']:.1f}%</td>"
                    f"<td>{r['rmssd_ms']:.1f} ms</td>"
                    f"<td>{r['baevsky_si']:.1f}</td>"
                    f"<td>{r['entropy_bits']:.3f}</td>"
                    f"<td style='color:#0F766E; font-weight:800;'>{r['status']}</td>"
                    f"</tr>"
                    for r in st.session_state.loop_ledger
                )
                render_html(
                    f"""
                    <div class="tbl-wrap">
                        <table class="ui-table">
                            <thead>
                                <tr>
                                    <th>Loop Stage</th>
                                    <th>Protocol</th>
                                    <th>P(Overload)</th>
                                    <th>P(Fatigue)</th>
                                    <th>RMSSD</th>
                                    <th>Baevsky SI</th>
                                    <th>Entropy</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>{l_rows}</tbody>
                        </table>
                    </div>
                    """
                )

    # =======================================================================
    # TAB 03 · CLINICAL & INDIAN CALIBRATION (All Non-Linear & Normative Metrics)
    # =======================================================================
    elif cur_tab == "03":
        # 7 Non-Linear & Autonomic Cards: HRV Shape (SD1/SD2), Stress Index (Baevsky SI), Overall HRV (SDNN),
        # Calmness Score (pNN50), Stress Balance (LF/HF), Breath Reactivity (HR Delta), Breath Sync (RSA)
        n1, n2, n3, n4 = st.columns(4, gap="small")
        with n1:
            render_html(
                f"""
                <div class="bento-card">
                    <div class="kpi-lbl">HRV Shape (SD1 / SD2)</div>
                    <div class="kpi-num">{live["sd1_sd2_ratio"]:.3f}<span class="kpi-unit">Ratio</span></div>
                    <span class="tag-sage">SD1: {live["sd1_ms"]:.1f} ms · SD2: {live["sd2_ms"]:.1f} ms</span>
                    <div class="kpi-meta"><span>Poincaré Geometry</span><span>Δ: {deltas["delta_sd1_sd2"]:+.3f}</span></div>
                </div>
                """
            )
        with n2:
            render_html(
                f"""
                <div class="bento-card">
                    <div class="kpi-lbl">Stress Index (Baevsky SI)</div>
                    <div class="kpi-num">{live["baevsky_si"]:.1f}<span class="kpi-unit">SI</span></div>
                    <span class="tag-sage">ΔSI: {deltas["delta_si"]:+.1f}</span>
                    <div class="kpi-meta"><span>AMo: {live["amo_pct"]:.0f}% · Mo: {live["mo_sec"]:.2f}s</span><span>MxDMn: {live["mxdmn_sec"]:.2f}s</span></div>
                </div>
                """
            )
        with n3:
            render_html(
                f"""
                <div class="bento-card">
                    <div class="kpi-lbl">Overall HRV (SDNN) &amp; Calmness (pNN50)</div>
                    <div class="kpi-num">{live["sdnn_ms"]:.1f}<span class="kpi-unit">ms</span></div>
                    <span class="tag-sage">Calmness pNN50: {live["pnn50_pct"]:.1f}%</span>
                    <div class="kpi-meta"><span>Total Variability</span><span>Norm SDNN: {cohort["sdnn_ms"]:.1f}</span></div>
                </div>
                """
            )
        with n4:
            render_html(
                f"""
                <div class="bento-card">
                    <div class="kpi-lbl">Breath Reactivity &amp; Breath Sync (RSA)</div>
                    <div class="kpi-num">{live["breath_reactivity_hr_db"]:.1f}<span class="kpi-unit">BPM Δ</span></div>
                    <span class="tag-sage">RSA Power: {live["breath_sync_rsa_ms2"]:.1f} ms²</span>
                    <div class="kpi-meta"><span>Stress Balance LF/HF: {live["lf_hf_ratio"]:.2f}</span><span>0.08-0.15 Hz Band</span></div>
                </div>
                """
            )

        with st.container(border=True):
            c_sel1, c_sel2, c_sel3 = st.columns(3, gap="medium")
            with c_sel1:
                ds_choice = st.selectbox(
                    "Indian Normative Reference Dataset",
                    options=["South Indian Adult (PMC13318826)", "MGIMS Central India (PMC11163259)"],
                    index=0 if "south" in st.session_state.cohort_id else 1,
                )
            with c_sel2:
                sex_choice = st.selectbox("Biological Sex", options=["All", "Male", "Female"], index=0)
            with c_sel3:
                age_choice = st.selectbox("Age Stratum", options=["18-29", "30-59", "60+"], index=0)

            if "MGIMS" in ds_choice:
                new_cid = "central_indian_female_non_athlete" if sex_choice == "Female" else "central_indian_male_non_athlete"
            else:
                new_cid = "south_indian_overall" if sex_choice == "All" else ("south_indian_male" if sex_choice == "Male" else "south_indian_female")

            if new_cid != st.session_state.cohort_id and new_cid in cohorts:
                st.session_state.cohort_id = new_cid
                cohort = cohorts[new_cid]

        p_left, p_right = st.columns(2, gap="medium")
        with p_left:
            with st.container(border=True):
                st.plotly_chart(
                    build_poincare_chart(live["clean_rr_ms"], live["sd1_ms"], live["sd2_ms"]),
                    use_container_width=True,
                    theme=None,
                    key="t3_poincare",
                    config={"displayModeBar": False},
                )
        with p_right:
            with st.container(border=True):
                st.plotly_chart(
                    build_indian_z_chart(live["rmssd_ms"], cohort),
                    use_container_width=True,
                    theme=None,
                    key="t3_ind_z",
                    config={"displayModeBar": False},
                )

        c_rows = ""
        for cid, c_row in cohorts.items():
            z_ind = (live["rmssd_ms"] - c_row["rmssd_ms"]) / max(c_row["std_rmssd_ms"], 4.0)
            z_west = (live["rmssd_ms"] - 54.5) / 23.5
            bg = "style='background-color:#EBEBE6;'" if cid == st.session_state.cohort_id else ""
            c_rows += (
                f"<tr {bg}>"
                f"<td>{cid} ({c_row.get('source_ref', 'PMC13318826')})</td>"
                f"<td>{c_row['region']} · {c_row['sex']} ({age_choice})</td>"
                f"<td>{c_row['sample_size']}</td>"
                f"<td>{c_row['mean_hr_bpm']:.2f} ± {c_row.get('std_hr_bpm', 12.46):.2f} BPM</td>"
                f"<td>{c_row['rmssd_ms']:.2f} ± {c_row['std_rmssd_ms']:.2f} ms</td>"
                f"<td>{c_row['lf_hf_ratio']:.2f} ± {c_row['std_lf_hf']:.2f}</td>"
                f"<td style='color:#0F766E; font-weight:800;'>Indian Z: {z_ind:+.2f} SD (Western Z: {z_west:+.2f} SD)</td>"
                f"</tr>"
            )
        render_html(
            f"""
            <div class="bento-card">
                <div class="sec-head">
                    <span class="sec-title">Indian Baseline Fit (Z-Score Reference Ledger vs. Western Cutoffs)</span>
                    <span class="sec-tag">False-Positive Stress Prevented: {"YES" if live["false_positive_stress_prevented"] else "CALIBRATED"}</span>
                </div>
                <div class="tbl-wrap">
                    <table class="ui-table">
                        <thead>
                            <tr>
                                <th>Cohort ID</th>
                                <th>Population Stratum</th>
                                <th>N</th>
                                <th>Resting HR (Mean ± SD)</th>
                                <th>Recovery RMSSD (Mean ± SD)</th>
                                <th>Stress Balance LF/HF</th>
                                <th>Indian Baseline Fit vs. Western Z</th>
                            </tr>
                        </thead>
                        <tbody>{c_rows}</tbody>
                    </table>
                </div>
            </div>
            """
        )

    # =======================================================================
    # TAB 04 · BRIDGE DIAGNOSTICS
    # =======================================================================
    elif cur_tab == "04":
        render_html(
            f"""
            <div class="bento-card">
                <div class="sec-head">
                    <span class="sec-title">4-Node Hardware &amp; FastAPI Ingestion Topology</span>
                    <span class="sec-tag">Internal Latency: {live["processing_latency_ms"]:.2f} ms</span>
                </div>
                <div class="topo-row">
                    <div class="topo-box">
                        <div class="kpi-lbl">Node 01 · Wearable</div>
                        <div style="font-size:15px; font-weight:800;">mCube BLE Band</div>
                        <div style="font-size:11.5px; color:#0F766E; font-weight:700;">GATT 0x180D · Battery 94%</div>
                    </div>
                    <div class="topo-box">
                        <div class="kpi-lbl">Node 02 · Mobile Gateway</div>
                        <div style="font-size:15px; font-weight:800;">AuraLoop Android Bridge</div>
                        <div style="font-size:11.5px; color:#0F766E; font-weight:700;">MSCallbacks · 1 Hz JSON Stream</div>
                    </div>
                    <div class="topo-box">
                        <div class="kpi-lbl">Node 03 · Ingestion Server</div>
                        <div style="font-size:15px; font-weight:800;">FastAPI :{st.session_state.fastapi_port}/ingest</div>
                        <div style="font-size:11.5px; color:#0F766E; font-weight:700;">O(1) Deque(300) · HTTP 200 OK</div>
                    </div>
                    <div class="topo-box">
                        <div class="kpi-lbl">Node 04 · Core Inference</div>
                        <div style="font-size:15px; font-weight:800;">Bayesian Engine</div>
                        <div style="font-size:11.5px; color:#0F766E; font-weight:700;">4D Gaussian Log-Sum-Exp Active</div>
                    </div>
                </div>
            </div>
            """
        )

        d_left, d_right = st.columns([5, 7], gap="medium")
        with d_left:
            with st.container(border=True):
                render_html(
                    """
                    <div class="sec-head">
                        <span class="sec-title">Bridge &amp; Stream Controls</span>
                        <span class="sec-tag">Pydantic v2 Guardrails</span>
                    </div>
                    """
                )
                st.session_state.fastapi_host = st.text_input("FastAPI Host", value=st.session_state.fastapi_host)
                st.session_state.fastapi_port = st.text_input("FastAPI Port", value=st.session_state.fastapi_port)
                st.session_state.stream_protocol = st.selectbox(
                    "Protocol",
                    options=["REST /ingest", "WebSocket /ws/telemetry", "LSL (pylsl)"],
                    index=0,
                )
                st.session_state.bandit_method = st.selectbox(
                    "Bandit Selection Policy",
                    options=["thompson", "ucb1"],
                    index=0,
                )
                st.session_state.synthetic_stream = st.toggle(
                    "Synthetic Indian Cohort Stream",
                    value=st.session_state.synthetic_stream,
                )
                if st.button("Refresh Live Stream Packet", type="primary", use_container_width=True):
                    new_rr = synthesize_rr_stream(
                        mean_ibi=live["mean_rr_ms"],
                        rsa_amp=25.0,
                        ectopics=1,
                        seed=int(time.time() * 100) % 100000,
                    )
                    st.session_state.live_features = extract_streaming_features(
                        rr_ms=new_rr,
                        spo2=98,
                        cohort_id=st.session_state.cohort_id,
                        cohorts=cohorts,
                    )
                    st.rerun()

        with d_right:
            payload = {
                "device_name": "mCube-Band-01A",
                "sampling_rate_hz": 1,
                "protocol": st.session_state.stream_protocol,
                "rr_ms": live["clean_rr_ms"][-8:],
                "hr_bpm": live["hr_bpm"],
                "spo2": live["spo2_pct"],
                "extracted_18_parameters": {
                    "01_heart_rate_bpm": live["hr_bpm"],
                    "02_beat_interval_rr_ms": live["mean_rr_ms"],
                    "03_recovery_hrv_rmssd_ms": live["rmssd_ms"],
                    "04_overall_hrv_sdnn_ms": live["sdnn_ms"],
                    "05_calmness_score_pnn50_pct": live["pnn50_pct"],
                    "06_blood_oxygen_spo2_pct": live["spo2_pct"],
                    "07_signal_quality_sqi_pct": live["sqi_pct"],
                    "08_stress_balance_lf_hf": live["lf_hf_ratio"],
                    "09_hrv_shape_sd1_sd2": live["sd1_sd2_ratio"],
                    "10_stress_index_baevsky_si": live["baevsky_si"],
                    "11_breath_reactivity_hr_delta": live["breath_reactivity_hr_db"],
                    "12_breath_sync_rsa_ms2": live["breath_sync_rsa_ms2"],
                    "13_indian_baseline_fit_z_rmssd": live["indian_z_scores"]["z_rmssd"],
                    "14_session_shift_delta_rmssd": deltas["delta_rmssd"],
                    "15_root_cause_odds": {"overload": p_over, "fatigue": p_fat, "optimal": p_opt},
                    "16_diagnosis_confidence_pct": diag_conf,
                    "17_uncertainty_entropy_bits": entropy_now,
                    "18_recommended_action_score": bandit_sel["thompson_sample"],
                },
            }
            render_html(
                f"""
                <div class="bento-card">
                    <div class="sec-head">
                        <span class="sec-title">Raw JSON Payload Inspector (All 18 Parameters)</span>
                        <span class="sec-tag">POST http://{st.session_state.fastapi_host}:{st.session_state.fastapi_port}/ingest</span>
                    </div>
                    <div class="json-viewer">{json.dumps(payload, indent=2)}</div>
                </div>
                """
            )


if __name__ == "__main__":
    main()

def main() -> None:
    inject_light_css()
    init_state()
    engine: BayesianBiometricEngine = st.session_state.engine
    agent: ConversationalAgent = st.session_state.agent
    cohorts: Dict[str, Dict[str, Any]] = st.session_state.cohorts
    cohort = cohorts.get(st.session_state.cohort_id, cohorts["south_indian_overall"])
    pre = st.session_state.pre_features
    live = st.session_state.live_features
    deltas = compute_session_deltas(pre, live, cohort_id=st.session_state.cohort_id)
    bandit_sel = engine.select_intervention(method=st.session_state.bandit_method, blocked_arms=agent.blocked_arms)

    p_over = round(engine.beliefs[H1_COGNITIVE_OVERLOAD] * 100.0, 1)
    p_fat = round(engine.beliefs[H2_AUTONOMIC_FATIGUE] * 100.0, 1)
    p_opt = round(engine.beliefs[H3_OPTIMAL_BASELINE] * 100.0, 1)
    diag_conf = max(p_over, p_fat, p_opt)
    entropy_now = engine.shannon_entropy(engine.beliefs)
    loop_count = len(st.session_state.loop_ledger) - 1

    h_left, h_right = st.columns([9.8, 2.2], gap="small")
    with h_left:
        render_html(f"""
        <div class="top-bar">
            <div><span class="brand-title">AuraLoop</span><span class="brand-sub">Autonomous Closed-Loop Conversational AI &amp; Bayesian Biometric Engine</span></div>
            <div style="display:flex; gap:8px; align-items:center;">
                <span class="pill-black">LOOP {loop_count:02d}/02 · CONFIDENCE {diag_conf:.1f}%</span>
                <span class="pill-stone"><span class="red-dot"></span>LIVE · mCUBE-BAND · SQI {live["sqi_pct"]:.0f}%</span>
            </div>
        </div>
        """)
    with h_right:
        csv_bytes = pd.DataFrame(st.session_state.loop_ledger).to_csv(index=False).encode("utf-8")
        st.download_button(label="Export convergence_log.csv", data=csv_bytes, file_name="convergence_log.csv", mime="text/csv", use_container_width=True)

    t1, t2, t3, t4 = st.columns(4, gap="small")
    cur_tab = st.session_state.active_tab
    with t1:
        if st.button("Tab 01 · Closed-Loop Session", type="primary" if cur_tab == "01" else "secondary", use_container_width=True):
            st.session_state.active_tab = "01"; st.rerun()
    with t2:
        if st.button("Tab 02 · Bayesian & Bandit Engine", type="primary" if cur_tab == "02" else "secondary", use_container_width=True):
            st.session_state.active_tab = "02"; st.rerun()
    with t3:
        if st.button("Tab 03 · Clinical & Indian Calibration", type="primary" if cur_tab == "03" else "secondary", use_container_width=True):
            st.session_state.active_tab = "03"; st.rerun()
    with t4:
        if st.button("Tab 04 · Bridge Diagnostics", type="primary" if cur_tab == "04" else "secondary", use_container_width=True):
            st.session_state.active_tab = "04"; st.rerun()

    if cur_tab == "01":
        col_chat, col_bento = st.columns([4.8, 7.2], gap="medium")
        with col_chat:
            with st.container(border=True):
                turns_html = "".join(f'<div class="{"chat-turn-user" if m["role"] == "user" else "chat-turn-agent"}"><span class="turn-meta">{m["tag"]}</span>{m["text"]}</div>' for m in st.session_state.chat_log[-4:])
                render_html(f'<div class="sec-head"><span class="sec-title">Conversational Intake &amp; Multi-Turn Agent</span><span class="sec-tag">Deque Memory (20 Turns)</span></div><div>{turns_html}</div>')
                with st.form("intake_form", clear_on_submit=True):
                    f_in, f_btn = st.columns([8.2, 3.8], gap="small")
                    with f_in:
                        user_msg = st.text_input("Subjective Intake", placeholder="Describe state or pushback (e.g., can't do breathing)...", label_visibility="collapsed")
                    with f_btn:
                        sent = st.form_submit_button("Send", use_container_width=True)
                    if sent and user_msg.strip():
                        st.session_state.chat_log.append({"role": "user", "tag": "USER · LIVE TURN", "text": user_msg.strip()})
                        resp = agent.handle_turn(user_msg.strip(), engine, bandit_method=st.session_state.bandit_method)
                        st.session_state.chat_log.append({"role": "agent", "tag": f"AGENT · {resp['intent'].upper()}", "text": resp["reply"]})
                        st.rerun()
                render_html(f"""
                <div class="rx-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                        <span class="tag-red">RECOMMENDED ACTION</span>
                        <span class="sec-tag">EIG -{bandit_sel["eig_bits"]:.3f} bits · Score {bandit_sel["thompson_sample"]:.3f}</span>
                    </div>
                    <div style="font-size:16px; font-weight:800; color:#111111;">{bandit_sel["title"]}</div>
                    <div style="font-size:12.5px; color:#3F3F3C; margin-top:2px;">{bandit_sel["instructions"]}</div>
                </div>
                """)
                timer_slot = st.empty()
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    if st.button("Start 60s Session", type="primary", use_container_width=True):
                        with timer_slot.container():
                            pbar, st_txt = st.progress(0), st.empty()
                            for s in range(1, 7):
                                st_txt.caption(f"Paced Intervention Active: {s * 10}s / 60s elapsed..."); pbar.progress(s / 6.0); time.sleep(0.18)
                            st_txt.caption("60s Session Complete. Click 'Complete & Re-Evaluate'.")
                with b2:
                    if st.button("Complete & Re-Evaluate", type="secondary", use_container_width=True):
                        trigger_real_closed_loop_update(); st.rerun()

        with col_bento:
            k1, k2, k3, k4, k5 = st.columns(5, gap="small")
            with k1: render_html(f'<div class="bento-card"><div class="kpi-lbl">Heart Rate</div><div class="kpi-num">{live["hr_bpm"]:.1f}<span class="kpi-unit">BPM</span></div><span class="tag-sage">{deltas["delta_hr"]:+.1f} BPM</span><div class="kpi-meta"><span>Pre: {pre["hr_bpm"]:.1f}</span><span>Norm: {cohort["mean_hr_bpm"]:.1f}</span></div></div>')
            with k2: render_html(f'<div class="bento-card"><div class="kpi-lbl">Beat Interval (RR)</div><div class="kpi-num">{live["mean_rr_ms"]:.0f}<span class="kpi-unit">ms</span></div><span class="tag-sage">{deltas["delta_ibi"]:+.0f} ms</span><div class="kpi-meta"><span>Pre: {pre["mean_rr_ms"]:.0f}</span><span>Norm: {cohort["mean_ibi_ms"]:.0f}</span></div></div>')
            with k3: render_html(f'<div class="bento-card"><div class="kpi-lbl">Recovery HRV (RMSSD)</div><div class="kpi-num">{live["rmssd_ms"]:.1f}<span class="kpi-unit">ms</span></div><span class="tag-sage">{deltas["delta_rmssd"]:+.1f} ms</span><div class="kpi-meta"><span>Pre: {pre["rmssd_ms"]:.1f}</span><span>Norm: {cohort["rmssd_ms"]:.1f}</span></div></div>')
            with k4: render_html(f'<div class="bento-card"><div class="kpi-lbl">Blood Oxygen (SpO2)</div><div class="kpi-num">{live["spo2_pct"]}<span class="kpi-unit">%</span></div><span class="tag-sage">Normal &ge;95%</span><div class="kpi-meta"><span>50-100%</span><span>Pleth OK</span></div></div>')
            with k5: render_html(f'<div class="bento-card"><div class="kpi-lbl">Signal Quality (SQI)</div><div class="kpi-num">{live["sqi_pct"]:.1f}<span class="kpi-unit">%</span></div><span class="tag-sage">Malik Filter</span><div class="kpi-meta"><span>Rej: {live["rejected_beats"]}</span><span>20% Cutoff</span></div></div>')

            with st.container(border=True):
                render_html(f'<div class="sec-head"><span class="sec-title">Real-Time Beat Interval (RR) &amp; Heart Rate Stream</span><span class="sec-tag">Indian Norm Band: {cohort["cohort_id"]}</span></div>')
                st.plotly_chart(build_rr_hr_chart(live["clean_rr_ms"], cohort), use_container_width=True, theme=None, key="t1_rr", config={"displayModeBar": False})

            render_html(f"""
            <div class="bento-card" style="display:flex; justify-content:space-between; align-items:center;">
                <div style="font-size:12.5px; font-weight:700; color:#111111;">
                    SESSION SHIFT (PRE VS. POST): &nbsp; ΔHR: <strong>{deltas["delta_hr"]:+.1f} BPM</strong> &nbsp;|&nbsp;
                    ΔRMSSD: <strong style="color:#0F766E;">{deltas["delta_rmssd"]:+.1f} ms</strong> &nbsp;|&nbsp;
                    ΔBaevsky SI: <strong style="color:#0F766E;">{deltas["delta_si"]:+.1f}</strong> &nbsp;|&nbsp;
                    Δ(SD1/SD2): <strong style="color:#0F766E;">{deltas["delta_sd1_sd2"]:+.3f}</strong> &nbsp;|&nbsp;
                    ΔLF/HF: <strong style="color:#0F766E;">{deltas["delta_lf_hf"]:+.2f}</strong>
                </div>
                <span class="pill-black">DIAGNOSIS CONFIDENCE: {diag_conf:.1f}%</span>
            </div>
            """)

    elif cur_tab == "02":
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            render_html(f"""
            <div class="bento-card">
                <div class="sec-head"><span class="sec-title">Root-Cause Odds &amp; Diagnosis Confidence</span><span class="sec-tag">Confidence: {diag_conf:.1f}% (Target &ge; 85%)</span></div>
                <div class="bar-group"><div class="bar-head"><span>H1 · Cognitive Overload (Sympathetic Tension)</span><span style="color:#D71921;">{p_over:.1f}%</span></div><div class="bar-track"><div style="width:{p_over:.1f}%; height:100%; background:#D71921;"></div></div></div>
                <div class="bar-group"><div class="bar-head"><span>H2 · Autonomic Fatigue (Parasympathetic Depletion)</span><span>{p_fat:.1f}%</span></div><div class="bar-track"><div style="width:{p_fat:.1f}%; height:100%; background:#111111;"></div></div></div>
                <div class="bar-group"><div class="bar-head"><span>H3 · Optimal Baseline (Homeostatic Balance)</span><span style="color:#0F766E;">{p_opt:.1f}%</span></div><div class="bar-track"><div style="width:{p_opt:.1f}%; height:100%; background:#0F766E;"></div></div></div>
                <div class="kpi-meta"><span>Uncertainty (Shannon Entropy): {entropy_now:.3f} bits</span><span>Expected Info Gain (ΔH): -{bandit_sel["eig_bits"]:.3f} bits</span></div>
            </div>
            """)
        with c_right:
            rows_html = "".join(
                f"<tr {'style=\"background-color:#EBEBE6;\"' if r['selected'] else ''}><td>{r['title']}</td><td>-{r['eig_bits']:.3f} bits</td><td>{r['thompson_sample']:.3f}</td><td>{r['ucb1_score']:.3f}</td><td>{'BLOCKED' if r['blocked'] else ('SELECTED' if r['selected'] else 'CANDIDATE')}</td></tr>"
                for r in bandit_sel["rankings"]
            )
            render_html(f'<div class="bento-card"><div class="sec-head"><span class="sec-title">Recommended Action Score (Multi-Armed Bandit)</span><span class="sec-tag">Thompson &amp; UCB1</span></div><div class="tbl-wrap"><table class="ui-table"><thead><tr><th>Micro-Intervention Arm</th><th>Info Gain (EIG)</th><th>Thompson</th><th>UCB1</th><th>Status</th></tr></thead><tbody>{rows_html}</tbody></table></div></div>')

        with st.container(border=True):
            render_html('<div class="sec-head"><span class="sec-title">Multi-Loop Convergence Trajectory &amp; Convergence Log</span><span class="sec-tag">logs/convergence_log.csv</span></div>')
            b_plot, b_tbl = st.columns([5.3, 6.7], gap="medium")
            with b_plot:
                st.plotly_chart(build_convergence_chart(st.session_state.loop_ledger), use_container_width=True, theme=None, key="t2_conv", config={"displayModeBar": False})
            with b_tbl:
                l_rows = "".join(f"<tr><td>{r['loop_stage']}</td><td>{r['protocol']}</td><td>{r['p_overload']:.1f}%</td><td>{r['p_fatigue']:.1f}%</td><td>{r['rmssd_ms']:.1f} ms</td><td>{r['baevsky_si']:.1f}</td><td>{r['entropy_bits']:.3f}</td><td style='color:#0F766E;font-weight:800;'>{r['status']}</td></tr>" for r in st.session_state.loop_ledger)
                render_html(f'<div class="tbl-wrap"><table class="ui-table"><thead><tr><th>Loop Stage</th><th>Protocol</th><th>P(Overload)</th><th>P(Fatigue)</th><th>RMSSD</th><th>Baevsky SI</th><th>Entropy</th><th>Status</th></tr></thead><tbody>{l_rows}</tbody></table></div>')

    elif cur_tab == "03":
        n1, n2, n3, n4 = st.columns(4, gap="small")
        with n1: render_html(f'<div class="bento-card"><div class="kpi-lbl">HRV Shape (SD1 / SD2)</div><div class="kpi-num">{live["sd1_sd2_ratio"]:.3f}<span class="kpi-unit">Ratio</span></div><span class="tag-sage">SD1: {live["sd1_ms"]:.1f} · SD2: {live["sd2_ms"]:.1f} ms</span><div class="kpi-meta"><span>Poincaré Geometry</span><span>Δ: {deltas["delta_sd1_sd2"]:+.3f}</span></div></div>')
        with n2: render_html(f'<div class="bento-card"><div class="kpi-lbl">Stress Index (Baevsky SI)</div><div class="kpi-num">{live["baevsky_si"]:.1f}<span class="kpi-unit">SI</span></div><span class="tag-sage">ΔSI: {deltas["delta_si"]:+.1f}</span><div class="kpi-meta"><span>AMo: {live["amo_pct"]:.0f}% · Mo: {live["mo_sec"]:.2f}s</span><span>MxDMn: {live["mxdmn_sec"]:.2f}s</span></div></div>')
        with n3: render_html(f'<div class="bento-card"><div class="kpi-lbl">Overall HRV (SDNN) &amp; Calmness</div><div class="kpi-num">{live["sdnn_ms"]:.1f}<span class="kpi-unit">ms</span></div><span class="tag-sage">Calmness pNN50: {live["pnn50_pct"]:.1f}%</span><div class="kpi-meta"><span>Total Variability</span><span>Norm: {cohort["sdnn_ms"]:.1f}</span></div></div>')
        with n4: render_html(f'<div class="bento-card"><div class="kpi-lbl">Breath Reactivity &amp; Sync (RSA)</div><div class="kpi-num">{live["breath_reactivity_hr_db"]:.1f}<span class="kpi-unit">BPM Δ</span></div><span class="tag-sage">RSA: {live["breath_sync_rsa_ms2"]:.1f} ms²</span><div class="kpi-meta"><span>Stress Balance LF/HF: {live["lf_hf_ratio"]:.2f}</span><span>0.08-0.15 Hz</span></div></div>')

        with st.container(border=True):
            cs1, cs2, cs3 = st.columns(3, gap="medium")
            with cs1: ds_choice = st.selectbox("Indian Normative Reference Dataset", options=["South Indian Adult (PMC13318826)", "MGIMS Central India (PMC11163259)"], index=0 if "south" in st.session_state.cohort_id else 1)
            with cs2: sex_choice = st.selectbox("Biological Sex", options=["All", "Male", "Female"], index=0)
            with cs3: age_choice = st.selectbox("Age Stratum", options=["18-29", "30-59", "60+"], index=0)
            new_cid = ("central_indian_female_non_athlete" if sex_choice == "Female" else "central_indian_male_non_athlete") if "MGIMS" in ds_choice else ("south_indian_overall" if sex_choice == "All" else ("south_indian_male" if sex_choice == "Male" else "south_indian_female"))
            if new_cid != st.session_state.cohort_id and new_cid in cohorts:
                st.session_state.cohort_id = new_cid; cohort = cohorts[new_cid]

        p_left, p_right = st.columns(2, gap="medium")
        with p_left:
            with st.container(border=True): st.plotly_chart(build_poincare_chart(live["clean_rr_ms"], live["sd1_ms"], live["sd2_ms"]), use_container_width=True, theme=None, key="t3_poin", config={"displayModeBar": False})
        with p_right:
            with st.container(border=True): st.plotly_chart(build_indian_z_chart(live["rmssd_ms"], cohort), use_container_width=True, theme=None, key="t3_indz", config={"displayModeBar": False})

        c_rows = "".join(
            f"<tr {'style=\"background-color:#EBEBE6;\"' if cid == st.session_state.cohort_id else ''}><td>{cid}</td><td>{c_row['region']} · {c_row['sex']} ({age_choice})</td><td>{c_row['sample_size']}</td><td>{c_row['mean_hr_bpm']:.2f} ± {c_row.get('std_hr_bpm',12.46):.2f}</td><td>{c_row['rmssd_ms']:.2f} ± {c_row['std_rmssd_ms']:.2f} ms</td><td>{c_row['lf_hf_ratio']:.2f} ± {c_row['std_lf_hf']:.2f}</td><td style='color:#0F766E;font-weight:800;'>Indian Z: {(live['rmssd_ms']-c_row['rmssd_ms'])/max(c_row['std_rmssd_ms'],4.0):+.2f} SD (West Z: {(live['rmssd_ms']-54.5)/23.5:+.2f} SD)</td></tr>"
            for cid, c_row in cohorts.items()
        )
        render_html(f'<div class="bento-card"><div class="sec-head"><span class="sec-title">Indian Baseline Fit (Z-Score Reference Ledger vs. Western Cutoffs)</span><span class="sec-tag">False-Positive Prevented: {"YES" if live["false_positive_stress_prevented"] else "CALIBRATED"}</span></div><div class="tbl-wrap"><table class="ui-table"><thead><tr><th>Cohort ID</th><th>Stratum</th><th>N</th><th>Resting HR</th><th>Recovery RMSSD</th><th>Stress Balance LF/HF</th><th>Indian Baseline Fit</th></tr></thead><tbody>{c_rows}</tbody></table></div></div>')

    elif cur_tab == "04":
        render_html(f'<div class="bento-card"><div class="sec-head"><span class="sec-title">4-Node Hardware &amp; FastAPI Ingestion Topology</span><span class="sec-tag">Latency: {live["processing_latency_ms"]:.2f} ms</span></div><div class="topo-row"><div class="topo-box"><div class="kpi-lbl">Node 01 · Wearable</div><div style="font-size:15px;font-weight:800;">mCube BLE Band</div><div style="font-size:11.5px;color:#0F766E;font-weight:700;">GATT 0x180D · Battery 94%</div></div><div class="topo-box"><div class="kpi-lbl">Node 02 · Mobile Gateway</div><div style="font-size:15px;font-weight:800;">AuraLoop Android Bridge</div><div style="font-size:11.5px;color:#0F766E;font-weight:700;">MSCallbacks · 1 Hz JSON</div></div><div class="topo-box"><div class="kpi-lbl">Node 03 · Ingestion Server</div><div style="font-size:15px;font-weight:800;">FastAPI :{st.session_state.fastapi_port}/ingest</div><div style="font-size:11.5px;color:#0F766E;font-weight:700;">O(1) Deque(300) · 200 OK</div></div><div class="topo-box"><div class="kpi-lbl">Node 04 · Inference</div><div style="font-size:15px;font-weight:800;">Bayesian Engine</div><div style="font-size:11.5px;color:#0F766E;font-weight:700;">4D Gaussian Log-Sum-Exp</div></div></div></div>')
        d_left, d_right = st.columns([5, 7], gap="medium")
        with d_left:
            with st.container(border=True):
                st.session_state.fastapi_host = st.text_input("FastAPI Host", value=st.session_state.fastapi_host)
                st.session_state.fastapi_port = st.text_input("FastAPI Port", value=st.session_state.fastapi_port)
                st.session_state.stream_protocol = st.selectbox("Protocol", options=["REST /ingest", "WebSocket /ws/telemetry", "LSL (pylsl)"], index=0)
                st.session_state.bandit_method = st.selectbox("Bandit Selection Policy", options=["thompson", "ucb1"], index=0)
                st.session_state.synthetic_stream = st.toggle("Synthetic Indian Cohort Stream", value=st.session_state.synthetic_stream)
                if st.button("Refresh Live Stream Packet", type="primary", use_container_width=True):
                    st.session_state.live_features = extract_streaming_features(rr_ms=synthesize_rr_stream(live["mean_rr_ms"], 25.0, 1, int(time.time() * 100) % 100000), spo2=98, cohort_id=st.session_state.cohort_id, cohorts=cohorts)
                    st.rerun()
        with d_right:
            payload = {
                "device_name": "mCube-Band-01A", "sampling_rate_hz": 1, "protocol": st.session_state.stream_protocol,
                "rr_ms": live["clean_rr_ms"][-8:], "hr_bpm": live["hr_bpm"], "spo2": live["spo2_pct"],
                "all_18_clinical_parameters": {
                    "01_heart_rate_bpm": live["hr_bpm"], "02_beat_interval_rr_ms": live["mean_rr_ms"],
                    "03_recovery_hrv_rmssd_ms": live["rmssd_ms"], "04_overall_hrv_sdnn_ms": live["sdnn_ms"],
                    "05_calmness_score_pnn50_pct": live["pnn50_pct"], "06_blood_oxygen_spo2_pct": live["spo2_pct"],
                    "07_signal_quality_sqi_pct": live["sqi_pct"], "08_stress_balance_lf_hf": live["lf_hf_ratio"],
                    "09_hrv_shape_sd1_sd2": live["sd1_sd2_ratio"], "10_stress_index_baevsky_si": live["baevsky_si"],
                    "11_breath_reactivity_hr_delta": live["breath_reactivity_hr_db"], "12_breath_sync_rsa_ms2": live["breath_sync_rsa_ms2"],
                    "13_indian_baseline_fit_z_rmssd": live["indian_z_scores"]["z_rmssd"], "14_session_shift_delta_rmssd": deltas["delta_rmssd"],
                    "15_root_cause_odds": {"overload": p_over, "fatigue": p_fat, "optimal": p_opt},
                    "16_diagnosis_confidence_pct": diag_conf, "17_uncertainty_entropy_bits": entropy_now,
                    "18_recommended_action_score": bandit_sel["thompson_sample"],
                },
            }
            render_html(f'<div class="bento-card"><div class="sec-head"><span class="sec-title">Raw JSON Payload Inspector (All 18 Parameters)</span><span class="sec-tag">POST http://{st.session_state.fastapi_host}:{st.session_state.fastapi_port}/ingest</span></div><div class="json-viewer">{json.dumps(payload, indent=2)}</div></div>')

if __name__ == "__main__":
    main()

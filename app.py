"""
app.py — AuraLoop 3-Column Light-Themed Dashboard Strictly Locked to the 14 Parameters.
Compatible with Python 3.10 / 3.11 / 3.12+.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent import ConversationalAgent
from bayes_engine import (
    H1_ACUTE_SYMPATHETIC_STRESS,
    H2_AUTONOMIC_FATIGUE_DEPLETION,
    H3_REGULATED_BASELINE,
    BayesianBiometricEngine,
)
from extractor import PARAMETER_14_KEYS
from stream_ingest import MultiProtocolStreamHub


st.set_page_config(
    page_title="AuraLoop · 14-Parameter Bayesian Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(raw_html: str) -> None:
    """Strip leading whitespace per line so Markdown never creates dark <pre><code> blocks."""
    flushed = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(flushed, unsafe_allow_html=True)


def inject_css() -> None:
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

        html, body, [class*="css"], div, span, p, h1, h2, h3, h4,
        button, input, select, textarea, label, table, th, td, pre, code {
            font-family: 'Bricolage Grotesque', -apple-system, sans-serif !important;
            font-variant-numeric: tabular-nums !important;
        }

        .stApp {
            background-color: var(--canvas) !important;
            color: var(--ink) !important;
        }

        header[data-testid="stHeader"] {
            display: none !important;
        }

        .block-container {
            padding: 0.7rem 1.6rem 2.0rem 1.6rem !important;
            max-width: 1880px !important;
        }

        div[data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            background: transparent !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--card) !important;
            border: 1.5px solid var(--ink) !important;
            border-radius: 16px !important;
            padding: 15px 17px !important;
            box-shadow: none !important;
        }

        .top-bar {
            background: var(--card);
            border: 1.5px solid var(--ink);
            border-radius: 16px;
            padding: 11px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }

        .brand-title {
            font-size: 24px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ink);
        }

        .brand-sub {
            font-size: 12.5px;
            font-weight: 600;
            color: var(--ink-sec);
            margin-left: 12px;
        }

        .pill-black {
            background: var(--ink);
            color: #FFFFFF !important;
            padding: 4px 13px;
            border-radius: 9999px;
            font-size: 11.5px;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }

        .pill-stone {
            background: var(--stone);
            color: var(--ink) !important;
            border: 1px solid var(--ink);
            padding: 4px 13px;
            border-radius: 9999px;
            font-size: 11.5px;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }

        .red-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--red);
            display: inline-block;
        }

        .param-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 10px 13px;
            margin-bottom: 8px;
        }

        .sec-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1.5px solid var(--ink);
            padding-bottom: 7px;
            margin-bottom: 10px;
        }

        .sec-title {
            font-size: 12.5px;
            font-weight: 800;
            text-transform: uppercase;
            color: var(--ink);
        }

        .sec-tag {
            font-size: 10.5px;
            font-weight: 700;
            color: var(--ink);
            background: var(--stone);
            border: 1px solid var(--ink);
            padding: 2px 8px;
            border-radius: 9999px;
        }

        .p-idx {
            font-size: 10px;
            font-weight: 800;
            color: var(--ink-sec);
            text-transform: uppercase;
        }

        .p-val {
            font-size: 23px;
            font-weight: 800;
            color: var(--ink);
            line-height: 1.1;
            margin: 2px 0;
        }

        .p-unit {
            font-size: 11px;
            font-weight: 600;
            color: var(--ink-sec);
            margin-left: 3px;
        }

        .p-sub {
            font-size: 10.5px;
            font-weight: 600;
            color: var(--ink-sec);
            display: flex;
            justify-content: space-between;
            border-top: 1px solid var(--border);
            padding-top: 4px;
            margin-top: 4px;
        }

        .chat-user {
            background: var(--stone);
            border: 1px solid var(--ink);
            border-radius: 12px 12px 3px 12px;
            padding: 8px 12px;
            margin-bottom: 7px;
            font-size: 12px;
            color: var(--ink);
        }

        .chat-agent {
            background: var(--card);
            border: 1px solid var(--border);
            border-left: 3.5px solid var(--ink);
            border-radius: 3px 12px 12px 12px;
            padding: 8px 12px;
            margin-bottom: 7px;
            font-size: 12px;
            color: var(--ink);
        }

        .turn-lbl {
            font-size: 9.5px;
            font-weight: 800;
            color: var(--ink-sec);
            text-transform: uppercase;
            display: block;
            margin-bottom: 2px;
        }

        .rx-box {
            background: var(--stone);
            border: 1.5px solid var(--ink);
            border-radius: 12px;
            padding: 10px 12px;
            margin: 8px 0;
        }

        .bar-wrap {
            margin-bottom: 10px;
        }

        .bar-top {
            display: flex;
            justify-content: space-between;
            font-size: 12px;
            font-weight: 700;
            color: var(--ink);
            margin-bottom: 3px;
        }

        .bar-track {
            width: 100%;
            height: 10px;
            background: var(--stone);
            border: 1px solid var(--ink);
            border-radius: 9999px;
            overflow: hidden;
        }

        .tbl-frame {
            border: 1.5px solid var(--ink);
            border-radius: 10px;
            overflow: hidden;
            background: var(--card);
        }

        table.c-table {
            width: 100%;
            border-collapse: collapse;
            background: var(--card);
        }

        table.c-table th {
            text-align: left;
            font-size: 10px;
            font-weight: 800;
            text-transform: uppercase;
            color: var(--ink);
            background: var(--stone);
            padding: 7px 9px;
            border-bottom: 1.5px solid var(--ink);
        }

        table.c-table td {
            padding: 7px 9px;
            border-bottom: 1px solid var(--border);
            font-size: 11.5px;
            font-weight: 600;
            color: var(--ink);
        }

        div.stButton > button,
        div.stDownloadButton > button,
        div.stFormSubmitButton > button {
            background-color: var(--ink) !important;
            color: #FFFFFF !important;
            border: 1.5px solid var(--ink) !important;
            border-radius: 9999px !important;
            padding: 0.42rem 0.95rem !important;
            font-size: 12px !important;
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
            background-color: var(--card) !important;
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
            font-size: 12.5px !important;
            font-weight: 600 !important;
        }

        .json-box {
            background: var(--stone);
            border: 1.5px solid var(--ink);
            border-radius: 10px;
            padding: 12px;
            font-size: 11.5px;
            font-weight: 600;
            color: var(--ink);
            white-space: pre-wrap;
            line-height: 1.45;
        }
        </style>
        """
    )


def init_app_state() -> None:
    if "view_mode" not in st.session_state:
        st.session_state.view_mode = "01"
    if "bandit_policy" not in st.session_state:
        st.session_state.bandit_policy = "thompson"
    if "hub" not in st.session_state:
        st.session_state.hub = MultiProtocolStreamHub(auto_start_daemons=False)
    if "engine" not in st.session_state:
        eng = BayesianBiometricEngine(convergence_threshold=0.85)
        eng.set_priors_from_subjective(8.2, 3.0, hr_deviation_bpm=10.2, hr_stability_pct=88.4)
        p1 = st.session_state.hub.simulate_state_window("recovery", 5.4, 6.2, 95.0, 7.8)
        eng.update_beliefs(p1, intervention_id="visual_decompression_60s")
        p2 = st.session_state.hub.simulate_state_window("recovery", 2.8, 8.5, 98.0, 9.1)
        eng.update_beliefs(p2, intervention_id="paced_breathing_478_60s")
        st.session_state.engine = eng
        st.session_state.params_14 = p2
    if "agent" not in st.session_state:
        ag = ConversationalAgent()
        ag.blocked_arms = ["guided_muscular_rest_60s"]
        st.session_state.agent = ag
    if "chat_feed" not in st.session_state:
        st.session_state.chat_feed = [
            {
                "role": "user",
                "tag": "TURN 01 · INTAKE",
                "text": "Feeling acute chest tightness and racing heart before our presentation (Stress 8/10, Relaxation 3/10).",
            },
            {
                "role": "agent",
                "tag": "TURN 02 · PRIOR MAP",
                "text": "Mapped intake to Bayesian priors: Acute Sympathetic Stress 64.2%, Autonomic Fatigue 24.8%, Regulated Baseline 11.0%. Prescribed Loop 1: Visual Decompression (60s).",
            },
            {
                "role": "user",
                "tag": "TURN 03 · PUSHBACK",
                "text": "Skip muscular rest, give me a paced breathing protocol instead.",
            },
            {
                "role": "agent",
                "tag": "TURN 04 · LOOP 2 CONVERGENCE",
                "text": "Pivoted to Paced Breathing 4-7-8 (60s). Response Magnitude reached +10.8 BPM with 11.0s Response Latency and -8.4 BPM/min HR Recovery Trend. Converged on Acute Sympathetic Stress at 88.6% (H = 0.542 bits).",
            },
        ]
    if "loop_history" not in st.session_state:
        st.session_state.loop_history = [
            {
                "stage": "Loop 0 (Intake Prior)",
                "arm": "Subjective Intake",
                "p_stress": 64.2,
                "p_fatigue": 24.8,
                "p_base": 11.0,
                "hr": 86.4,
                "dev": +12.2,
                "mag": 0.0,
                "lat": 60.0,
                "entropy": 1.264,
                "status": "PRIOR SET",
            },
            {
                "stage": "Loop 1 (Post-Session 1)",
                "arm": "Visual Decompression (60s)",
                "p_stress": 76.4,
                "p_fatigue": 16.2,
                "p_base": 7.4,
                "hr": 80.2,
                "dev": +6.0,
                "mag": +6.2,
                "lat": 18.0,
                "entropy": 0.992,
                "status": "REVISED",
            },
            {
                "stage": "Loop 2 (Post-Session 2)",
                "arm": "Paced Breathing 4-7-8 (60s)",
                "p_stress": 88.6,
                "p_fatigue": 7.8,
                "p_base": 3.6,
                "hr": 75.6,
                "dev": +1.4,
                "mag": +10.8,
                "lat": 11.0,
                "entropy": 0.542,
                "status": "CONVERGED (>=85%)",
            },
        ]


FONT_SPEC = dict(family="Bricolage Grotesque, sans-serif", size=12, color="#111111")
TOOLTIP_SPEC = dict(bgcolor="#FFFFFF", bordercolor="#111111", font=FONT_SPEC)


def build_hr_trajectory_chart(p14: Dict[str, Any]) -> go.Figure:
    trace = np.asarray(p14["hr_trace_60s"], dtype=float)
    t_sec = np.arange(len(trace), dtype=float)
    base_hr = float(p14["baseline_hr_bpm"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([t_sec, t_sec[::-1]]),
            y=np.concatenate(
                [
                    np.full_like(t_sec, base_hr + 2.5),
                    np.full_like(t_sec, base_hr - 2.5)[::-1],
                ]
            ),
            fill="toself",
            fillcolor="rgba(15,118,110,0.12)",
            line=dict(color="rgba(15,118,110,0.4)", width=1, dash="dot"),
            name=f"Baseline HR Band ({base_hr:.1f} ± 2.5 BPM)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=trace,
            mode="lines+markers",
            name="Current Heart Rate (BPM)",
            line=dict(color="#111111", width=2.5, shape="spline"),
            marker=dict(size=4.5, color="#111111"),
        )
    )
    fig.add_hline(
        y=base_hr,
        line_width=1.5,
        line_dash="dash",
        line_color="#0F766E",
        annotation_text=f"Baseline HR: {base_hr:.1f} BPM",
        annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#0F766E"),
    )
    fig.update_layout(
        height=270,
        margin=dict(l=10, r=10, t=26, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F5F5F2",
        font=FONT_SPEC,
        hoverlabel=TOOLTIP_SPEC,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=FONT_SPEC),
        xaxis=dict(
            title=dict(text="Active Sliding Window (60 Seconds)", font=FONT_SPEC),
            gridcolor="#DCDCD6",
            linecolor="#111111",
            tickfont=FONT_SPEC,
        ),
        yaxis=dict(
            title=dict(text="Heart Rate (BPM)", font=FONT_SPEC),
            gridcolor="#DCDCD6",
            linecolor="#111111",
            tickfont=FONT_SPEC,
        ),
    )
    return fig


def build_convergence_chart(history: List[Dict[str, Any]]) -> go.Figure:
    stages = [r["stage"] for r in history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stages,
            y=[r["p_stress"] for r in history],
            mode="lines+markers",
            name="Acute Sympathetic Stress",
            line=dict(color="#D71921", width=2.8),
            marker=dict(size=8, color="#D71921"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stages,
            y=[r["p_fatigue"] for r in history],
            mode="lines+markers",
            name="Autonomic Fatigue / Depletion",
            line=dict(color="#111111", width=2.3),
            marker=dict(size=7, color="#111111"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stages,
            y=[r["p_base"] for r in history],
            mode="lines+markers",
            name="Regulated Baseline",
            line=dict(color="#0F766E", width=2.0, dash="dot"),
            marker=dict(size=7, color="#0F766E"),
        )
    )
    fig.add_hline(
        y=85.0,
        line_width=1.5,
        line_dash="dash",
        line_color="#0F766E",
        annotation_text="Convergence >= 85%",
        annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#0F766E"),
    )
    fig.update_layout(
        height=250,
        margin=dict(l=10, r=10, t=26, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F5F5F2",
        font=FONT_SPEC,
        hoverlabel=TOOLTIP_SPEC,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=FONT_SPEC),
        xaxis=dict(
            title=dict(text="Closed-Loop Iteration", font=FONT_SPEC),
            gridcolor="#DCDCD6",
            linecolor="#111111",
            tickfont=FONT_SPEC,
        ),
        yaxis=dict(
            title=dict(text="Posterior Probability (%)", font=FONT_SPEC),
            range=[0, 102],
            gridcolor="#DCDCD6",
            linecolor="#111111",
            tickfont=FONT_SPEC,
        ),
    )
    return fig


def main() -> None:
    inject_css()
    init_app_state()

    hub: MultiProtocolStreamHub = st.session_state.hub
    engine: BayesianBiometricEngine = st.session_state.engine
    agent: ConversationalAgent = st.session_state.agent
    p14: Dict[str, Any] = st.session_state.params_14
    bandit_sel = engine.select_intervention(method=st.session_state.bandit_policy, blocked_arms=agent.blocked_arms)

    p_stress = round(engine.beliefs[H1_ACUTE_SYMPATHETIC_STRESS] * 100.0, 1)
    p_fatigue = round(engine.beliefs[H2_AUTONOMIC_FATIGUE_DEPLETION] * 100.0, 1)
    p_base = round(engine.beliefs[H3_REGULATED_BASELINE] * 100.0, 1)
    top_conf = max(p_stress, p_fatigue, p_base)
    entropy_now = engine.shannon_entropy(engine.beliefs)
    loop_count = len(st.session_state.loop_history) - 1

    # Top Utility Masthead
    h1, h2 = st.columns([9.8, 2.2], gap="small")
    with h1:
        render_html(
            f"""
            <div class="top-bar">
                <div>
                    <span class="brand-title">AuraLoop</span>
                    <span class="brand-sub">14-Parameter Closed-Loop Conversational AI &amp; Bayesian Biometric Engine</span>
                </div>
                <div style="display:flex;gap:8px;align-items:center;">
                    <span class="pill-black">LOOP {loop_count:02d}/02 · CONFIDENCE {top_conf:.1f}%</span>
                    <span class="pill-stone"><span class="red-dot"></span>STREAM: {hub.active_protocol} · SQI {p14["signal_quality_pct"]:.0f}%</span>
                </div>
            </div>
            """
        )
    with h2:
        csv_bytes = pd.DataFrame(st.session_state.loop_history).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export convergence_log.csv",
            data=csv_bytes,
            file_name="convergence_log.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 4-Button High-Contrast Mode Switcher
    n1, n2, n3, n4 = st.columns(4, gap="small")
    vm = st.session_state.view_mode
    with n1:
        if st.button(
            "01 · 3-Column Closed-Loop Console (14 Params)",
            type="primary" if vm == "01" else "secondary",
            use_container_width=True,
        ):
            st.session_state.view_mode = "01"
            st.rerun()
    with n2:
        if st.button(
            "02 · Bayesian & Bandit Decision Engine",
            type="primary" if vm == "02" else "secondary",
            use_container_width=True,
        ):
            st.session_state.view_mode = "02"
            st.rerun()
    with n3:
        if st.button(
            "03 · 14-Parameter Calibration & Quality Ledger",
            type="primary" if vm == "03" else "secondary",
            use_container_width=True,
        ):
            st.session_state.view_mode = "03"
            st.rerun()
    with n4:
        if st.button(
            "04 · Multi-Protocol Bridge (REST / WS / TCP / LSL)",
            type="primary" if vm == "04" else "secondary",
            use_container_width=True,
        ):
            st.session_state.view_mode = "04"
            st.rerun()

    # ===================================================================
    # VIEW 01: 3-COLUMN CLOSED-LOOP CONSOLE (ALL 14 LOCKED PARAMETERS)
    # ===================================================================
    if vm == "01":
        col_a, col_b, col_c = st.columns([3.6, 5.0, 3.4], gap="small")

        # COLUMN 1: Conversational AI & Intake
        with col_a:
            with st.container(border=True):
                chat_parts: List[str] = []
                for m in st.session_state.chat_feed[-4:]:
                    cls_name = "chat-user" if m["role"] == "user" else "chat-agent"
                    chat_parts.append(
                        f'<div class="{cls_name}"><span class="turn-lbl">{m["tag"]}</span>{m["text"]}</div>'
                    )
                chat_html = "".join(chat_parts)
                render_html(
                    f"""
                    <div class="sec-head">
                        <span class="sec-title">Col 01 · Conversational AI &amp; Intake</span>
                        <span class="sec-tag">Deque(20)</span>
                    </div>
                    <div>{chat_html}</div>
                    """
                )

                s_in1, s_in2 = st.columns(2, gap="small")
                with s_in1:
                    sub_stress = st.slider(
                        "09 · Subjective Stress (1-10)",
                        1.0,
                        10.0,
                        float(p14["subjective_stress_rating"]),
                        0.5,
                    )
                with s_in2:
                    sub_relax = st.slider(
                        "10 · Subjective Relaxation (1-10)",
                        1.0,
                        10.0,
                        float(p14["subjective_relaxation_rating"]),
                        0.5,
                    )

                with st.form("chat_form", clear_on_submit=True):
                    c_in, c_btn = st.columns([8.0, 4.0], gap="small")
                    with c_in:
                        u_msg = st.text_input(
                            "Message",
                            placeholder="Report state or pushback (e.g., skip breathing)...",
                            label_visibility="collapsed",
                        )
                    with c_btn:
                        sent = st.form_submit_button("Send", use_container_width=True)
                    if sent and u_msg.strip():
                        st.session_state.chat_feed.append(
                            {"role": "user", "tag": "USER · LIVE", "text": u_msg.strip()}
                        )
                        out = agent.handle_turn(
                            u_msg.strip(),
                            engine,
                            subjective_stress_rating=sub_stress,
                            subjective_relaxation_rating=sub_relax,
                            hr_deviation_bpm=p14["hr_deviation_bpm"],
                            hr_stability_pct=p14["hr_stability_pct"],
                        )
                        st.session_state.chat_feed.append(
                            {"role": "agent", "tag": f"AGENT · {out['intent'].upper()}", "text": out["reply"]}
                        )
                        st.rerun()

                render_html(
                    f"""
                    <div class="rx-box">
                        <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                            <span style="background:#D71921;color:#FFF;padding:2px 8px;border-radius:9999px;font-size:10px;font-weight:800;">PRESCRIBED ARM</span>
                            <span class="sec-tag">EIG -{bandit_sel["eig_bits"]:.3f} bits</span>
                        </div>
                        <div style="font-size:15px;font-weight:800;">{bandit_sel["title"]}</div>
                        <div style="font-size:12px;color:#3F3F3C;">{bandit_sel["instructions"]}</div>
                    </div>
                    """
                )

                b_run1, b_run2 = st.columns(2, gap="small")
                with b_run1:
                    if st.button("Start 60s Session", type="primary", use_container_width=True):
                        hub.pre_session_hr = p14["current_hr_bpm"]
                with b_run2:
                    if st.button("Complete & Update Bayes", type="secondary", use_container_width=True):
                        new_p14 = hub.simulate_state_window(
                            "recovery",
                            subjective_stress=max(sub_stress - 2.2, 1.5),
                            subjective_relax=min(sub_relax + 2.4, 9.5),
                            adherence_pct=98.0,
                            perceived_eff=9.0,
                        )
                        upd = engine.update_beliefs(new_p14, intervention_id=bandit_sel["intervention_id"])
                        summ = agent.summarize_loop_update(upd, engine)
                        st.session_state.params_14 = new_p14
                        st.session_state.chat_feed.append(
                            {"role": "agent", "tag": f"LOOP {upd['iteration']} UPDATE", "text": summ["reply"]}
                        )
                        st.session_state.loop_history.append(
                            {
                                "stage": f"Loop {upd['iteration']} (Post-Session {upd['iteration']})",
                                "arm": bandit_sel["title"],
                                "p_stress": round(engine.beliefs[H1_ACUTE_SYMPATHETIC_STRESS] * 100.0, 1),
                                "p_fatigue": round(engine.beliefs[H2_AUTONOMIC_FATIGUE_DEPLETION] * 100.0, 1),
                                "p_base": round(engine.beliefs[H3_REGULATED_BASELINE] * 100.0, 1),
                                "hr": new_p14["current_hr_bpm"],
                                "dev": new_p14["hr_deviation_bpm"],
                                "mag": new_p14["response_magnitude_bpm"],
                                "lat": new_p14["response_latency_sec"],
                                "entropy": upd["entropy_post"],
                                "status": "CONVERGED (>=85%)" if upd["converged"] else "REVISED",
                            }
                        )
                        st.rerun()

        # COLUMN 2: Group A Live Heart Rate & Signal Telemetry (Parameters 01–08)
        with col_b:
            with st.container(border=True):
                render_html(
                    """
                    <div class="sec-head">
                        <span class="sec-title">Col 02 · Group A: Live Heart Rate &amp; Signal Telemetry (Params 01–08)</span>
                        <span class="sec-tag">Savitzky-Golay + Inverse MAD</span>
                    </div>
                    """
                )
                g1, g2, g3, g4 = st.columns(4, gap="small")
                with g1:
                    render_html(
                        f'<div class="param-card"><div class="p-idx">01 · Current HR</div><div class="p-val">{p14["current_hr_bpm"]:.1f}<span class="p-unit">BPM</span></div><div class="p-sub"><span>Live Stream</span><span>35-210 BPM</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">05 · HR Stability</div><div class="p-val">{p14["hr_stability_pct"]:.1f}<span class="p-unit">%</span></div><div class="p-sub"><span>Inverse MAD</span><span>Steady State</span></div></div>'
                    )
                with g2:
                    render_html(
                        f'<div class="param-card"><div class="p-idx">02 · Baseline HR</div><div class="p-val">{p14["baseline_hr_bpm"]:.1f}<span class="p-unit">BPM</span></div><div class="p-sub"><span>Rest Window</span><span>Calibrated</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">06 · HR Recovery Trend</div><div class="p-val">{p14["hr_recovery_trend_bpm_min"]:+.1f}<span class="p-unit">BPM/m</span></div><div class="p-sub"><span>Post-Peak</span><span>Deceleration</span></div></div>'
                    )
                with g3:
                    render_html(
                        f'<div class="param-card"><div class="p-idx">03 · HR Deviation</div><div class="p-val">{p14["hr_deviation_bpm"]:+.1f}<span class="p-unit">BPM</span></div><div class="p-sub"><span>vs Baseline</span><span>Signed Shift</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">07 · Signal Quality</div><div class="p-val">{p14["signal_quality_pct"]:.1f}<span class="p-unit">%</span></div><div class="p-sub"><span>&le;25 BPM/s</span><span>Confidence</span></div></div>'
                    )
                with g4:
                    render_html(
                        f'<div class="param-card"><div class="p-idx">04 · HR Trend / Slope</div><div class="p-val">{p14["hr_trend_slope_bpm_min"]:+.1f}<span class="p-unit">BPM/m</span></div><div class="p-sub"><span>dHR/dt OLS</span><span>60s Window</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">08 · Baseline Quality</div><div class="p-val">{p14["baseline_quality_pct"]:.1f}<span class="p-unit">%</span></div><div class="p-sub"><span>Rest Reliability</span><span>Low Dispersion</span></div></div>'
                    )
                st.plotly_chart(
                    build_hr_trajectory_chart(p14),
                    use_container_width=True,
                    theme=None,
                    key="col2_hr_chart",
                    config={"displayModeBar": False},
                )

        # COLUMN 3: Group B Closed-Loop Intervention Parameters (09–14) & Bayesian Posteriors
        with col_c:
            with st.container(border=True):
                render_html(
                    """
                    <div class="sec-head">
                        <span class="sec-title">Col 03 · Group B: Closed-Loop &amp; Bayes (Params 09–14)</span>
                        <span class="sec-tag">Target &ge; 85%</span>
                    </div>
                    """
                )
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    render_html(
                        f'<div class="param-card"><div class="p-idx">09 · Subj. Stress</div><div class="p-val">{p14["subjective_stress_rating"]:.1f}<span class="p-unit">/ 10</span></div><div class="p-sub"><span>Intake Prior</span><span>User Report</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">11 · Adherence</div><div class="p-val">{p14["intervention_adherence_pct"]:.1f}<span class="p-unit">%</span></div><div class="p-sub"><span>Duration Fidelity</span><span>Protocol OK</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">13 · Response Latency</div><div class="p-val">{p14["response_latency_sec"]:.1f}<span class="p-unit">sec</span></div><div class="p-sub"><span>-2.0 BPM &ge;5s</span><span>Inflection</span></div></div>'
                    )
                with b2:
                    render_html(
                        f'<div class="param-card"><div class="p-idx">10 · Subj. Relaxation</div><div class="p-val">{p14["subjective_relaxation_rating"]:.1f}<span class="p-unit">/ 10</span></div><div class="p-sub"><span>State Score</span><span>Alignment</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">12 · Response Mag.</div><div class="p-val">{p14["response_magnitude_bpm"]:+.1f}<span class="p-unit">BPM</span></div><div class="p-sub"><span>Net Effect Size</span><span>Pre - Post HR</span></div></div>'
                    )
                    render_html(
                        f'<div class="param-card"><div class="p-idx">14 · Perceived Eff.</div><div class="p-val">{p14["perceived_effectiveness_rating"]:.1f}<span class="p-unit">/ 10</span></div><div class="p-sub"><span>Bandit Reward</span><span>Helpfulness</span></div></div>'
                    )
                render_html(
                    f"""
                    <div style="border-top:1.5px solid #111111;padding-top:10px;margin-top:4px;">
                        <div style="font-size:11.5px;font-weight:800;text-transform:uppercase;margin-bottom:8px;">
                            DISCRETE BAYESIAN POSTERIOR BELIEFS (H = {entropy_now:.3f} BITS)
                        </div>
                        <div class="bar-wrap"><div class="bar-top"><span>H1 · Acute Sympathetic Stress</span><span style="color:#D71921;">{p_stress:.1f}%</span></div><div class="bar-track"><div style="width:{p_stress:.1f}%;height:100%;background:#D71921;"></div></div></div>
                        <div class="bar-wrap"><div class="bar-top"><span>H2 · Autonomic Fatigue / Depletion</span><span>{p_fatigue:.1f}%</span></div><div class="bar-track"><div style="width:{p_fatigue:.1f}%;height:100%;background:#111111;"></div></div></div>
                        <div class="bar-wrap"><div class="bar-top"><span>H3 · Regulated Baseline</span><span style="color:#0F766E;">{p_base:.1f}%</span></div><div class="bar-track"><div style="width:{p_base:.1f}%;height:100%;background:#0F766E;"></div></div></div>
                    </div>
                    """
                )

    # ===================================================================
    # VIEW 02: BAYESIAN & BANDIT DECISION ENGINE
    # ===================================================================
    elif vm == "02":
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                brier_last = engine.brier_history[-1] if engine.brier_history else 0.042
                ll_last = engine.logloss_history[-1] if engine.logloss_history else 0.148
                render_html(
                    f"""
                    <div class="sec-head">
                        <span class="sec-title">5D Gaussian Log-Likelihood &amp; Calibration Metrics</span>
                        <span class="sec-tag">Brier: {brier_last:.4f} · Log-Loss: {ll_last:.4f}</span>
                    </div>
                    <div class="bar-wrap"><div class="bar-top"><span>H1 · Acute Sympathetic Stress</span><span style="color:#D71921;">{p_stress:.1f}%</span></div><div class="bar-track"><div style="width:{p_stress:.1f}%;height:100%;background:#D71921;"></div></div></div>
                    <div class="bar-wrap"><div class="bar-top"><span>H2 · Autonomic Fatigue / Depletion</span><span>{p_fatigue:.1f}%</span></div><div class="bar-track"><div style="width:{p_fatigue:.1f}%;height:100%;background:#111111;"></div></div></div>
                    <div class="bar-wrap"><div class="bar-top"><span>H3 · Regulated Baseline</span><span style="color:#0F766E;">{p_base:.1f}%</span></div><div class="bar-track"><div style="width:{p_base:.1f}%;height:100%;background:#0F766E;"></div></div></div>
                    <div class="p-sub"><span>Shannon Entropy: {entropy_now:.3f} bits</span><span>Cumulative ΔH: -{engine.cumulative_entropy_reduction:.3f} bits</span></div>
                    """
                )
        with c2:
            with st.container(border=True):
                row_items: List[str] = []
                for r in bandit_sel["rankings"]:
                    row_style = 'style="background-color:#EBEBE6;"' if r["selected"] else ""
                    status_str = "BLOCKED" if r["blocked"] else ("SELECTED" if r["selected"] else "CANDIDATE")
                    row_items.append(
                        f"<tr {row_style}>"
                        f"<td>{r['title']}</td>"
                        f"<td>-{r['eig_bits']:.3f} bits</td>"
                        f"<td>{r['thompson_sample']:.3f}</td>"
                        f"<td>{r['ucb1_score']:.3f}</td>"
                        f"<td>{status_str}</td>"
                        f"</tr>"
                    )
                rows_html = "".join(row_items)
                render_html(
                    f"""
                    <div class="sec-head">
                        <span class="sec-title">Multi-Armed Bandit (Thompson Sampling &amp; UCB1)</span>
                        <span class="sec-tag">Beta(α, β) Posteriors</span>
                    </div>
                    <div class="tbl-frame">
                        <table class="c-table">
                            <thead>
                                <tr>
                                    <th>Micro-Intervention Arm</th>
                                    <th>Info Gain (EIG)</th>
                                    <th>Thompson</th>
                                    <th>UCB1</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>{rows_html}</tbody>
                        </table>
                    </div>
                    """
                )
        with st.container(border=True):
            p_col, t_col = st.columns([5.3, 6.7], gap="medium")
            with p_col:
                st.plotly_chart(
                    build_convergence_chart(st.session_state.loop_history),
                    use_container_width=True,
                    theme=None,
                    key="v2_conv",
                    config={"displayModeBar": False},
                )
            with t_col:
                l_rows = "".join(
                    f"<tr>"
                    f"<td>{r['stage']}</td>"
                    f"<td>{r['arm']}</td>"
                    f"<td>{r['p_stress']:.1f}%</td>"
                    f"<td>{r['p_fatigue']:.1f}%</td>"
                    f"<td>{r['mag']:+.1f} BPM</td>"
                    f"<td>{r['lat']:.1f}s</td>"
                    f"<td>{r['entropy']:.3f}</td>"
                    f"<td style='color:#0F766E;font-weight:800;'>{r['status']}</td>"
                    f"</tr>"
                    for r in st.session_state.loop_history
                )
                render_html(
                    f"""
                    <div class="tbl-frame">
                        <table class="c-table">
                            <thead>
                                <tr>
                                    <th>Stage</th>
                                    <th>Protocol</th>
                                    <th>P(Stress)</th>
                                    <th>P(Fatigue)</th>
                                    <th>Resp Mag</th>
                                    <th>Latency</th>
                                    <th>Entropy</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>{l_rows}</tbody>
                        </table>
                    </div>
                    """
                )

    # ===================================================================
    # VIEW 03: 14-PARAMETER CALIBRATION & QUALITY LEDGER
    # ===================================================================
    elif vm == "03":
        with st.container(border=True):
            render_html(
                """
                <div class="sec-head">
                    <span class="sec-title">Complete 14-Parameter Locked Audit Ledger (Nothing More, Nothing Less)</span>
                    <span class="sec-tag">100% Spec Compliant</span>
                </div>
                """
            )
            labels_14 = [
                ("01", "Current Heart Rate (BPM)", "Group A · Live Telemetry", f"{p14['current_hr_bpm']:.2f} BPM"),
                ("02", "Baseline Heart Rate", "Group A · Resting Calibration", f"{p14['baseline_hr_bpm']:.2f} BPM"),
                ("03", "HR Deviation", "Group A · Signed Shift vs Baseline", f"{p14['hr_deviation_bpm']:+.2f} BPM"),
                ("04", "HR Trend / Slope", "Group A · Savitzky-Golay OLS dHR/dt", f"{p14['hr_trend_slope_bpm_min']:+.2f} BPM/min"),
                ("05", "HR Stability", "Group A · Inverse MAD Stability Index", f"{p14['hr_stability_pct']:.2f} %"),
                ("06", "HR Recovery Trend", "Group A · Post-Peak Deceleration Rate", f"{p14['hr_recovery_trend_bpm_min']:+.2f} BPM/min"),
                ("07", "Signal Quality / Confidence", "Group A · Spike & Range Validity", f"{p14['signal_quality_pct']:.1f} %"),
                ("08", "Baseline Quality", "Group A · Resting Calibration Reliability", f"{p14['baseline_quality_pct']:.1f} %"),
                ("09", "Subjective Stress Rating", "Group B · User Intake / Check-In (1-10)", f"{p14['subjective_stress_rating']:.1f} / 10"),
                ("10", "Subjective Relaxation / State Rating", "Group B · Pre/Post State Score (1-10)", f"{p14['subjective_relaxation_rating']:.1f} / 10"),
                ("11", "Intervention Adherence", "Group B · Protocol Execution Fidelity", f"{p14['intervention_adherence_pct']:.1f} %"),
                ("12", "Response Magnitude", "Group B · Net Physiological Effect Size", f"{p14['response_magnitude_bpm']:+.2f} BPM"),
                ("13", "Response Latency", "Group B · Seconds to Sustained -2 BPM Drop", f"{p14['response_latency_sec']:.1f} sec"),
                ("14", "Perceived Intervention Effectiveness", "Group B · Post-Session Helpfulness (1-10)", f"{p14['perceived_effectiveness_rating']:.1f} / 10"),
            ]
            p_rows = "".join(
                f"<tr><td>{idx}</td><td>{name}</td><td>{grp}</td><td style='color:#0F766E;font-weight:800;'>{val}</td></tr>"
                for idx, name, grp, val in labels_14
            )
            render_html(
                f"""
                <div class="tbl-frame">
                    <table class="c-table">
                        <thead>
                            <tr>
                                <th>#</th>
                                <th>Locked Parameter Name</th>
                                <th>Category &amp; Mathematical Method</th>
                                <th>Live Computed Value</th>
                            </tr>
                        </thead>
                        <tbody>{p_rows}</tbody>
                    </table>
                </div>
                """
            )

    # ===================================================================
    # VIEW 04: MULTI-PROTOCOL BRIDGE (REST / WS / TCP / LSL)
    # ===================================================================
    elif vm == "04":
        d1, d2 = st.columns([5, 7], gap="medium")
        with d1:
            with st.container(border=True):
                render_html(
                    """
                    <div class="sec-head">
                        <span class="sec-title">Multi-Protocol Stream Hub Controls</span>
                        <span class="sec-tag">REST · WS · TCP :8001 · LSL</span>
                    </div>
                    """
                )
                proto = st.selectbox(
                    "Active Telemetry Protocol",
                    options=["REST /ingest", "WebSocket /ws/telemetry", "TCP JSON Socket (:8001)", "LSL (pylsl)"],
                )
                sim_state = st.selectbox("Synthetic Wristband State", options=["recovery", "stress", "rest"])
                st.session_state.bandit_policy = st.selectbox("Bandit Selector Policy", options=["thompson", "ucb1"])
                if st.button("Simulate 60s Wristband Window", type="primary", use_container_width=True):
                    hub.active_protocol = proto
                    st.session_state.params_14 = hub.simulate_state_window(sim_state)
                    st.rerun()
        with d2:
            with st.container(border=True):
                payload_14 = {k: p14[k] for k in PARAMETER_14_KEYS}
                render_html(
                    f"""
                    <div class="sec-head">
                        <span class="sec-title">Strict 14-Parameter JSON Payload Inspector</span>
                        <span class="sec-tag">{hub.active_protocol}</span>
                    </div>
                    <div class="json-box">{json.dumps(payload_14, indent=2)}</div>
                    """
                )


if __name__ == "__main__":
    main()
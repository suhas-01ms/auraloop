from __future__ import annotations

__doc__ = "AuraLoop Closed-Loop Console"

import json

import time

from datetime import datetime, timezone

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

from wristband_interface import (

    LOCKED_14_KEYS,

    NativeBleWristbandController,

    compute_live_14_parameters,

    get_wristband_controller,

)





st.set_page_config(

    page_title="AuraLoop · Minimalist BLE Wristband & Bayesian Console",

    layout="wide",

    initial_sidebar_state="collapsed",

)





def render_html(raw_html: str) -> None:

    """Strip leading whitespace per line so Markdown never creates dark <pre><code> blocks."""

    flushed = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())

    st.markdown(flushed, unsafe_allow_html=True)





def inject_minimalist_css() -> None:

    render_html(

        """

        <style>

        @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,500;12..96,600;12..96,700;12..96,800&display=swap');



        :root {

            --bg: #F6F6F3;

            --surface: #FFFFFF;

            --subtle: #EFEFEA;

            --border: #E0E0D8;

            --ink: #111111;

            --muted: #52524E;

            --red: #D71921;

            --sage: #0F766E;

        }



        html, body, [class*="css"], div, span, p, h1, h2, h3, h4,

        button, input, select, textarea, label, table, th, td, pre, code {

            font-family: 'Bricolage Grotesque', -apple-system, BlinkMacSystemFont, sans-serif !important;

            font-variant-numeric: tabular-nums !important;

            -webkit-font-smoothing: antialiased;

        }



        .stApp {

            background-color: var(--bg) !important;

            color: var(--ink) !important;

        }



        header[data-testid="stHeader"] {

            display: none !important;

        }



        .block-container {

            padding: 1.2rem 2.2rem 2.5rem 2.2rem !important;

            max-width: 1720px !important;

        }



        div[data-testid="stForm"] {

            border: none !important;

            padding: 0 !important;

            background: transparent !important;

        }



        div[data-testid="stVerticalBlockBorderWrapper"] {

            background-color: var(--surface) !important;

            border: 1px solid var(--border) !important;

            border-radius: 20px !important;

            padding: 20px 22px !important;

            box-shadow: 0 1px 2px rgba(0,0,0,0.02) !important;

        }



        /* Minimalist Top Nav */

        .min-nav {

            background: var(--surface);

            border: 1px solid var(--border);

            border-radius: 20px;

            padding: 14px 24px;

            display: flex;

            align-items: center;

            justify-content: space-between;

            margin-bottom: 16px;

        }



        .min-brand {

            font-size: 22px;

            font-weight: 800;

            letter-spacing: -0.03em;

            color: var(--ink);

        }



        .min-tag {

            font-size: 12px;

            font-weight: 500;

            color: var(--muted);

            margin-left: 12px;

        }



        .badge-live {

            display: inline-flex;

            align-items: center;

            gap: 7px;

            background: var(--ink);

            color: #FFFFFF !important;

            padding: 5px 14px;

            border-radius: 9999px;

            font-size: 11.5px;

            font-weight: 700;

        }



        .badge-soft {

            display: inline-flex;

            align-items: center;

            gap: 7px;

            background: var(--subtle);

            color: var(--ink) !important;

            border: 1px solid var(--border);

            padding: 5px 14px;

            border-radius: 9999px;

            font-size: 11.5px;

            font-weight: 600;

        }



        @keyframes pulseRed {

            0% { opacity: 1; }

            50% { opacity: 0.25; }

            100% { opacity: 1; }

        }



        .dot-live {

            width: 7px;

            height: 7px;

            border-radius: 50%;

            background: var(--red);

            display: inline-block;

            animation: pulseRed 1.5s infinite ease-in-out;

        }



        /* Minimalist Hero KPI Strip */

        .hero-strip {

            display: grid;

            grid-template-columns: repeat(5, 1fr);

            gap: 12px;

            margin-bottom: 16px;

        }



        .hero-card {

            background: var(--surface);

            border: 1px solid var(--border);

            border-radius: 18px;

            padding: 16px 18px;

        }



        .hero-lbl {

            font-size: 11px;

            font-weight: 700;

            text-transform: uppercase;

            letter-spacing: 0.04em;

            color: var(--muted);

        }



        .hero-val {

            font-size: 34px;

            font-weight: 800;

            letter-spacing: -0.03em;

            color: var(--ink);

            line-height: 1.1;

            margin: 4px 0;

        }



        .hero-unit {

            font-size: 13px;

            font-weight: 600;

            color: var(--muted);

            margin-left: 4px;

        }



        .hero-sub {

            font-size: 11.5px;

            font-weight: 600;

            color: var(--muted);

            display: flex;

            justify-content: space-between;

            margin-top: 6px;

            padding-top: 6px;

            border-top: 1px solid var(--subtle);

        }



        /* 14-Parameter Minimalist Grid */

        .param-grid-4 {

            display: grid;

            grid-template-columns: repeat(4, 1fr);

            gap: 10px;

            margin-top: 10px;

        }



        .p-tile {

            background: var(--subtle);

            border-radius: 14px;

            padding: 11px 14px;

        }



        .p-tile-lbl {

            font-size: 10.5px;

            font-weight: 700;

            color: var(--muted);

            text-transform: uppercase;

        }



        .p-tile-val {

            font-size: 19px;

            font-weight: 800;

            color: var(--ink);

            margin-top: 2px;

        }



        /* Clean Tables */

        .min-table-wrap {

            border: 1px solid var(--border);

            border-radius: 14px;

            overflow: hidden;

            background: var(--surface);

        }



        table.min-table {

            width: 100%;

            border-collapse: collapse;

        }



        table.min-table th {

            text-align: left;

            font-size: 10.5px;

            font-weight: 700;

            text-transform: uppercase;

            color: var(--muted);

            background: var(--subtle);

            padding: 10px 14px;

            border-bottom: 1px solid var(--border);

        }



        table.min-table td {

            padding: 10px 14px;

            border-bottom: 1px solid var(--subtle);

            font-size: 12.5px;

            font-weight: 600;

            color: var(--ink);

        }



        /* Buttons */

        div.stButton > button,

        div.stDownloadButton > button,

        div.stFormSubmitButton > button {

            background-color: var(--ink) !important;

            color: #FFFFFF !important;

            border: 1px solid var(--ink) !important;

            border-radius: 9999px !important;

            padding: 0.48rem 1.1rem !important;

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

            background-color: var(--surface) !important;

            color: var(--ink) !important;

            border: 1px solid var(--border) !important;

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



        div[data-testid="stTextInput"] input,

        div[data-baseweb="input"],

        div[data-baseweb="input"] > div,

        div[data-baseweb="base-input"],

        div[data-baseweb="select"] > div {

            background-color: var(--subtle) !important;

            color: #111111 !important;

            -webkit-text-fill-color: #111111 !important;

            border: 1px solid var(--border) !important;

            border-radius: 12px !important;

            font-size: 13px !important;

            font-weight: 600 !important;

        }

        </style>

        """

    )





def init_state() -> None:

    if "active_tab" not in st.session_state:

        st.session_state.active_tab = "monitor"

    if "subj_stress" not in st.session_state:

        st.session_state.subj_stress = 6.5

    if "subj_relax" not in st.session_state:

        st.session_state.subj_relax = 4.5

    if "perceived_eff" not in st.session_state:

        st.session_state.perceived_eff = 8.4

    if "engine" not in st.session_state:

        eng = BayesianBiometricEngine(convergence_threshold=0.85)

        eng.set_priors_from_subjective(6.5, 4.5, hr_deviation_bpm=6.0, hr_stability_pct=91.0)

        st.session_state.engine = eng

    if "agent" not in st.session_state:

        st.session_state.agent = ConversationalAgent()

    if "chat_feed" not in st.session_state:

        st.session_state.chat_feed = [

            {

                "role": "agent",

                "text": "Wristband connected. Live 1 Hz telemetry collection is active. Tell me how you feel or start a 60s guided intervention below.",

            }

        ]

    if "loop_history" not in st.session_state:

        st.session_state.loop_history = []





def build_minimalist_hr_chart(p14: Dict[str, Any]) -> go.Figure:

    trace = np.asarray(p14["hr_trace_60s"], dtype=float)

    t_sec = np.arange(len(trace), dtype=float)

    base_hr = float(p14["baseline_hr_bpm"])

    font_s = dict(family="Bricolage Grotesque, sans-serif", size=11.5, color="#111111")



    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=np.concatenate([t_sec, t_sec[::-1]]),

            y=np.concatenate([np.full_like(t_sec, base_hr + 2.5), np.full_like(t_sec, base_hr - 2.5)[::-1]]),

            fill="toself",

            fillcolor="rgba(15, 118, 110, 0.09)",

            line=dict(color="rgba(15, 118, 110, 0.25)", width=1, dash="dot"),

            name="Resting Baseline Zone",

            hoverinfo="skip",

        )

    )

    fig.add_trace(

        go.Scatter(

            x=t_sec,

            y=trace,

            mode="lines+markers",

            name="Live Heart Rate (BPM)",

            line=dict(color="#111111", width=2.5, shape="spline"),

            marker=dict(size=4, color="#111111"),

        )

    )

    fig.add_hline(

        y=base_hr,

        line_width=1.4,

        line_dash="dash",

        line_color="#0F766E",

        annotation_text=f"Baseline {base_hr:.1f} BPM",

        annotation_font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#0F766E"),

    )

    fig.update_layout(

        height=280,

        margin=dict(l=54, r=16, t=24, b=46),

        paper_bgcolor="#FFFFFF",

        plot_bgcolor="#F6F6F3",

        font=font_s,

        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#111111", font=font_s),

        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=font_s),

        xaxis=dict(title=dict(text="Live Collection Window (60s @ 1 Hz)", font=font_s), gridcolor="#E0E0D8", linecolor="#111111", tickfont=font_s),

        yaxis=dict(title=dict(text="Heart Rate (BPM)", font=font_s), gridcolor="#E0E0D8", linecolor="#111111", tickfont=font_s),

    )

    return fig





# ---------------------------------------------------------------------------

# STAGE 1: Minimalist Connect-First Bluetooth Pairing Dock

# ---------------------------------------------------------------------------

def render_connection_gate(ctrl: NativeBleWristbandController) -> None:

    render_html(

        """

        <div style="max-width:780px;margin:28px auto 18px auto;text-align:center;">

            <div style="display:inline-block;background:#EFEFEA;border:1px solid #E0E0D8;padding:4px 14px;border-radius:9999px;font-size:11.5px;font-weight:700;margin-bottom:12px;">

                STEP 01 · HARDWARE PAIRING GATE

            </div>

            <div style="font-size:36px;font-weight:800;letter-spacing:-0.03em;color:#111111;line-height:1.1;">

                Connect Your Wristband First

            </div>

            <div style="font-size:14px;font-weight:500;color:#52524E;margin-top:8px;">

                Scan your laptop's native Windows Bluetooth Low Energy adapter to pair your mCube band and begin live 1 Hz biometric collection.

            </div>

        </div>

        """

    )



    _, center_col, _ = st.columns([2.2, 7.6, 2.2])

    with center_col:

        with st.container(border=True):

            c_scan, c_bridge, c_sim = st.columns(3, gap="small")

            with c_scan:

                if st.button("1. Scan Laptop Bluetooth (BLE)", type="primary", width="stretch"):

                    ctrl.scan_bluetooth_devices(timeout_sec=3.5)

                    st.rerun()

            with c_bridge:

                if st.button("2. Connect Android SDK Bridge", type="secondary", width="stretch"):

                    ctrl.connect_android_bridge("127.0.0.1", 8000)

                    st.rerun()

            with c_sim:

                if st.button("3. Pair Virtual mCube Band", type="secondary", width="stretch"):

                    ctrl.connect_virtual_band()

                    st.rerun()



            if len(ctrl.discovered_devices) > 0:

                render_html(

                    f"""

                    <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;color:#52524E;margin:14px 0 6px 0;">

                        Discovered Nearby Bluetooth LE Devices ({len(ctrl.discovered_devices)} Found)

                    </div>

                    """

                )

                dev_labels = [

                    f"{d['name']}  ·  MAC: {d['address']}  ·  Signal: {d['rssi']} dBm"

                    for d in ctrl.discovered_devices

                ]

                chosen_idx = st.selectbox(

                    "Select Discovered Bluetooth Wristband",

                    options=list(range(len(dev_labels))),

                    format_func=lambda i: dev_labels[i],

                )

                if st.button("Connect Selected Bluetooth Wristband & Start Live Monitoring", type="primary", width="stretch"):

                    chosen = ctrl.discovered_devices[chosen_idx]

                    ctrl.connect_ble_device(chosen["name"], chosen["address"], chosen["rssi"])

                    st.rerun()

            else:

                render_html(

                    """

                    <div style="background:#EFEFEA;border-radius:14px;padding:14px 16px;margin-top:12px;font-size:12.5px;color:#52524E;">

                        Make sure your wristband is powered on and not currently locked to another phone's Bluetooth, then click <strong>1. Scan Laptop Bluetooth (BLE)</strong> above.

                    </div>

                    """

                )



            logs_html = "<br>".join(list(ctrl.status_log)[:6])

            render_html(

                f"""

                <div style="margin-top:14px;background:#EFEFEA;border-radius:12px;padding:10px 14px;font-size:11.5px;font-weight:600;color:#111111;">

                    {logs_html}

                </div>

                """

            )





# ---------------------------------------------------------------------------

# STAGE 2: Live 1 Hz Monitoring Fragment (Runs Smoothly Every 1 Second)

# ---------------------------------------------------------------------------

def _render_live_monitoring_deck() -> None:

    ctrl = get_wristband_controller()

    ctrl.collect_1hz_sample()

    p14 = compute_live_14_parameters(

        ctrl=ctrl,

        subj_stress=st.session_state.subj_stress,

        subj_relax=st.session_state.subj_relax,

        perceived_eff=st.session_state.perceived_eff,

    )

    st.session_state["latest_p14"] = p14



    # 5-Card Minimalist Hero Strip

    render_html(

        f"""

        <div class="hero-strip">

            <div class="hero-card">

                <div class="hero-lbl">01 · Current Heart Rate</div>

                <div class="hero-val">{p14["current_hr_bpm"]:.1f}<span class="hero-unit">BPM</span></div>

                <div class="hero-sub"><span>{ctrl.device_name}</span> · <span>{ctrl.packet_count} Samples</span></div>

            </div>

            <div class="hero-card">

                <div class="hero-lbl">02 · Resting Baseline</div>

                <div class="hero-val">{p14["baseline_hr_bpm"]:.1f}<span class="hero-unit">BPM</span></div>

                <div class="hero-sub"><span>08 · Quality</span><span>{p14["baseline_quality_pct"]:.1f}%</span></div>

            </div>

            <div class="hero-card">

                <div class="hero-lbl">03 · HR Deviation</div>

                <div class="hero-val">{p14["hr_deviation_bpm"]:+.1f}<span class="hero-unit">BPM</span></div>

                <div class="hero-sub"><span>04 · Slope</span><span>{p14["hr_trend_slope_bpm_min"]:+.1f} BPM/m</span></div>

            </div>

            <div class="hero-card">

                <div class="hero-lbl">05 · HR Stability</div>

                <div class="hero-val">{p14["hr_stability_pct"]:.1f}<span class="hero-unit">%</span></div>

                <div class="hero-sub"><span>06 · Recovery</span><span>{p14["hr_recovery_trend_bpm_min"]:+.1f} BPM/m</span></div>

            </div>

            <div class="hero-card">

                <div class="hero-lbl">07 · Signal Confidence</div>

                <div class="hero-val">{p14["signal_quality_pct"]:.1f}<span class="hero-unit">%</span></div>

                <div class="hero-sub"><span>Latency: {ctrl.last_latency_ms:.1f} ms</span><span>{ctrl.sampling_rate_hz:.1f} Hz</span></div>

            </div>

        </div>

        """

    )



    with st.container(border=True):

        render_html(

            f"""

            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">

                <span style="font-size:13px;font-weight:800;text-transform:uppercase;">Live 1 Hz Heart Rate Stream &amp; All 14 Collected Parameters</span>

                <span class="badge-soft">{ctrl.session_phase} · {len(ctrl.collected_records)} Rows Collected</span>

            </div>

            """

        )

        st.plotly_chart(

            build_minimalist_hr_chart(p14),

            width="stretch",

            theme=None,

            key="min_live_hr_chart",

            config={"displayModeBar": False},

        )



        render_html(

            f"""

            <div class="param-grid-4">

                <div class="p-tile"><div class="p-tile-lbl">09 · Subjective Stress</div><div class="p-tile-val">{p14["subjective_stress_rating"]:.1f} / 10</div></div>

                <div class="p-tile"><div class="p-tile-lbl">10 · Subjective Relaxation</div><div class="p-tile-val">{p14["subjective_relaxation_rating"]:.1f} / 10</div></div>

                <div class="p-tile"><div class="p-tile-lbl">11 · Intervention Adherence</div><div class="p-tile-val">{p14["intervention_adherence_pct"]:.1f}%</div></div>

                <div class="p-tile"><div class="p-tile-lbl">12 · Response Magnitude</div><div class="p-tile-val">{p14["response_magnitude_bpm"]:+.1f} BPM</div></div>

                <div class="p-tile"><div class="p-tile-lbl">13 · Response Latency</div><div class="p-tile-val">{p14["response_latency_sec"]:.1f} sec</div></div>

                <div class="p-tile"><div class="p-tile-lbl">14 · Perceived Effectiveness</div><div class="p-tile-val">{p14["perceived_effectiveness_rating"]:.1f} / 10</div></div>

                <div class="p-tile"><div class="p-tile-lbl">Pre-Session Anchor HR</div><div class="p-tile-val">{ctrl.pre_session_hr:.1f} BPM</div></div>

                <div class="p-tile"><div class="p-tile-lbl">Connection Transport</div><div class="p-tile-val" style="font-size:14px;">{ctrl.connection_mode}</div></div>

            </div>

            """

        )





_live_deck_fragment = (

    st.fragment(run_every="0.5s")(_render_live_monitoring_deck)

    if hasattr(st, "fragment")

    else _render_live_monitoring_deck

)





def main() -> None:

    inject_minimalist_css()

    init_state()



    ctrl = get_wristband_controller()

    engine: BayesianBiometricEngine = st.session_state.engine

    agent: ConversationalAgent = st.session_state.agent



    # Minimalist Top Bar

    top_l, top_r = st.columns([9.6, 2.4], gap="small")

    with top_l:

        conn_badge = (

            f'<span class="badge-live"><span class="dot-live"></span>CONNECTED: {ctrl.device_name} [{ctrl.device_address}]</span>'

            if ctrl.is_connected

            else '<span class="badge-soft">WAITING FOR WRISTBAND CONNECTION</span>'

        )

        render_html(

            f"""

            <div class="min-nav">

                <div>

                    <span class="min-brand">AuraLoop</span>

                    <span class="min-tag">Minimalist BLE Biometric Telemetry &amp; Bayesian Experimentation</span>

                </div>

                <div>{conn_badge}</div>

            </div>

            """

        )

    with top_r:

        if ctrl.is_connected:

            if st.button("Disconnect / Switch Band", type="secondary", width="stretch"):

                ctrl.disconnect()

                st.rerun()



    # ===================================================================

    # GATE: Connect to Wristband First!

    # ===================================================================

    if not ctrl.is_connected:

        render_connection_gate(ctrl)

        return



    # ===================================================================

    # ONCE CONNECTED: Live 1 Hz Monitoring & Closed-Loop Workspace

    # ===================================================================

    _live_deck_fragment()



    p14 = st.session_state.get(

        "latest_p14",

        compute_live_14_parameters(ctrl, st.session_state.subj_stress, st.session_state.subj_relax, st.session_state.perceived_eff),

    )

    bandit_sel = engine.select_intervention(method="thompson", blocked_arms=agent.blocked_arms)



    # Bottom 2-Column Minimalist Workspace: Controls & AI Coach (Left) | Collected Data & Bayesian Engine (Right)

    col_left, col_right = st.columns([5.2, 6.8], gap="medium")



    with col_left:

        with st.container(border=True):

            render_html(

                """

                <div style="font-size:13px;font-weight:800;text-transform:uppercase;margin-bottom:10px;">

                    Live Collection &amp; Closed-Loop Session Controls

                </div>

                """

            )

            c_b1, c_b2, c_b3 = st.columns(3, gap="small")

            with c_b1:

                if st.button("Calibrate", type="secondary", width="stretch"):

                    ctrl.session_active = False

                    ctrl.session_phase = "CALIBRATING REST BASELINE"

                    ctrl.log_event("Calibrating resting HR baseline window...")

                    st.rerun()

            with c_b2:

                if st.button("Start 60s", type="primary", width="stretch"):

                    ctrl.pre_session_hr = p14["current_hr_bpm"]

                    ctrl.session_active = True

                    ctrl.session_start_ts = time.time()

                    ctrl.session_phase = f"ACTIVE: {bandit_sel['title']}"

                    ctrl.log_event(f"Started 60s intervention ({bandit_sel['title']}) at Pre-HR {ctrl.pre_session_hr:.1f} BPM.")

                    st.rerun()

            with c_b3:

                if st.button("Log Loop", type="secondary", width="stretch"):

                    ctrl.session_active = False

                    ctrl.session_phase = "LIVE MONITORING (REST)"

                    upd = engine.update_beliefs(p14, intervention_id=bandit_sel["intervention_id"])

                    summ = agent.summarize_loop_update(upd, engine)

                    st.session_state.chat_feed.append({"role": "agent", "text": summ["reply"]})

                    st.session_state.loop_history.append(

                        {

                            "loop": f"Loop {upd['iteration']}",

                            "intervention": bandit_sel["title"],

                            "current_hr": p14["current_hr_bpm"],

                            "response_mag": p14["response_magnitude_bpm"],

                            "latency_s": p14["response_latency_sec"],

                            "top_hypothesis": upd["top_hypothesis_label"],

                            "confidence_pct": round(upd["top_probability"] * 100.0, 1),

                            "entropy_bits": upd["entropy_post"],

                        }

                    )

                    st.rerun()



            s1, s2, s3 = st.columns(3, gap="small")

            with s1:

                st.session_state.subj_stress = st.slider("09 · Stress (1-10)", 1.0, 10.0, float(st.session_state.subj_stress), 0.5)

            with s2:

                st.session_state.subj_relax = st.slider("10 · Relax (1-10)", 1.0, 10.0, float(st.session_state.subj_relax), 0.5)

            with s3:

                st.session_state.perceived_eff = st.slider("14 · Helpfulness", 1.0, 10.0, float(st.session_state.perceived_eff), 0.5)



            for m in st.session_state.chat_feed[-3:]:

                bg = "#EFEFEA" if m["role"] == "user" else "#FFFFFF"

                border_l = "1px solid #E0E0D8" if m["role"] == "user" else "3px solid #111111"

                render_html(

                    f'<div style="background:{bg};border:1px solid #E0E0D8;border-left:{border_l};border-radius:12px;padding:9px 12px;margin-bottom:6px;font-size:12.5px;">{m["text"]}</div>'

                )



            with st.form("min_chat_form", clear_on_submit=True):

                in_c, btn_c = st.columns([8.2, 3.8], gap="small")

                with in_c:

                    user_txt = st.text_input("Coach Input", placeholder="Describe how you feel or ask to switch exercise...", label_visibility="collapsed")

                with btn_c:

                    sent = st.form_submit_button("Send", width="stretch")

                if sent and user_txt.strip():

                    st.session_state.chat_feed.append({"role": "user", "text": user_txt.strip()})

                    resp = agent.handle_turn(

                        user_txt.strip(),

                        engine,

                        subjective_stress_rating=st.session_state.subj_stress,

                        subjective_relaxation_rating=st.session_state.subj_relax,

                        hr_deviation_bpm=p14["hr_deviation_bpm"],

                        hr_stability_pct=p14["hr_stability_pct"],

                    )

                    st.session_state.chat_feed.append({"role": "agent", "text": resp["reply"]})

                    st.rerun()



    with col_right:

        with st.container(border=True):

            p_stress = round(engine.beliefs[H1_ACUTE_SYMPATHETIC_STRESS] * 100.0, 1)

            p_fatigue = round(engine.beliefs[H2_AUTONOMIC_FATIGUE_DEPLETION] * 100.0, 1)

            p_base = round(engine.beliefs[H3_REGULATED_BASELINE] * 100.0, 1)

            ent = engine.shannon_entropy(engine.beliefs)



            render_html(

                f"""

                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">

                    <span style="font-size:13px;font-weight:800;text-transform:uppercase;">Bayesian Root-Cause Posteriors &amp; Collected Data</span>

                    <span class="badge-soft">Prescribed: {bandit_sel["title"]} · H = {ent:.3f} bits</span>

                </div>

                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:14px;">

                    <div class="p-tile"><div class="p-tile-lbl">Acute Sympathetic Stress</div><div class="p-tile-val" style="color:#D71921;">{p_stress:.1f}%</div></div>

                    <div class="p-tile"><div class="p-tile-lbl">Autonomic Fatigue</div><div class="p-tile-val">{p_fatigue:.1f}%</div></div>

                    <div class="p-tile"><div class="p-tile-lbl">Regulated Baseline</div><div class="p-tile-val" style="color:#0F766E;">{p_base:.1f}%</div></div>

                </div>

                """

            )



            records_df = pd.DataFrame(ctrl.collected_records)

            if len(records_df) > 0:

                tail_rows = "".join(

                    f"<tr>"

                    f"<td>{r.get('timestamp_utc', '00:00:00')}</td>"

                    f"<td>#{r.get('packet_id', 1)}</td>"

                    f"<td><strong>{r.get('current_hr_bpm', 74.0):.1f} BPM</strong></td>"

                    f"<td>{r.get('baseline_hr_bpm', 74.2):.1f} BPM</td>"

                    f"<td>{r.get('hr_deviation_bpm', round(r.get('current_hr_bpm', 74.0) - r.get('baseline_hr_bpm', 74.2), 1)):+.1f} BPM</td>"

                    f"<td>{r.get('hr_stability_pct', 98.8):.1f}%</td>"

                    f"<td>{r.get('signal_quality_pct', 98.5):.1f}%</td>"

                    f"</tr>"

                    for r in ctrl.collected_records[-5:][::-1]

                )

                render_html(

                    f"""

                    <div class="min-table-wrap" style="margin-bottom:10px;">

                        <table class="min-table">

                            <thead>

                                <tr>

                                    <th>UTC Time</th>

                                    <th>Packet</th>

                                    <th>Current HR</th>

                                    <th>Baseline</th>

                                    <th>Deviation</th>

                                    <th>Stability</th>

                                    <th>SQI</th>

                                </tr>

                            </thead>

                            <tbody>{tail_rows}</tbody>

                        </table>

                    </div>

                    """

                )



                dl_col1, dl_col2 = st.columns(2, gap="small")

                with dl_col1:

                    st.download_button(

                        label=f"Download All Collected Telemetry ({len(records_df)} Rows CSV)",

                        data=records_df.to_csv(index=False).encode("utf-8"),

                        file_name="auraloop_collected_14_parameters.csv",

                        mime="text/csv",

                        width="stretch",

                    )

                with dl_col2:

                    if st.session_state.loop_history:

                        loop_df = pd.DataFrame(st.session_state.loop_history)

                        st.download_button(

                            label="Download Bayesian Loop Log (CSV)",

                            data=loop_df.to_csv(index=False).encode("utf-8"),

                            file_name="convergence_log.csv",

                            mime="text/csv",

                            width="stretch",

                        )





if __name__ == "__main__":

    main()


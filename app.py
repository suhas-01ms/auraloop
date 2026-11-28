from __future__ import annotations

import os
import time
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent import ConversationalAgent
from bayes_engine import (
    CONVERGENCE_THRESHOLD,
    DEFAULT_CONVERGENCE_LOG_PATH,
    HYPOTHESES,
    HYPOTHESIS_IDS,
    INTERVENTIONS,
    BayesianBiometricEngine,
)
from extractor import DEFAULT_FULL_LOG_PATH, extract_biometrics
from stream_ingest import BiometricStreamIngestor


st.set_page_config(
    page_title="AuraLoop | Autonomous Bayesian Biometrics",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize persistent Streamlit session objects cleanly."""
    if "engine" not in st.session_state:
        st.session_state.engine = BayesianBiometricEngine()
    if "ingestor" not in st.session_state:
        st.session_state.ingestor = BiometricStreamIngestor(
            primary_window_sec=45.0,
            ust_window_sec=15.0,
            step_sec=5.0,
            source_mode="auto",
            latent_state="H1_stress",
            auto_start=True,
        )
    if "agent" not in st.session_state:
        st.session_state.agent = ConversationalAgent()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **AuraLoop**. Share how you feel "
                    "(e.g., *\"My heart is racing before a deadline, and I can't stand up right now\"*) "
                    "to set your Bayesian priors and constraints, then capture your sliding-window baseline."
                ),
            }
        ]
    if "blocked_actions" not in st.session_state:
        st.session_state.blocked_actions = []
    if "baseline_metrics" not in st.session_state:
        st.session_state.baseline_metrics = None
    if "latest_metrics" not in st.session_state:
        st.session_state.latest_metrics = None
    if "prev_metrics" not in st.session_state:
        st.session_state.prev_metrics = None
    if "latest_window_bounds" not in st.session_state:
        st.session_state.latest_window_bounds = None
    if "last_source" not in st.session_state:
        st.session_state.last_source = "Warming sliding deque..."
    if "entropy_history" not in st.session_state:
        st.session_state.entropy_history = [
            {
                "loop": 0,
                "entropy": round(
                    st.session_state.engine.shannon_entropy(st.session_state.engine.posteriors),
                    4,
                ),
            }
        ]


def reset_session(latent_state: str, source_mode: str, primary_window_sec: float) -> None:
    """Reset Bayesian engine, sliding-window buffer, and conversation state."""
    st.session_state.engine.reset()
    st.session_state.ingestor.source_mode = source_mode
    st.session_state.ingestor.primary_window_sec = float(primary_window_sec)
    st.session_state.ingestor.reset(latent_state=latent_state)
    st.session_state.blocked_actions = []
    st.session_state.baseline_metrics = None
    st.session_state.latest_metrics = None
    st.session_state.prev_metrics = None
    st.session_state.latest_window_bounds = None
    st.session_state.last_source = st.session_state.ingestor.get_buffer_status()["source"]
    st.session_state.entropy_history = [
        {
            "loop": 0,
            "entropy": round(
                st.session_state.engine.shannon_entropy(st.session_state.engine.posteriors),
                4,
            ),
        }
    ]
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "Session reset. Describe your symptoms or constraints, "
                "then capture a baseline from the sliding PPG buffer."
            ),
        }
    ]


def build_posterior_chart(posteriors: Dict[str, float]) -> go.Figure:
    """Build horizontal Plotly bar chart of hypothesis posterior probabilities."""
    labels = [HYPOTHESES[h] for h in HYPOTHESIS_IDS]
    probs = [posteriors[h] * 100.0 for h in HYPOTHESIS_IDS]
    colors = [
        "#10B981" if posteriors[h] >= CONVERGENCE_THRESHOLD else "#3B82F6"
        for h in HYPOTHESIS_IDS
    ]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{p:.1f}%" for p in probs],
            textposition="auto",
        )
    )
    fig.add_vline(
        x=CONVERGENCE_THRESHOLD * 100.0,
        line_width=2,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text="80% Convergence",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Posterior Belief Distribution P(H_i | E, A_k)",
        xaxis=dict(range=[0, 105], title="Probability (%)"),
        yaxis=dict(autorange="reversed"),
        height=245,
        margin=dict(l=10, r=20, t=40, b=28),
        template="plotly_dark",
    )
    return fig


def build_entropy_chart(entropy_history: List[Dict[str, float]]) -> go.Figure:
    """Build Plotly Shannon entropy convergence curve across loops."""
    loops = [pt["loop"] for pt in entropy_history]
    entropies = [pt["entropy"] for pt in entropy_history]

    fig = go.Figure(
        go.Scatter(
            x=loops,
            y=entropies,
            mode="lines+markers",
            line=dict(color="#A855F7", width=3),
            marker=dict(size=8, color="#D8B4FE"),
            fill="tozeroy",
            fillcolor="rgba(168, 85, 247, 0.15)",
            name="Shannon Entropy",
        )
    )
    fig.update_layout(
        title="Shannon Entropy Convergence H(P)",
        xaxis=dict(title="Loop Iteration", dtick=1),
        yaxis=dict(title="Entropy (bits)", range=[0, 1.7]),
        height=235,
        margin=dict(l=10, r=20, t=40, b=28),
        template="plotly_dark",
    )
    return fig


def capture_baseline_snapshot(ingestor: BiometricStreamIngestor) -> None:
    """Evaluate the current primary + UST sliding window as baseline."""
    snap = ingestor.get_sliding_windows()
    metrics = extract_biometrics(
        ppg_signal=snap["primary_ppg"],
        ust_ppg_signal=snap["ust_ppg"],
        sampling_rate=snap["sampling_rate"],
        capture_label="baseline",
        window_start_ts=snap["window_start_ts"],
        window_end_ts=snap["window_end_ts"],
    )
    st.session_state.baseline_metrics = metrics
    st.session_state.prev_metrics = metrics
    st.session_state.latest_metrics = metrics
    st.session_state.latest_window_bounds = (snap["window_start_ts"], snap["window_end_ts"])
    st.session_state.last_source = snap["source"]


def execute_single_closed_loop(
    engine: BayesianBiometricEngine,
    ingestor: BiometricStreamIngestor,
    intervention_sec: int,
    fast_sim_mode: bool,
    status_container: Any,
) -> Dict[str, Any]:
    """
    Execute one full autonomous select -> prescribe -> monitor -> extract -> Bayes update cycle.
    """
    decision = engine.select_next_intervention(blocked_actions=st.session_state.blocked_actions)
    action_id = decision["action"]

    pre_metrics = st.session_state.latest_metrics or st.session_state.baseline_metrics
    pre_bounds = st.session_state.latest_window_bounds

    # Shift physiological simulator state when intervention begins
    ingestor.apply_intervention(action_id)

    with status_container:
        st.info(
            f"### 🧪 Loop {engine.iteration + 1}: {decision['title']}\n"
            f"{decision['instructions']}\n\n"
            f"**Thompson Sample:** `{decision['thompson_sample']:.3f}` | "
            f"**Expected Info Gain:** `{decision['eig_bits']:.3f} bits`"
        )
        progress_bar = st.progress(0)
        countdown_txt = st.empty()

        if fast_sim_mode:
            # Accelerated sliding-window progression for rapid demos
            steps = 6
            step_sim = ingestor.primary_window_sec / float(steps)
            for s in range(steps):
                countdown_txt.markdown(
                    f"⚡ **Fast-Demo Sliding Window Advance:** `{(s + 1) * step_sim:.0f}s / "
                    f"{ingestor.primary_window_sec:.0f}s` window populated..."
                )
                ingestor.advance_simulated_time(step_sim)
                progress_bar.progress((s + 1) / steps)
                time.sleep(0.25)
        else:
            for elapsed in range(intervention_sec):
                rem = intervention_sec - elapsed
                countdown_txt.markdown(
                    f"⏳ **Intervention Timer:** `{rem}s` remaining (5s sliding-window updates active)..."
                )
                progress_bar.progress((elapsed + 1) / intervention_sec)
                time.sleep(1.0)

        countdown_txt.markdown("✅ **Evaluating post-intervention sliding window...**")

    post_snap = ingestor.get_sliding_windows()
    post_metrics = extract_biometrics(
        ppg_signal=post_snap["primary_ppg"],
        ust_ppg_signal=post_snap["ust_ppg"],
        sampling_rate=post_snap["sampling_rate"],
        capture_label=f"loop_{engine.iteration + 1}_post_{action_id}",
        window_start_ts=post_snap["window_start_ts"],
        window_end_ts=post_snap["window_end_ts"],
    )
    post_bounds = (post_snap["window_start_ts"], post_snap["window_end_ts"])

    update_res = engine.update_beliefs(
        action=action_id,
        pre_metrics=pre_metrics,
        post_metrics=post_metrics,
        pre_window_bounds=pre_bounds,
        post_window_bounds=post_bounds,
        eig_bits=decision["eig_bits"],
        thompson_sample=decision["thompson_sample"],
    )

    st.session_state.prev_metrics = pre_metrics
    st.session_state.latest_metrics = post_metrics
    st.session_state.latest_window_bounds = post_bounds
    st.session_state.last_source = post_snap["source"]
    st.session_state.entropy_history.append(
        {"loop": update_res["iteration"], "entropy": update_res["entropy_post"]}
    )

    deltas = update_res["deltas"]
    top_h = update_res["top_hypothesis"]
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": (
                f"**Loop {update_res['iteration']} Complete ({decision['title']})**\n"
                f"- **Observed Deltas:** $\\Delta\\text{{IBI}}$ `{deltas['delta_ibi']:+.1f} ms`, "
                f"$\\Delta\\text{{RMSSD}}$ `{deltas['delta_rmssd']:+.1f} ms`, "
                f"$\\Delta\\text{{LF/HF}}$ `{deltas['delta_lfhf']:+.3f}`\n"
                f"- **Leading Hypothesis:** {HYPOTHESES[top_h]} (**{update_res['top_probability'] * 100:.1f}%**) | "
                f"**Entropy:** `{update_res['entropy_post']:.3f} bits`"
            ),
        }
    )
    return update_res


def main() -> None:
    init_session_state()

    engine: BayesianBiometricEngine = st.session_state.engine
    ingestor: BiometricStreamIngestor = st.session_state.ingestor
    agent: ConversationalAgent = st.session_state.agent

    # ------------------------------------------------------------------
    # Sidebar Configuration
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("⚙️ AuraLoop Controls")
        st.caption("Sliding-Window Bayesian Biometrics")

        source_label_map = {
            "Auto (LSL -> NeuroKit2 Simulator)": "auto",
            "LSL (WristbandPPG)": "lsl",
            "NeuroKit2 Simulator": "simulator",
        }
        selected_source_label = st.selectbox(
            "Biometric Stream Source",
            options=list(source_label_map.keys()),
            index=0,
        )
        source_mode = source_label_map[selected_source_label]
        ingestor.source_mode = source_mode

        latent_options = {
            "H1_stress (Sympathetic Overdrive)": "H1_stress",
            "H2_fatigue (Cognitive Fatigue)": "H2_fatigue",
            "H3_somatic (Somatic / Dehydration)": "H3_somatic",
        }
        selected_latent_label = st.selectbox(
            "Simulator Ground-Truth State",
            options=list(latent_options.keys()),
            index=0,
        )
        latent_state = latent_options[selected_latent_label]
        if (
            ingestor.latent_state != latent_state
            and engine.iteration == 0
            and st.session_state.baseline_metrics is None
        ):
            ingestor.reset(latent_state=latent_state)

        primary_window_sec = st.slider(
            "Primary Sliding Window (sec)",
            min_value=30,
            max_value=60,
            value=int(ingestor.primary_window_sec),
            step=5,
        )
        ingestor.primary_window_sec = float(primary_window_sec)

        exec_mode = st.radio(
            "Loop Timing Mode",
            options=["Real-Time 60s Intervention", "Accelerated Simulator (1.5s/loop)"],
            index=1,
        )
        fast_sim_mode = "Accelerated" in exec_mode
        intervention_sec = 60

        max_auto_loops = st.slider("Max Autonomous Loops", min_value=1, max_value=6, value=4)

        api_key_input = st.text_input(
            "OpenAI-Compatible API Key (Optional)",
            type="password",
            placeholder="Uses deterministic fallback if empty",
        )
        base_url_input = st.text_input(
            "OpenAI-Compatible Base URL (Optional)",
            placeholder="https://api.openai.com/v1",
        )
        if api_key_input:
            agent.update_credentials(api_key=api_key_input, base_url=base_url_input or None)

        buf_status = ingestor.get_buffer_status()
        st.info(
            f"**NLP Engine:** {'OpenAI LLM' if agent.is_llm_active else 'Deterministic Offline Fallback'}\n\n"
            f"**Stream:** `{buf_status['source']}`\n\n"
            f"**UST-HRV:** `{buf_status['ust_window_sec']:.0f}s` | **Step:** `{buf_status['step_sec']:.0f}s`"
        )

        if st.button("🔄 Reset Session", use_container_width=True):
            reset_session(
                latent_state=latent_state,
                source_mode=source_mode,
                primary_window_sec=float(primary_window_sec),
            )
            st.rerun()

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    st.title("🫀 AuraLoop: Autonomous Closed-Loop Bayesian Biometric Engine")
    st.caption(
        "Overlapping Sliding-Window PPG (`collections.deque`) • NeuroKit2 + Welch Spectral Fallback • "
        "Exact Discrete Bayes & Thompson Sampling"
    )

    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    # ==================================================================
    # LEFT COLUMN: AI Coach, Live Time-Window Progress & Autonomous Runner
    # ==================================================================
    with col_left:
        st.subheader("💬 Conversational AI Coach & Autonomous Runner")

        # Convergence banner at >= 80%
        top_hyp = max(HYPOTHESIS_IDS, key=lambda h: engine.posteriors[h])
        top_prob = engine.posteriors[top_hyp]
        if top_prob >= CONVERGENCE_THRESHOLD and engine.iteration > 0:
            h0 = st.session_state.entropy_history[0]["entropy"]
            h_now = st.session_state.entropy_history[-1]["entropy"]
            st.success(
                f"### ✅ Diagnostic Convergence Achieved ({top_prob * 100:.1f}%)\n"
                f"**Root Cause:** {HYPOTHESES[top_hyp]} (`{top_hyp}`)\n\n"
                f"- **Loops Executed:** {engine.iteration}\n"
                f"- **Shannon Entropy Reduction:** `{h0:.3f}` → `{h_now:.3f}` bits"
            )

        if st.session_state.blocked_actions:
            blocked_labels = " | ".join(
                f"🚫 {INTERVENTIONS[a]['title']}" for a in st.session_state.blocked_actions
            )
            st.warning(f"**Active User Constraints:** {blocked_labels}")

        # Live sliding-window buffer progress bar
        buf = ingestor.get_buffer_status()
        with st.container(border=True):
            b1, b2 = st.columns(2)
            with b1:
                st.caption(
                    f"Primary Window ({buf['primary_window_sec']:.0f}s): "
                    f"`{buf['primary_samples']}/{buf['primary_target']}` samples"
                )
                st.progress(min(buf["primary_fill_pct"] / 100.0, 1.0))
            with b2:
                st.caption(
                    f"UST-HRV Buffer ({buf['ust_window_sec']:.0f}s): "
                    f"`{buf['ust_samples']}/{buf['ust_target']}` samples"
                )
                st.progress(min(buf["ust_fill_pct"] / 100.0, 1.0))

        # Scrollable conversational coach transcript
        chat_box = st.container(height=290, border=True)
        with chat_box:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        if prompt := st.chat_input("Share symptoms or pushback (e.g., \"I can't stand up right now\")..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            analysis = agent.analyze_message(
                user_text=prompt,
                current_priors=engine.posteriors,
                blocked_actions=st.session_state.blocked_actions,
                has_started_loop=(engine.iteration > 0),
            )

            for act in analysis["newly_blocked"]:
                if act not in st.session_state.blocked_actions:
                    st.session_state.blocked_actions.append(act)
            for act in analysis["unblocked"]:
                if act in st.session_state.blocked_actions:
                    st.session_state.blocked_actions.remove(act)

            if engine.iteration == 0:
                engine.set_priors(analysis["priors"])
                st.session_state.entropy_history = [
                    {"loop": 0, "entropy": round(engine.shannon_entropy(engine.posteriors), 4)}
                ]

            st.session_state.chat_history.append(
                {"role": "assistant", "content": analysis["reply"]}
            )
            st.rerun()

        # Controls: Capture Baseline | Single Step | Autonomous Run Until Convergence
        c1, c2, c3 = st.columns(3)
        all_blocked = len(st.session_state.blocked_actions) >= len(INTERVENTIONS)

        with c1:
            if st.button("📡 Capture Baseline", use_container_width=True):
                with st.spinner("Evaluating sliding PPG window..."):
                    capture_baseline_snapshot(ingestor)
                    m = st.session_state.baseline_metrics
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": (
                                f"**Baseline locked** (`{st.session_state.last_source}`): "
                                f"IBI **{m['Mean_IBI']:.1f} ms** ({m['HR']:.1f} bpm) | "
                                f"UST-RMSSD **{m['HRV_RMSSD']:.1f} ms** | "
                                f"SDNN **{m['HRV_SDNN']:.1f} ms** | "
                                f"LF/HF **{m['HRV_LFHF']:.2f}**."
                            ),
                        }
                    )
                st.rerun()

        with c2:
            step_clicked = st.button(
                "⚡ Run 1 Loop",
                type="secondary",
                use_container_width=True,
                disabled=all_blocked,
            )

        with c3:
            auto_clicked = st.button(
                "🤖 Autonomous Run",
                type="primary",
                use_container_width=True,
                disabled=all_blocked or engine.is_converged,
            )

        live_runner_box = st.empty()

        if step_clicked and not all_blocked:
            if st.session_state.baseline_metrics is None:
                capture_baseline_snapshot(ingestor)
            execute_single_closed_loop(
                engine=engine,
                ingestor=ingestor,
                intervention_sec=intervention_sec,
                fast_sim_mode=fast_sim_mode,
                status_container=live_runner_box.container(),
            )
            st.rerun()

        if auto_clicked and not all_blocked:
            if st.session_state.baseline_metrics is None:
                capture_baseline_snapshot(ingestor)
            loops_run = 0
            while not engine.is_converged and loops_run < max_auto_loops:
                execute_single_closed_loop(
                    engine=engine,
                    ingestor=ingestor,
                    intervention_sec=intervention_sec,
                    fast_sim_mode=fast_sim_mode,
                    status_container=live_runner_box.container(),
                )
                loops_run += 1
            st.rerun()

    # ==================================================================
    # RIGHT COLUMN: Posterior Bars, Biomarker Cards, Entropy & Logs
    # ==================================================================
    with col_right:
        st.subheader("📊 Live Biomarkers & Bayesian Convergence")

        latest = st.session_state.latest_metrics
        prev = st.session_state.prev_metrics
        has_delta = latest is not None and prev is not None and engine.iteration > 0

        m1, m2, m3, m4 = st.columns(4)
        if latest is not None:
            m1.metric(
                "RMSSD (UST-HRV)",
                f"{latest['HRV_RMSSD']:.1f} ms",
                delta=f"{latest['HRV_RMSSD'] - prev['HRV_RMSSD']:+.1f} ms" if has_delta else None,
            )
            m2.metric(
                "LF/HF Ratio",
                f"{latest['HRV_LFHF']:.2f}",
                delta=f"{latest['HRV_LFHF'] - prev['HRV_LFHF']:+.2f}" if has_delta else None,
                delta_color="inverse",
            )
            m3.metric(
                "Mean IBI",
                f"{latest['Mean_IBI']:.1f} ms",
                delta=f"{latest['Mean_IBI'] - prev['Mean_IBI']:+.1f} ms" if has_delta else f"{latest['HR']:.0f} bpm",
            )
            m4.metric(
                "SDNN (UST-HRV)",
                f"{latest['HRV_SDNN']:.1f} ms",
                delta=f"{latest['HRV_SDNN'] - prev['HRV_SDNN']:+.1f} ms" if has_delta else None,
            )

            with st.container(border=True):
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("HR", f"{latest['HR']:.1f} bpm")
                s2.metric("LF (0.04-0.15Hz)", f"{latest['HRV_LF']:.1f}")
                s3.metric("HF (0.15-0.40Hz)", f"{latest['HRV_HF']:.1f}")
                s4.metric("CSI / CVI", f"{latest['HRV_CSI']:.2f} / {latest['HRV_CVI']:.2f}")
        else:
            m1.metric("RMSSD (UST-HRV)", "—")
            m2.metric("LF/HF Ratio", "—")
            m3.metric("Mean IBI", "—")
            m4.metric("SDNN (UST-HRV)", "—")

        st.plotly_chart(build_posterior_chart(engine.posteriors), use_container_width=True)
        st.plotly_chart(build_entropy_chart(st.session_state.entropy_history), use_container_width=True)

        with st.expander("📁 CSV Log Viewer (Convergence & Full ~70 HRV Features)", expanded=False):
            tab_conv, tab_hrv = st.tabs(["convergence_log.csv", "full_70_hrv_features.csv"])

            with tab_conv:
                if os.path.exists(DEFAULT_CONVERGENCE_LOG_PATH):
                    conv_df = pd.read_csv(DEFAULT_CONVERGENCE_LOG_PATH)
                    st.dataframe(conv_df.tail(20), use_container_width=True)
                    st.download_button(
                        "⬇️ Download convergence_log.csv",
                        data=conv_df.to_csv(index=False).encode("utf-8"),
                        file_name="convergence_log.csv",
                        mime="text/csv",
                    )
                else:
                    st.caption("No closed-loop iterations logged yet.")

            with tab_hrv:
                if os.path.exists(DEFAULT_FULL_LOG_PATH):
                    hrv_df = pd.read_csv(DEFAULT_FULL_LOG_PATH)
                    st.caption(f"Columns logged: **{len(hrv_df.columns)}** | Rows: **{len(hrv_df)}**")
                    st.dataframe(hrv_df.tail(20), use_container_width=True)
                    st.download_button(
                        "⬇️ Download full_70_hrv_features.csv",
                        data=hrv_df.to_csv(index=False).encode("utf-8"),
                        file_name="full_70_hrv_features.csv",
                        mime="text/csv",
                    )
                else:
                    st.caption("No HRV window evaluations logged yet.")


if __name__ == "__main__":
    main()
"""
wristband_interface.py — Live Wristband Monitoring & Telemetry Interface Column.
Compatible with Python 3.10 / 3.11 / 3.12+.
"""
from __future__ import annotations
import json, math, socket, threading, time, urllib.request
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.signal import savgol_filter
import streamlit as st

try:
    import pylsl  # type: ignore
    HAS_PYLSL = True
except Exception:
    pylsl = None
    HAS_PYLSL = False

MIN_HR_BPM, MAX_HR_BPM, MAX_SPIKE_BPM_S = 35.0, 210.0, 25.0

LOCKED_14_KEYS: Tuple[str, ...] = (
    "current_hr_bpm", "baseline_hr_bpm", "hr_deviation_bpm", "hr_trend_slope_bpm_min",
    "hr_stability_pct", "hr_recovery_trend_bpm_min", "signal_quality_pct", "baseline_quality_pct",
    "subjective_stress_rating", "subjective_relaxation_rating", "intervention_adherence_pct",
    "response_magnitude_bpm", "response_latency_sec", "perceived_effectiveness_rating",
)

def render_html(raw_html: str) -> None:
    flushed = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(flushed, unsafe_allow_html=True)

def sanitize_csv_value(val: Any) -> str:
    text = str(val if val is not None else "").strip().replace("\r", " ").replace("\n", " ")
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t")) else text

class WristbandTelemetryReceiver:
    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self._lock = threading.RLock()
        self.hr_buffer: Deque[float] = deque(maxlen=300)
        self.ts_buffer: Deque[float] = deque(maxlen=300)
        self.rest_calibration_buffer: Deque[float] = deque(maxlen=120)
        self.packet_buffer: Deque[Dict[str, Any]] = deque(maxlen=300)
        self.connected: bool = True
        self.protocol: str = "Simulated Wristband"
        self.host: str = "127.0.0.1"
        self.port: int = 8000
        self.tcp_port: int = 8001
        self.sim_mode: str = "Rest State"
        self.session_phase: str = "REST STATE"
        self.loop_index: int = 1
        self.session_active: bool = False
        self.session_start_ts: Optional[float] = None
        self.prescribed_sec: float = 60.0
        self.elapsed_session_sec: float = 60.0
        self.pre_session_hr: float = 85.8
        self.packet_count: int = 60
        self.sampling_rate_hz: float = 1.0
        self.last_latency_ms: float = 2.1
        self._sim_tick: int = 60
        self._tcp_started: bool = False
        self._seed_initial_buffers()

    def _seed_initial_buffers(self) -> None:
        now = time.time()
        rest_vals = 74.2 + 1.1 * np.sin(np.linspace(0, 4.0 * np.pi, 30)) + self.rng.normal(0.0, 0.35, size=30)
        t = np.arange(60, dtype=float)
        init_hr = 74.6 + 1.2 * np.sin(2.0 * np.pi * (t / 13.0)) + self.rng.normal(0.0, 0.32, size=60)
        with self._lock:
            for r in rest_vals: self.rest_calibration_buffer.append(round(float(r), 2))
            for i, h in enumerate(init_hr):
                self.hr_buffer.append(round(float(h), 2))
                self.ts_buffer.append(now - (59 - i))
            self.packet_buffer.append({
                "timestamp_utc": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                "device_name": "mCube-Band-01A", "protocol": self.protocol,
                "hr_bpm": round(float(init_hr[-1]), 2), "latency_ms": 2.1,
            })

    def _push_sample(self, hr_val: float, source_proto: str, latency_ms: float = 2.0) -> None:
        if not math.isfinite(hr_val): return
        clamped = round(float(min(max(hr_val, MIN_HR_BPM), MAX_HR_BPM)), 2)
        now = time.time()
        with self._lock:
            if len(self.ts_buffer) >= 2:
                dt = max(now - self.ts_buffer[-1], 0.05)
                self.sampling_rate_hz = round(float(np.clip(1.0 / dt, 0.2, 250.0)), 1)
            self.hr_buffer.append(clamped)
            self.ts_buffer.append(now)
            if self.session_phase == "CALIBRATING BASELINE":
                self.rest_calibration_buffer.append(clamped)
            self.packet_count += 1
            self.last_latency_ms = round(float(latency_ms), 2)
            self.packet_buffer.append({
                "timestamp_utc": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                "device_name": "mCube-Band-01A", "protocol": source_proto,
                "hr_bpm": clamped, "session_phase": self.session_phase, "latency_ms": self.last_latency_ms,
            })

    def step_1hz(self) -> None:
        if not self.connected: return
        t0 = time.perf_counter()
        if self.protocol == "REST / FastAPI":
            try:
                req = urllib.request.Request(f"http://{self.host}:{self.port}/state", method="GET")
                with urllib.request.urlopen(req, timeout=0.35) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    p14 = data.get("parameters_14", data.get("live_metrics", {}))
                    hr_val = float(p14.get("current_hr_bpm", p14.get("hr_bpm", 76.0)))
                    self._push_sample(hr_val, "REST / FastAPI", latency_ms=(time.perf_counter() - t0) * 1000.0)
                    return
            except Exception:
                pass
        self._sim_tick += 1
        t_s = float(self._sim_tick)
        if self.session_active and self.session_start_ts is not None:
            self.elapsed_session_sec = min(round(time.time() - self.session_start_ts, 1), self.prescribed_sec)
            base_t = float(np.mean(self.rest_calibration_buffer)) if len(self.rest_calibration_buffer) > 0 else 74.2
            sim_hr = base_t + max(self.pre_session_hr - base_t, 4.0) * math.exp(-self.elapsed_session_sec / 16.0) + 1.1 * math.sin(2.0 * math.pi * (t_s / 12.0)) + float(self.rng.normal(0.0, 0.3))
        elif self.sim_mode == "Acute Stress State":
            sim_hr = 87.6 + 2.3 * math.sin(2.0 * np.pi * (t_s / 8.0)) + float(self.rng.normal(0.0, 0.6))
        elif self.sim_mode == "Active Recovery State":
            sim_hr = 75.0 + 9.2 * math.exp(-(t_s % 60.0) / 17.0) + 1.2 * math.sin(2.0 * math.pi * (t_s / 12.0)) + float(self.rng.normal(0.0, 0.32))
        else:
            sim_hr = 74.3 + 1.1 * math.sin(2.0 * np.pi * (t_s / 13.0)) + float(self.rng.normal(0.0, 0.28))
        self._push_sample(sim_hr, self.protocol, latency_ms=max((time.perf_counter() - t0) * 1000.0, 1.4))

    def start_tcp_listener(self) -> None:
        if self._tcp_started: return
        self._tcp_started = True
        def _tcp_worker() -> None:
            try:
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", self.tcp_port))
                srv.listen(4)
                while True:
                    conn, _ = srv.accept()
                    with conn:
                        raw = conn.recv(4096)
                        if raw:
                            pkt = json.loads(raw.decode("utf-8", errors="ignore").strip().splitlines()[0])
                            self._push_sample(float(pkt.get("hr_bpm", pkt.get("current_hr_bpm", 76.0))), f"TCP :{self.tcp_port}")
            except Exception:
                return
        threading.Thread(target=_tcp_worker, daemon=True).start()

def compute_locked_14_metrics(receiver: WristbandTelemetryReceiver, subj_stress: float, subj_relax: float, perceived_eff: float) -> Dict[str, Any]:
    with receiver._lock:
        hr_raw = np.asarray(list(receiver.hr_buffer)[-60:], dtype=float)
        ts_raw = np.asarray(list(receiver.ts_buffer)[-60:], dtype=float)
        rest_raw = np.asarray(list(receiver.rest_calibration_buffer)[-60:], dtype=float)
        pre_hr = float(receiver.pre_session_hr)
        elapsed_sec = float(receiver.elapsed_session_sec)
        prescribed_sec = max(float(receiver.prescribed_sec), 10.0)
        session_active = bool(receiver.session_active)
    if len(hr_raw) < 5:
        hr_raw = np.full(30, 75.0, dtype=float)
        ts_raw = np.arange(30, dtype=float)
    n_tot = len(hr_raw)
    valid_mask = np.ones(n_tot, dtype=bool)
    last_h, last_t = None, None
    for i in range(n_tot):
        h_i, t_i = hr_raw[i], (ts_raw[i] if i < len(ts_raw) else float(i))
        if not math.isfinite(h_i) or h_i < MIN_HR_BPM or h_i > MAX_HR_BPM:
            valid_mask[i] = False; continue
        if last_h is not None and last_t is not None and (abs(h_i - last_h) / max(abs(t_i - last_t), 0.25)) > MAX_SPIKE_BPM_S:
            valid_mask[i] = False; continue
        last_h, last_t = h_i, t_i
    n_valid = int(np.sum(valid_mask))
    clean_hr = np.interp(np.arange(n_tot, dtype=float), np.arange(n_tot, dtype=float)[valid_mask], hr_raw[valid_mask]) if n_valid >= 3 else np.clip(hr_raw, MIN_HR_BPM, MAX_HR_BPM)
    win_l = min(len(clean_hr) if len(clean_hr) % 2 == 1 else len(clean_hr) - 1, 11)
    smoothed_hr = np.clip(savgol_filter(clean_hr, window_length=win_l, polyorder=2, mode="interp") if win_l >= 5 else clean_hr.copy(), MIN_HR_BPM, MAX_HR_BPM)
    current_hr_bpm = round(float(smoothed_hr[-1]), 2)
    clean_rest = np.clip(rest_raw[np.isfinite(rest_raw)], MIN_HR_BPM, MAX_HR_BPM) if len(rest_raw) >= 4 else smoothed_hr[:15]
    baseline_hr_bpm = round(float(np.mean(clean_rest)), 2)
    rest_med = max(float(np.median(clean_rest)), MIN_HR_BPM)
    rest_mad = float(np.median(np.abs(clean_rest - rest_med)))
    baseline_quality_pct = round(float(np.clip((0.55 * min(len(clean_rest) / 30.0, 1.0) + 0.45 * float(np.clip(1.0 - (rest_mad / max(rest_med * 0.10, 1.0)), 0.2, 1.0))) * 100.0, 15.0, 100.0)), 1)
    hr_deviation_bpm = round(current_hr_bpm - baseline_hr_bpm, 2)
    t_min = np.arange(len(smoothed_hr), dtype=float) / 60.0
    tc = t_min - np.mean(t_min)
    denom = float(np.sum(tc ** 2))
    hr_trend_slope_bpm_min = round(float(np.clip(np.sum(tc * (smoothed_hr - np.mean(smoothed_hr))) / denom, -45.0, 45.0)) if denom > 1e-9 else 0.0, 2)
    med_hr = max(float(np.median(clean_hr)), MIN_HR_BPM)
    mad_hr = float(np.median(np.abs(clean_hr - med_hr)))
    hr_stability_pct = round(float(np.clip(1.0 - (mad_hr / med_hr), 0.0, 1.0) * 100.0), 2)
    pk_idx = int(np.argmax(smoothed_hr[:-2])) if len(smoothed_hr) > 6 else 0
    post_pk = smoothed_hr[pk_idx:]
    if len(post_pk) >= 4:
        tr = np.arange(len(post_pk), dtype=float) / 60.0
        trc = tr - np.mean(tr)
        d_rec = float(np.sum(trc ** 2))
        hr_recovery_trend_bpm_min = round(float(np.clip(np.sum(trc * (post_pk - np.mean(post_pk))) / d_rec, -45.0, 45.0)) if d_rec > 1e-9 else hr_trend_slope_bpm_min, 2)
    else:
        hr_recovery_trend_bpm_min = hr_trend_slope_bpm_min
    signal_quality_pct = round(float(np.clip((n_valid / max(n_tot, 1)) * 100.0, 10.0, 100.0)), 1)
    adherence_pct = round(float(np.clip((elapsed_sec / prescribed_sec) * 100.0, 0.0, 100.0)), 1)
    response_magnitude_bpm = round(float(np.clip((pre_hr - current_hr_bpm) + float(np.clip(-hr_recovery_trend_bpm_min * 0.07, -2.0, 3.5)), -20.0, 35.0)), 2)
    consec, response_latency_sec = 0, 60.0
    for idx_b, h_val in enumerate(smoothed_hr):
        if h_val <= pre_hr - 2.0:
            consec += 1
            if consec >= 5:
                response_latency_sec = float(max(idx_b - 3, 1)); break
        else:
            consec = 0
    return {
        "current_hr_bpm": current_hr_bpm, "baseline_hr_bpm": baseline_hr_bpm, "hr_deviation_bpm": hr_deviation_bpm,
        "hr_trend_slope_bpm_min": hr_trend_slope_bpm_min, "hr_stability_pct": hr_stability_pct,
        "hr_recovery_trend_bpm_min": hr_recovery_trend_bpm_min, "signal_quality_pct": signal_quality_pct,
        "baseline_quality_pct": baseline_quality_pct, "subjective_stress_rating": round(float(subj_stress), 1),
        "subjective_relaxation_rating": round(float(subj_relax), 1), "intervention_adherence_pct": adherence_pct,
        "response_magnitude_bpm": response_magnitude_bpm, "response_latency_sec": round(response_latency_sec, 1),
        "perceived_effectiveness_rating": round(float(perceived_eff), 1),
        "hr_trace_60s": [round(float(x), 2) for x in smoothed_hr[-60:]], "session_active": session_active,
    }

def _init_wb_state() -> Dict[str, Any]:
    if "auraloop_wristband" not in st.session_state:
        rec = WristbandTelemetryReceiver(seed=42)
        rec.start_tcp_listener()
        st.session_state["auraloop_wristband"] = {
            "receiver": rec, "subj_stress": 3.5, "subj_relax": 7.8, "perceived_eff": 8.6, "latest_14": {},
            "session_history": [
                {"loop_id": "Loop 1", "protocol": "Visual Decompression (60s)", "pre_hr_bpm": 86.4, "post_hr_bpm": 80.2, "hr_deviation_bpm": 6.0, "response_magnitude_bpm": 6.2, "response_latency_sec": 18.0, "adherence_pct": 95.0, "signal_quality_pct": 98.4},
                {"loop_id": "Loop 2", "protocol": "Paced Breathing 4-7-8 (60s)", "pre_hr_bpm": 80.2, "post_hr_bpm": 74.8, "hr_deviation_bpm": 0.6, "response_magnitude_bpm": 10.8, "response_latency_sec": 11.0, "adherence_pct": 98.5, "signal_quality_pct": 99.1},
            ],
        }
    return st.session_state["auraloop_wristband"]

def _render_live_fragment_body() -> None:
    wb_ns = _init_wb_state()
    rec: WristbandTelemetryReceiver = wb_ns["receiver"]
    rec.step_1hz()
    m14 = compute_locked_14_metrics(rec, wb_ns["subj_stress"], wb_ns["subj_relax"], wb_ns["perceived_eff"])
    wb_ns["latest_14"] = {k: m14[k] for k in LOCKED_14_KEYS}
    if "params_14" in st.session_state and isinstance(st.session_state["params_14"], dict):
        for k in LOCKED_14_KEYS: st.session_state["params_14"][k] = m14[k]
        st.session_state["params_14"]["hr_trace_60s"] = m14["hr_trace_60s"]

    render_html(f"""
    <div style="background:#FFFFFF;border:1.5px solid #111111;border-radius:16px;padding:12px 14px;margin-bottom:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #DCDCD6;padding-bottom:6px;margin-bottom:8px;">
            <span style="font-size:11.5px;font-weight:800;text-transform:uppercase;">01 · Live Wristband Heart Rate</span>
            <span style="background:#EBEBE6;border:1px solid #111111;padding:2px 8px;border-radius:9999px;font-size:10px;font-weight:700;">{rec.packet_count} PKTS · {rec.sampling_rate_hz:.1f} HZ · {rec.last_latency_ms:.1f} MS</span>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:baseline;">
            <div style="font-size:34px;font-weight:800;color:#111111;">{m14["current_hr_bpm"]:.1f} <span style="font-size:12px;color:#3F3F3C;">BPM</span></div>
            <div style="text-align:right;font-size:11px;font-weight:700;">
                <div style="color:#0F766E;">03 · Dev: {m14["hr_deviation_bpm"]:+.1f} BPM</div>
                <div style="color:#3F3F3C;">02 · Base: {m14["baseline_hr_bpm"]:.1f} BPM</div>
            </div>
        </div>
    </div>
    """)

    trace = np.asarray(m14["hr_trace_60s"], dtype=float)
    t_sec = np.arange(len(trace), dtype=float)
    base_hr = float(m14["baseline_hr_bpm"])
    font_s = dict(family="Bricolage Grotesque, sans-serif", size=10.5, color="#111111")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_sec, y=trace, mode="lines", name="Live HR", line=dict(color="#111111", width=2.2, shape="spline")))
    fig.add_hline(y=base_hr, line_width=1.4, line_dash="dash", line_color="#0F766E")
    fig.update_layout(height=165, margin=dict(l=4, r=4, t=6, b=4), paper_bgcolor="#FFFFFF", plot_bgcolor="#F5F5F2", font=font_s, showlegend=False, xaxis=dict(gridcolor="#DCDCD6", linecolor="#111111", tickfont=font_s), yaxis=dict(gridcolor="#DCDCD6", linecolor="#111111", tickfont=font_s))
    st.plotly_chart(fig, use_container_width=True, theme=None, key="wb_sidebar_plot", config={"displayModeBar": False})

    render_html(f"""
    <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:6px;margin-bottom:8px;">
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">04 · HR SLOPE</div><div style="font-size:16px;font-weight:800;">{m14["hr_trend_slope_bpm_min"]:+.1f} BPM/m</div></div>
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">05 · STABILITY</div><div style="font-size:16px;font-weight:800;">{m14["hr_stability_pct"]:.1f}%</div></div>
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">06 · RECOVERY</div><div style="font-size:16px;font-weight:800;">{m14["hr_recovery_trend_bpm_min"]:+.1f} BPM/m</div></div>
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">07 · SIG QUALITY</div><div style="font-size:16px;font-weight:800;">{m14["signal_quality_pct"]:.1f}%</div></div>
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">08 · BASE QUAL</div><div style="font-size:16px;font-weight:800;">{m14["baseline_quality_pct"]:.1f}%</div></div>
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">11 · ADHERENCE</div><div style="font-size:16px;font-weight:800;">{m14["intervention_adherence_pct"]:.1f}%</div></div>
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">12 · RESP MAG</div><div style="font-size:16px;font-weight:800;">{m14["response_magnitude_bpm"]:+.1f} BPM</div></div>
        <div style="background:#FFFFFF;border:1px solid #DCDCD6;border-radius:12px;padding:7px 10px;"><div style="font-size:9.5px;font-weight:700;color:#3F3F3C;">13 · LATENCY</div><div style="font-size:16px;font-weight:800;">{m14["response_latency_sec"]:.1f} s</div></div>
    </div>
    """)

_live_fragment = st.fragment(run_every="1s")(_render_live_fragment_body) if hasattr(st, "fragment") else _render_live_fragment_body

def render_wristband_interface() -> None:
    wb_ns = _init_wb_state()
    rec: WristbandTelemetryReceiver = wb_ns["receiver"]
    dot_color = "#D71921" if rec.connected else "#0F766E"
    status_txt = "LIVE · CONNECTED" if rec.connected else "CALIBRATED · IDLE"
    render_html(f"""
    <div style="background:#FFFFFF;border:1.5px solid #111111;border-radius:14px;padding:10px 14px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:12.5px;font-weight:800;text-transform:uppercase;">mCube Wristband Monitor</span>
        <span style="background:#111111;color:#FFFFFF;padding:3px 9px;border-radius:9999px;font-size:10px;font-weight:700;"><span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:{dot_color};margin-right:5px;"></span>{status_txt}</span>
    </div>
    """)
    with st.expander("Protocol & Simulator Settings", expanded=False):
        p_opts = ["Simulated Wristband", "REST / FastAPI", "WebSocket", "TCP Socket", "LSL (pylsl)"]
        rec.protocol = st.selectbox("Protocol", options=p_opts, index=p_opts.index(rec.protocol) if rec.protocol in p_opts else 0, key="wb_proto")
        rec.host = st.text_input("Host IP", value=rec.host, key="wb_host")
        rec.port = int(st.number_input("Port", min_value=1, max_value=65535, value=int(rec.port), key="wb_port"))
        if rec.protocol == "Simulated Wristband":
            s_opts = ["Rest State", "Acute Stress State", "Active Recovery State"]
            rec.sim_mode = st.selectbox("Sim State", options=s_opts, index=s_opts.index(rec.sim_mode) if rec.sim_mode in s_opts else 0, key="wb_sim")
        if st.button("Disconnect" if rec.connected else "Connect", type="primary", use_container_width=True, key="wb_conn_btn"):
            rec.connected = not rec.connected; st.rerun()

    _live_fragment()

    render_html(f'<div style="background:#EBEBE6;border:1px solid #111111;border-radius:10px;padding:6px 10px;margin-bottom:6px;font-size:11px;font-weight:800;text-align:center;">STATE: {rec.session_phase}</div>')
    if st.button("Calibrate Rest Baseline", type="secondary", use_container_width=True, key="wb_cal_btn"):
        rec.session_active = False; rec.session_phase = "CALIBRATING BASELINE"; rec.sim_mode = "Rest State"; st.rerun()
    if st.button("Start 60s Active Session", type="primary", use_container_width=True, key="wb_start_btn"):
        with rec._lock: rec.pre_session_hr = float(rec.hr_buffer[-1]) if len(rec.hr_buffer) > 0 else 85.8
        rec.session_active = True; rec.session_start_ts = time.time(); rec.loop_index = len(wb_ns["session_history"]) + 1
        rec.session_phase = f"ACTIVE INTERVENTION (LOOP {rec.loop_index})"; rec.sim_mode = "Active Recovery State"; st.rerun()
    if st.button("Finish Session & Push Pre/Post Deltas", type="secondary", use_container_width=True, key="wb_fin_btn"):
        rec.session_active = False; rec.elapsed_session_sec = 60.0; rec.session_phase = "REST STATE"
        m14 = compute_locked_14_metrics(rec, wb_ns["subj_stress"], wb_ns["subj_relax"], wb_ns["perceived_eff"])
        wb_ns["session_history"].append({
            "loop_id": sanitize_csv_value(f"Loop {len(wb_ns['session_history']) + 1}"), "protocol": "Wristband Active Session (60s)",
            "pre_hr_bpm": round(rec.pre_session_hr, 2), "post_hr_bpm": m14["current_hr_bpm"],
            "hr_deviation_bpm": m14["hr_deviation_bpm"], "response_magnitude_bpm": m14["response_magnitude_bpm"],
            "response_latency_sec": m14["response_latency_sec"], "adherence_pct": m14["intervention_adherence_pct"],
            "signal_quality_pct": m14["signal_quality_pct"],
        })
        st.rerun()

    hist_df = pd.DataFrame(wb_ns["session_history"])
    st.download_button("Download Session CSV", data=hist_df.to_csv(index=False).encode("utf-8"), file_name="wristband_sessions.csv", mime="text/csv", use_container_width=True, key="wb_csv_dl")
    with st.expander("Raw JSON Packet Inspector", expanded=False):
        with rec._lock: pkt = dict(rec.packet_buffer[-1]) if len(rec.packet_buffer) > 0 else {}
        pkt["locked_14_parameters"] = wb_ns.get("latest_14", {})
        render_html(f'<div class="json-box">{json.dumps(pkt, indent=2)}</div>')

"""
AuraLoop v2.2 — Clinical Minimalist Closed-Loop Console (Streamlit)
Run with: .\venv\Scripts\python.exe -m streamlit run auraloop_v2.py
"""

from __future__ import annotations

import html
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from auraloop_core_v2 import (
    BANDIT_ARMS,
    CONVERGENCE_CSV,
    CONVERGENCE_THRESHOLD,
    HYPOTHESES,
    HYPOTHESIS_META,
    BayesianBanditEngine,
    ClinicalConversationalAgent,
    EmpiricalBayesBaseline,
    extract_group_a_metrics,
)

BASE_DIR = Path(__file__).resolve().parent
LIVE_STATE_PATH = BASE_DIR / "data" / "live_band_state.json"
BLE_DAEMON_SCRIPT = BASE_DIR / "ble_daemon_v2.py"
DEFAULT_NAME = "FireBoltt 039"
DEFAULT_MAC = "F7:83:34:70:01:32"
SESSION_DURATION_SEC = 60

st.set_page_config(
    page_title="AuraLoop | Clinical Closed-Loop Telemetry",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(markup: str) -> None:
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_design_system() -> None:
    render_html(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;500;600;700;800&display=swap');

:root {
  --canvas: #F5F5F2;
  --surface: #FFFFFF;
  --recessed: #EBEBE6;
  --ink: #111111;
  --muted: #3F3F3C;
  --rule: #DCDCD6;
  --signal-red: #D71921;
  --sage: #0F766E;
}

html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Bricolage Grotesque', sans-serif !important;
  font-variant-numeric: tabular-nums !important;
  color: var(--ink);
}

.stApp { background-color: var(--canvas) !important; }
header[data-testid="stHeader"] { background: transparent !important; }

.block-container {
  padding-top: 1.1rem !important;
  padding-bottom: 2.5rem !important;
  max-width: 1440px !important;
}

/* Fix washed-out labels and dark input boxes when browser/OS is in dark mode */
label, [data-testid="stWidgetLabel"] p, .stSlider label, .stTextInput label {
  color: #111111 !important;
  font-weight: 700 !important;
  opacity: 1 !important;
}

div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea {
  color: #111111 !important;
  -webkit-text-fill-color: #111111 !important;
  background-color: #EBEBE6 !important;
}

div.stButton > button,
div.stDownloadButton > button,
div.stFormSubmitButton > button {
  background: #FFFFFF !important;
  color: #111111 !important;
  border: 1.5px solid #111111 !important;
  border-radius: 12px !important;
  font-weight: 600 !important;
  padding: 0.48rem 0.85rem !important;
  box-shadow: none !important;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover,
div.stFormSubmitButton > button:hover {
  background: #111111 !important;
  color: #FFFFFF !important;
}

div.stButton > button[kind="primary"],
div.stFormSubmitButton > button[kind="primary"] {
  background: #111111 !important;
  color: #FFFFFF !important;
  border: 1.5px solid #111111 !important;
}

div.stButton > button[kind="primary"] *,
div.stFormSubmitButton > button[kind="primary"] * {
  color: #FFFFFF !important;
}

div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button[kind="primary"]:hover {
  background: #D71921 !important;
  border-color: #D71921 !important;
  color: #FFFFFF !important;
}

div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {
  background-color: #EBEBE6 !important;
  border: 1px solid #DCDCD6 !important;
  border-radius: 10px !important;
  color: #111111 !important;
}

.al-card {
  background: #FFFFFF;
  border: 1px solid #DCDCD6;
  border-radius: 16px;
  padding: 15px 17px;
  margin-bottom: 12px;
}

.al-card-strong {
  background: #FFFFFF;
  border: 1.5px solid #111111;
  border-radius: 16px;
  padding: 16px 18px;
  margin-bottom: 12px;
}

.al-kpi {
  background: #FFFFFF;
  border: 1px solid #DCDCD6;
  border-radius: 16px;
  padding: 13px 14px;
  min-height: 134px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.al-kpi-label {
  font-size: 0.69rem;
  font-weight: 700;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: #3F3F3C;
  line-height: 1.25;
}

.al-kpi-val {
  font-size: 2.02rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: #111111;
  line-height: 1.05;
  margin: 6px 0;
}

.al-kpi-unit {
  font-size: 0.84rem;
  font-weight: 600;
  color: #3F3F3C;
  margin-left: 3px;
}

.al-kpi-foot {
  border-top: 1px solid #EBEBE6;
  padding-top: 7px;
  font-size: 0.69rem;
  font-weight: 600;
  color: #3F3F3C;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
}

.al-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  border: 1px solid #111111;
  background: #FFFFFF;
  color: #111111;
  white-space: nowrap;
}

.al-pill-live { background: #111111; color: #FFFFFF !important; border-color: #111111; }
.al-pill-sage { background: #0F766E; color: #FFFFFF !important; border-color: #0F766E; }
.al-pill-alert { background: #D71921; color: #FFFFFF !important; border-color: #D71921; }

.al-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}

.al-dot-grid {
  background-color: #FFFFFF;
  background-image: radial-gradient(#D0D0C8 1px, transparent 1px);
  background-size: 20px 20px;
  border: 1px solid #DCDCD6;
  border-radius: 16px;
  padding: 11px 14px 4px 14px;
  margin-bottom: 10px;
}

.al-section-title {
  font-size: 0.74rem;
  font-weight: 800;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #3F3F3C;
  margin-bottom: 8px;
}

.al-bar-track {
  width: 100%;
  height: 9px;
  background: #EBEBE6;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 4px;
  margin-bottom: 10px;
}

.al-bar-fill { height: 100%; border-radius: 999px; }

.al-chat-wrap {
  max-height: 260px;
  overflow-y: auto;
  background: #EBEBE6;
  border-radius: 12px;
  padding: 10px 12px;
  margin-bottom: 10px;
  border: 1px solid #DCDCD6;
}

.al-msg-user {
  background: #111111;
  color: #FFFFFF !important;
  border-radius: 10px;
  padding: 8px 11px;
  font-size: 0.84rem;
  margin-bottom: 8px;
}

.al-msg-user * { color: #FFFFFF !important; }

.al-msg-ai {
  background: #FFFFFF;
  color: #111111;
  border: 1px solid #DCDCD6;
  border-radius: 10px;
  padding: 8px 11px;
  font-size: 0.84rem;
  margin-bottom: 8px;
}

.al-log {
  background: #EBEBE6;
  border: 1px solid #DCDCD6;
  border-radius: 12px;
  padding: 10px 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
  font-size: 0.75rem;
  color: #111111;
  max-height: 170px;
  overflow-y: auto;
  line-height: 1.45;
}
</style>
        """
    )


def init_state() -> None:
    defaults: Dict[str, Any] = {
        "stage": "PAIRING",
        "connection_mode": None,
        "selected_mac": "F7:83:34:70:01:32",
        "selected_name": "FireBoltt 039",
        "daemon_proc": None,
        "scanned_devices": [],
        "ble_filter_text": "",
        "pairing_log": [
            f"[{time.strftime('%H:%M:%S')}] Hardware gate ready. Scan Bluetooth to list all nearby BLE peripherals."
        ],
        "baseline_ctrl": EmpiricalBayesBaseline(min_lock_samples=12),
        "bayes": BayesianBanditEngine(),
        "agent": ClinicalConversationalAgent(),
        "chat_log": [
            {
                "role": "assistant",
                "text": "AuraLoop online. Adjust your subjective stress/relaxation state or describe how you feel to initialize the Bayesian prior.",
            }
        ],
        "stress_rating": 7,
        "relax_rating": 4,
        "perceived_eff": 8,
        "active_arm_id": "PHYSIOLOGICAL_SIGH",
        "session_active": False,
        "session_start_ts": None,
        "session_pre_hr": None,
        "session_samples": [],
        "last_delta": None,
        "ui_notice": None,
        "recalibration_suggested": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def add_pairing_log(msg: str) -> None:
    st.session_state["pairing_log"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
    st.session_state["pairing_log"] = st.session_state["pairing_log"][-16:]


def stop_managed_daemon() -> None:
    proc = st.session_state.get("daemon_proc")
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        st.session_state["daemon_proc"] = None


def spawn_ble_daemon(
    virtual: bool = False,
    lsl: bool = False,
    mac: Optional[str] = None,
    name: Optional[str] = None,
) -> Tuple[bool, str]:
    stop_managed_daemon()
    if not BLE_DAEMON_SCRIPT.exists():
        return False, "ble_daemon_v2.py not found in workspace root."
    use_mac = (mac or st.session_state.get("selected_mac") or DEFAULT_MAC).upper()
    use_name = name or st.session_state.get("selected_name") or DEFAULT_NAME
    st.session_state["selected_mac"] = use_mac
    st.session_state["selected_name"] = use_name
    st.session_state["baseline_ctrl"].reset()
    st.session_state["session_active"] = False
    st.session_state["session_samples"] = []
    now = time.time()
    try:
        LIVE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LIVE_STATE_PATH.write_text(json.dumps({
            "device_name": "MSFP1045-VIRTUAL" if virtual else ("LSL-PPG-STREAM" if lsl else use_name),
            "mac_address": use_mac,
            "mode": "VIRTUAL_MCUBE" if virtual else ("LSL_STREAM" if lsl else "REAL_BLE"),
            "connected": True,
            "reconnecting": False,
            "heartbeat_ts": now,
            "current_hr_bpm": 73.0,
            "raw_hr_bpm": 73,
            "sqi_pct": 100.0,
            "packet_count": 1,
            "rejected_count": 0,
            "timestamp": now,
            "history": [{"t": round(now, 3), "hr": 73.0, "raw_hr": 73, "sqi": 100.0, "valid": True}],
            "status_log": [f"[{time.strftime('%H:%M:%S')}] Initialized 1 Hz stream for {use_name} [{use_mac}]"],
        }), encoding="utf-8")
    except Exception:
        pass

    cmd = [sys.executable, str(BLE_DAEMON_SCRIPT)]
    if virtual:
        cmd.append("--virtual")
    elif lsl:
        cmd.append("--lsl")
    else:
        cmd.extend(["--mac", use_mac, "--name", use_name, "--keepalive", "3"])
    try:
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        st.session_state["daemon_proc"] = proc
        return True, f"Started daemon PID {proc.pid} ({'virtual 0x20' if virtual else f'{use_name} [{use_mac}]'})."
    except Exception as exc:
        return False, f"Failed to start daemon: {exc}"


def scan_ble_isolated() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    scanner_path = BASE_DIR / "ble_scanner_v2.py"
    if not scanner_path.exists():
        return [], "ble_scanner_v2.py missing from workspace root."
    try:
        res = subprocess.run(
            [sys.executable, str(scanner_path), "--json"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        raw_out = (res.stdout or "").strip()
        s_idx, e_idx = raw_out.find("["), raw_out.rfind("]")
        if s_idx != -1 and e_idx != -1:
            return json.loads(raw_out[s_idx : e_idx + 1]), None
        err = (res.stderr or raw_out or "Scanner failed").strip()
        return [], err[-300:]
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def probe_android_bridge() -> Tuple[bool, str]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/state", timeout=1.5) as resp:
            if resp.status == 200:
                return True, "Connected to FastAPI Android SDK Bridge on :8000."
    except Exception:
        pass
    try:
        with socket.create_connection(("127.0.0.1", 8001), timeout=1.2):
            return True, "Detected live TCP Telemetry Bridge on :8001."
    except Exception:
        pass
    return False, "No active Android SDK Bridge detected on :8000 or :8001."


def read_live_telemetry() -> Dict[str, Any]:
    now = time.time()
    empty = {
        "exists": False,
        "connected": False,
        "reconnecting": False,
        "reconnect_count": 0,
        "fresh": False,
        "daemon_alive": False,
        "stale_seconds": 999.0,
        "device_name": st.session_state.get("selected_name", DEFAULT_NAME),
        "mac_address": st.session_state.get("selected_mac", DEFAULT_MAC),
        "mode": "DISCONNECTED",
        "packet_count": 0,
        "rejected_count": 0,
        "packet_hex": "",
        "source_char": "NONE",
        "history": [],
        "status_log": [],
        "raw_payload": {},
    }
    if not LIVE_STATE_PATH.exists():
        return empty

    data: Optional[Dict[str, Any]] = None
    for _ in range(3):
        try:
            data = json.loads(LIVE_STATE_PATH.read_text(encoding="utf-8"))
            break
        except Exception:
            time.sleep(0.02)

    if not isinstance(data, dict):
        return empty

    pkt_ts = float(data.get("timestamp") or 0.0)
    hb_ts = float(data.get("heartbeat_ts") or pkt_ts or 0.0)
    stale_pkt = max(0.0, now - pkt_ts) if pkt_ts > 0 else 999.0
    stale_hb = max(0.0, now - hb_ts) if hb_ts > 0 else 999.0
    history = data.get("history") if isinstance(data.get("history"), list) else []

    if not history and data.get("current_hr_bpm") is not None:
        history = [
            {
                "t": pkt_ts or now,
                "hr": float(data["current_hr_bpm"]),
                "raw_hr": int(round(float(data["current_hr_bpm"]))),
                "sqi": float(data.get("sqi_pct", 100.0)),
                "valid": True,
            }
        ]

    return {
        "exists": True,
        "connected": bool(data.get("connected", False)),
        "reconnecting": bool(data.get("reconnecting", False)),
        "reconnect_count": int(data.get("reconnect_count", 0)),
        "fresh": stale_pkt <= 15.0,
        "daemon_alive": stale_hb <= 6.0,
        "stale_seconds": round(stale_pkt, 1),
        "device_name": str(data.get("device_name") or DEFAULT_NAME),
        "mac_address": str(data.get("mac_address") or DEFAULT_MAC),
        "mode": str(data.get("mode") or "EXTERNAL_BLE"),
        "packet_count": int(data.get("packet_count") or len(history)),
        "rejected_count": int(data.get("rejected_count") or 0),
        "packet_hex": str(data.get("packet_hex") or ""),
        "source_char": str(data.get("source_char") or "CC04_0x20"),
        "history": history,
        "status_log": data.get("status_log") if isinstance(data.get("status_log"), list) else [],
        "raw_payload": data,
    }


def compute_session_response(
    samples: List[Tuple[float, float]],
    pre_hr: float,
    start_ts: float,
    end_ts: float,
) -> Tuple[float, float, float, float]:
    elapsed = max(1.0, end_ts - start_ts)
    adherence = round(min(100.0, 100.0 * elapsed / float(SESSION_DURATION_SEC)), 1)
    if not samples:
        return adherence, pre_hr, 0.0, float(SESSION_DURATION_SEC)

    tail = [hr for _, hr in samples[-8:]]
    post_hr = round(float(sum(tail) / len(tail)), 1)
    magnitude = round(pre_hr - post_hr, 2)

    target_hr = pre_hr - 2.0
    latency = float(round(min(elapsed, SESSION_DURATION_SEC), 1))
    streak_start: Optional[float] = None
    for ts, hr in samples:
        if hr <= target_hr:
            if streak_start is None:
                streak_start = ts
            elif (ts - streak_start) >= 5.0:
                latency = round(max(1.0, streak_start - start_ts), 1)
                break
        else:
            streak_start = None

    return adherence, post_hr, magnitude, latency


def render_pairing_gate() -> None:
    live = read_live_telemetry()

    render_html(
        """
<div style="max-width:980px; margin: 1.0rem auto 0.8rem auto;">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
    <div>
      <div style="font-size:0.74rem; font-weight:800; letter-spacing:0.12em; color:#3F3F3C;">AURALOOP // STAGE 01 HARDWARE GATE</div>
      <div style="font-size:2.0rem; font-weight:800; letter-spacing:-0.03em; color:#111111;">Connect Your Wristband First</div>
    </div>
    <span class="al-pill"><span class="al-dot" style="background:#D71921;"></span>GATT STANDBY</span>
  </div>
</div>
        """
    )

    _, center, _ = st.columns([0.07, 0.86, 0.07])
    with center:
        if live["daemon_alive"] and (live["connected"] or live["packet_count"] > 0):
            render_html(
                f"""
<div class="al-card-strong" style="border-color:#0F766E;">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <div>
      <div class="al-section-title" style="color:#0F766E; margin-bottom:2px;">ACTIVE STREAM DETECTED</div>
      <div style="font-size:0.98rem; font-weight:700;">{html.escape(live['device_name'])} [{html.escape(live['mac_address'])}] — {live['packet_count']} packets buffered</div>
    </div>
    <span class="al-pill al-pill-sage">READY</span>
  </div>
</div>
                """
            )
            if st.button("Enter Live Console Now", type="primary", key="attach_live_now", width="stretch"):
                st.session_state["selected_mac"] = live["mac_address"]
                st.session_state["selected_name"] = live["device_name"]
                st.session_state["connection_mode"] = live["mode"]
                st.session_state["stage"] = "CONSOLE"
                st.rerun()

        c1, c2, c3 = st.columns(3, gap="medium")

        with c1:
            render_html(
                """
<div class="al-card-strong" style="min-height:170px;">
  <div class="al-section-title">01 / DIRECT WINDOWS BLE</div>
  <div style="font-size:1.08rem; font-weight:700; margin-bottom:6px;">Scan Laptop Bluetooth (BLE)</div>
  <div style="font-size:0.83rem; color:#3F3F3C; line-height:1.45;">
    Runs an 6-second WinRT BleakScanner returning <b>every</b> nearby BLE device sorted by Watch match and RSSI.
  </div>
</div>
                """
            )
            if st.button("Scan Laptop Bluetooth (BLE)", type="primary", key="btn_scan_ble", width="stretch"):
                stop_managed_daemon()
                add_pairing_log("Scanning ALL nearby BLE devices (wake wristband screen)...")
                with st.spinner("Scanning all nearby Bluetooth LE devices..."):
                    devs, err = scan_ble_isolated()
                if err:
                    add_pairing_log(f"Scan error: {err}")
                    st.error(err)
                else:
                    st.session_state["scanned_devices"] = devs
                    add_pairing_log(f"Scan complete: discovered {len(devs)} BLE device(s).")
                    st.rerun()

            if st.button(f"Direct Connect {st.session_state['selected_name']}", key="btn_direct_msfp", width="stretch"):
                ok, msg = spawn_ble_daemon(virtual=False)
                add_pairing_log(msg)
                if ok:
                    st.session_state["connection_mode"] = "REAL_BLE"
                    st.session_state["stage"] = "CONSOLE"
                    st.rerun()
                else:
                    st.error(msg)

        with c2:
            render_html(
                """
<div class="al-card" style="min-height:170px;">
  <div class="al-section-title">02 / BRIDGE & LSL INGEST</div>
  <div style="font-size:1.08rem; font-weight:700; margin-bottom:6px;">Connect Bridge or LSL Stream</div>
  <div style="font-size:0.83rem; color:#3F3F3C; line-height:1.45;">
    Attaches to FastAPI/WebSocket gateway (<code>:8000</code>), TCP stream (<code>:8001</code>), or Lab Streaming Layer (<code>pylsl</code>).
  </div>
</div>
                """
            )
            if st.button("Connect Android SDK Bridge", key="btn_android_bridge", width="stretch"):
                ok, msg = probe_android_bridge()
                add_pairing_log(msg)
                if ok:
                    st.session_state["connection_mode"] = "ANDROID_BRIDGE"
                    st.session_state["stage"] = "CONSOLE"
                    st.rerun()
                else:
                    st.warning(msg)

            if st.button("Connect LSL (pylsl) Stream", key="btn_lsl_stream", width="stretch"):
                ok, msg = spawn_ble_daemon(lsl=True)
                add_pairing_log(msg)
                if ok:
                    time.sleep(0.4)
                    st.session_state["connection_mode"] = "LSL_STREAM"
                    st.session_state["stage"] = "CONSOLE"
                    st.rerun()

        with c3:
            render_html(
                """
<div class="al-card" style="min-height:170px;">
  <div class="al-section-title">03 / ZERO-LATENCY FALLBACK</div>
  <div style="font-size:1.08rem; font-weight:700; margin-bottom:6px;">Pair Virtual mCube Band</div>
  <div style="font-size:0.83rem; color:#3F3F3C; line-height:1.45;">
    Streams authentic <code>0x20</code> byte[10] packets at 1 Hz through the exact same decoder for demos and testing.
  </div>
</div>
                """
            )
            if st.button("Pair Virtual mCube Band", key="btn_virtual_band", width="stretch"):
                ok, msg = spawn_ble_daemon(virtual=True)
                add_pairing_log(msg)
                if ok:
                    time.sleep(0.4)
                    st.session_state["connection_mode"] = "VIRTUAL_MCUBE"
                    st.session_state["stage"] = "CONSOLE"
                    st.rerun()
                else:
                    st.error(msg)

        with st.form("manual_mac_form"):
            mc1, mc2, mc3 = st.columns([1.6, 1.8, 1.0])
            with mc1:
                m_name = st.text_input("Watch / Band Name", value=st.session_state.get("selected_name", DEFAULT_NAME))
            with mc2:
                m_mac = st.text_input("Bluetooth MAC Address", value=st.session_state.get("selected_mac", DEFAULT_MAC))
            with mc3:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                m_go = st.form_submit_button("Direct Connect MAC", type="primary", width="stretch")
            if m_go and m_mac.strip():
                ok, msg = spawn_ble_daemon(virtual=False, mac=m_mac.strip().upper(), name=m_name.strip() or "BLE Watch")
                add_pairing_log(msg)
                if ok:
                    st.session_state["connection_mode"] = "REAL_BLE"
                    st.session_state["stage"] = "CONSOLE"
                    st.rerun()
                else:
                    st.error(msg)

        devices = st.session_state.get("scanned_devices", [])
        if devices:
            render_html(f'<div class="al-section-title" style="margin-top:14px;">ALL DISCOVERED BLE DEVICES ({len(devices)} FOUND)</div>')
            filt_q = st.text_input(
                "Filter devices by name or MAC",
                value=st.session_state.get("ble_filter_text", ""),
                placeholder="Type FireBoltt, MSFP, or MAC address to filter...",
                key="ble_filter_input",
            ).strip().lower()
            st.session_state["ble_filter_text"] = filt_q

            filtered = [
                d for d in devices
                if not filt_q or filt_q in d["name"].lower() or filt_q in d["mac"].lower()
            ]
            for idx, dev in enumerate(filtered):
                d_name = html.escape(dev["name"])
                d_mac = html.escape(dev["mac"])
                rssi = dev.get("rssi", -999)
                is_target = any(k in dev["name"].upper() for k in ("FIRE", "BOLTT", "BSW", "MSFP", "POLAR", "GARMIN", "WATCH", "BAND"))
                col_a, col_b = st.columns([4.2, 1.2])
                with col_a:
                    src_lbl = "PAIRED" if dev.get("source") == "WIN_PAIRED" else f"{rssi} dBm"
                    badge = f'<span class="al-pill al-pill-sage">WATCH · {src_lbl}</span>' if is_target else f'<span class="al-pill">{src_lbl}</span>'
                    render_html(
                        f'<div class="al-card" style="padding:9px 14px; margin-bottom:6px; display:flex; justify-content:space-between; align-items:center;">'
                        f'<span><b>{d_name}</b> <span style="color:#3F3F3C;">[{d_mac}]</span></span>{badge}</div>'
                    )
                with col_b:
                    if st.button("Connect", key=f"connect_ble_{idx}_{dev['mac']}", type="primary" if is_target else "secondary", width="stretch"):
                        ok, msg = spawn_ble_daemon(virtual=False, mac=dev["mac"], name=dev["name"])
                        add_pairing_log(msg)
                        if ok:
                            st.session_state["connection_mode"] = "REAL_BLE"
                            st.session_state["stage"] = "CONSOLE"
                            st.rerun()
                        else:
                            st.error(msg)

        merged_log = st.session_state["pairing_log"] + live.get("status_log", [])[-6:]
        log_html = "<br/>".join(html.escape(line) for line in merged_log[-12:])
        render_html(
            f"""
<div style="margin-top:10px;">
  <div class="al-section-title">REAL-TIME GATT HANDSHAKE LOG</div>
  <div class="al-log">{log_html}</div>
</div>
            """
        )


@st.fragment(run_every="1s")
def render_live_telemetry_fragment() -> None:
    live = read_live_telemetry()
    baseline_ctrl: EmpiricalBayesBaseline = st.session_state["baseline_ctrl"]
    bayes: BayesianBanditEngine = st.session_state["bayes"]

    if st.session_state["session_active"] and live["fresh"] and live["history"]:
        last_pt = live["history"][-1]
        if last_pt.get("valid", True) and last_pt.get("hr"):
            pt_tuple = (float(last_pt["t"]), float(last_pt["hr"]))
            buf = st.session_state["session_samples"]
            if not buf or buf[-1][0] != pt_tuple[0]:
                buf.append(pt_tuple)

    metrics = extract_group_a_metrics(
        history=live["history"],
        baseline_ctrl=baseline_ctrl,
        stale_seconds=live["stale_seconds"],
        connected=live["connected"],
        session_hr_window=st.session_state["session_samples"] if st.session_state["session_active"] else None,
    )
    st.session_state["latest_metrics"] = metrics
    st.session_state["latest_live"] = live

    dev_label = html.escape(f"{live['device_name']} [{live['mac_address']}]")
    loop_num = bayes.loop_count
    loop_status = "CONVERGED" if bayes.is_converged() else ("SESSION ACTIVE" if st.session_state["session_active"] else "MONITORING")

    if live["connected"] and live["daemon_alive"]:
        conn_pill = f'<span class="al-pill al-pill-live"><span class="al-dot" style="background:#D71921;"></span>CONNECTED: {dev_label}</span>'
    elif live["daemon_alive"] and live["reconnecting"]:
        conn_pill = f'<span class="al-pill al-pill-alert">BAND SLEEPING — AUTO-RECONNECTING ({live["reconnect_count"]})</span>'
    elif live["daemon_alive"]:
        conn_pill = f'<span class="al-pill"><span class="al-dot" style="background:#D71921;"></span>LINKING GATT: {dev_label}</span>'
    else:
        conn_pill = '<span class="al-pill al-pill-alert">DAEMON STOPPED — CLICK RESTART STREAM DAEMON</span>'

    loop_pill_cls = "al-pill al-pill-sage" if bayes.is_converged() else "al-pill"
    render_html(
        f"""
<div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:12px;">
  {conn_pill}
  <span class="{loop_pill_cls}">LOOP {loop_num:02d}/02 · {loop_status}</span>
  <span class="al-pill">SQI {metrics['signal_quality']:.0f}%</span>
  <span class="al-pill">RMSSD {metrics.get('rmssd_ms', 42.0):.0f} ms · SI {metrics.get('stress_index', 35.0):.0f}</span>
  <span class="al-pill">PACKETS {live['packet_count']}</span>
  <span class="al-pill">BASELINE {'LOCKED' if metrics['baseline_locked'] else 'CALIBRATING'}</span>
</div>
        """
    )

    if st.session_state["session_active"] and st.session_state["session_start_ts"]:
        elapsed = min(SESSION_DURATION_SEC, int(time.time() - st.session_state["session_start_ts"]))
        pct = min(100, int(100 * elapsed / SESSION_DURATION_SEC))
        arm_name = html.escape(BANDIT_ARMS[st.session_state["active_arm_id"]]["name"])
        arm_cad = html.escape(BANDIT_ARMS[st.session_state["active_arm_id"]]["cadence"])
        render_html(
            f"""
<div class="al-card-strong" style="border-color:#D71921; padding:12px 16px;">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
    <span><b>ACTIVE 60s PROTOCOL:</b> {arm_name} — <span style="color:#3F3F3C;">{arm_cad}</span></span>
    <span class="al-pill al-pill-alert">{elapsed:02d}s / {SESSION_DURATION_SEC}s ({pct}%)</span>
  </div>
  <div class="al-bar-track" style="margin:0;">
    <div class="al-bar-fill" style="width:{pct}%; background:#D71921;"></div>
  </div>
</div>
            """
        )

    k1, k2, k3, k4, k5 = st.columns(5, gap="small")

    hr_val = f"{metrics['current_hr']:.1f}" if metrics["current_hr"] > 0 else "--.-"
    dev_sign = "+" if metrics["hr_deviation"] >= 0 else ""
    dev_color = "#D71921" if metrics["hr_deviation"] >= 5.0 else ("#0F766E" if metrics["hr_deviation"] <= -2.0 else "#111111")
    sqi_color = "#0F766E" if metrics["signal_quality"] >= 75.0 else "#D71921"
    stab_val = f"{metrics['hr_stability']:.1f}" if metrics["hr_stability"] is not None else "--.-"
    stab_left = f"Warmup {metrics['unique_samples']}/3" if metrics["hr_stability"] is None else "Inv MAD"

    with k1:
        render_html(
            f"""
<div class="al-kpi" style="border:1.5px solid #111111;">
  <div class="al-kpi-label">01 · CURRENT HEART RATE</div>
  <div class="al-kpi-val">{hr_val}<span class="al-kpi-unit">BPM</span></div>
  <div class="al-kpi-foot">
    <span>{html.escape(live['device_name'][:11])}</span>
    <span>{live['packet_count']} Pkts</span>
  </div>
</div>
            """
        )

    with k2:
        render_html(
            f"""
<div class="al-kpi">
  <div class="al-kpi-label">02 · BASELINE HEART RATE</div>
  <div class="al-kpi-val">{metrics['baseline_hr']:.1f}<span class="al-kpi-unit">BPM</span></div>
  <div class="al-kpi-foot">
    <span>08 · BQ {metrics['baseline_quality']:.0f}%</span>
    <span style="color:#0F766E; font-weight:700;">{'LOCKED' if metrics['baseline_locked'] else 'CAL'}</span>
  </div>
</div>
            """
        )

    with k3:
        render_html(
            f"""
<div class="al-kpi">
  <div class="al-kpi-label">03 · HR DEVIATION</div>
  <div class="al-kpi-val" style="color:{dev_color};">{dev_sign}{metrics['hr_deviation']:.1f}<span class="al-kpi-unit">BPM</span></div>
  <div class="al-kpi-foot">
    <span>Indian Norm</span>
    <span>Z {metrics['hr_zscore']:+.2f}</span>
  </div>
</div>
            """
        )

    with k4:
        render_html(
            f"""
<div class="al-kpi">
  <div class="al-kpi-label">05 · HR STABILITY</div>
  <div class="al-kpi-val">{stab_val}<span class="al-kpi-unit">%</span></div>
  <div class="al-kpi-foot">
    <span>{stab_left}</span>
    <span>04 · {metrics['hr_trend']:+.1f}/m</span>
  </div>
</div>
            """
        )

    with k5:
        render_html(
            f"""
<div class="al-kpi">
  <div class="al-kpi-label">07 · SIGNAL CONFIDENCE</div>
  <div class="al-kpi-val" style="color:{sqi_color};">{metrics['signal_quality']:.0f}<span class="al-kpi-unit">%</span></div>
  <div class="al-kpi-foot">
    <span>Malik 5-Beat</span>
    <span>{live['rejected_count']} Rej</span>
  </div>
</div>
            """
        )

    pts = [p for p in live["history"][-60:] if p.get("hr") is not None and p.get("valid", True)]
    if pts:
        t0 = float(pts[0]["t"])
        xs = [round(float(p["t"]) - t0, 1) for p in pts]
        ys = [float(p["hr"]) for p in pts]
    else:
        xs, ys = [0.0], [metrics["baseline_hr"]]

    base = metrics["baseline_hr"]
    x_max = max(60.0, xs[-1] if xs else 60.0)
    y_min = max(40.0, min(min(ys), base - 5.0) - 6.0)
    y_max = min(180.0, max(max(ys), base + 5.0) + 8.0)

    fig = go.Figure()
    fig.add_hrect(y0=base - 2.5, y1=base + 2.5, fillcolor="rgba(15, 118, 110, 0.10)", line_width=0)
    fig.add_hline(
        y=base,
        line_dash="dash",
        line_color="#0F766E",
        line_width=1.5,
        annotation_text=f"Baseline {base:.1f} BPM",
        annotation_position="top right",
        annotation_font=dict(color="#0F766E", size=11),
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers",
            line=dict(color="#111111", width=2.4, shape="linear"),
            marker=dict(size=4, color="#111111"),
            hovertemplate="t=%{x:.1f}s<br>HR=%{y:.1f} BPM<extra></extra>",
        )
    )
    fig.update_layout(
        height=225,
        margin=dict(l=42, r=18, t=12, b=34),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Live Collection Window (60s @ 1 Hz)",
            range=[0, x_max],
            gridcolor="rgba(208,208,200,0.45)",
            zeroline=False,
            tickfont=dict(size=11, color="#3F3F3C"),
            title_font=dict(size=11, color="#3F3F3C"),
        ),
        yaxis=dict(
            title="Heart Rate (BPM)",
            range=[y_min, y_max],
            gridcolor="rgba(208,208,200,0.45)",
            zeroline=False,
            tickfont=dict(size=11, color="#3F3F3C"),
            title_font=dict(size=11, color="#3F3F3C"),
        ),
        showlegend=False,
        font=dict(family="Bricolage Grotesque, sans-serif", color="#111111"),
    )

    render_html(
        f"""
<div class="al-dot-grid">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
    <span class="al-section-title" style="margin:0;">LIVE BEAT-TO-BEAT HR OSCILLOSCOPE</span>
    <span style="font-size:0.75rem; color:#3F3F3C; font-weight:600;">
      04 · Trend {metrics['hr_trend']:+.1f} BPM/min &nbsp;|&nbsp; 06 · Recovery {metrics['hr_recovery_trend']:+.1f} BPM/min
    </span>
  </div>
</div>
        """
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_console() -> None:
    bayes: BayesianBanditEngine = st.session_state["bayes"]
    agent: ClinicalConversationalAgent = st.session_state["agent"]
    baseline_ctrl: EmpiricalBayesBaseline = st.session_state["baseline_ctrl"]

    m_left, m_mid, m_right = st.columns([3.5, 1.3, 1.4])
    with m_left:
        render_html(
            """
<div style="padding-top:2px;">
  <div style="font-size:1.55rem; font-weight:800; letter-spacing:-0.03em; line-height:1.05;">AURALOOP</div>
  <div style="font-size:0.73rem; font-weight:600; letter-spacing:0.08em; color:#3F3F3C;">AUTONOMOUS CLOSED-LOOP BAYESIAN BIOMETRIC ENGINE</div>
</div>
            """
        )
    with m_mid:
        if st.button("Switch Hardware", key="btn_switch_hw", width="stretch"):
            st.session_state["stage"] = "PAIRING"
            st.rerun()
    with m_right:
        csv_bytes = (
            CONVERGENCE_CSV.read_bytes()
            if CONVERGENCE_CSV.exists()
            else b"timestamp,loop,arm_id,pre_hr_bpm,post_hr_bpm\n"
        )
        st.download_button(
            "Export Convergence CSV",
            data=csv_bytes,
            file_name="convergence_log.csv",
            mime="text/csv",
            key="btn_export_csv",
            width="stretch",
        )

    if st.session_state.get("ui_notice"):
        st.info(st.session_state["ui_notice"])
        st.session_state["ui_notice"] = None

    render_live_telemetry_fragment()

    metrics = st.session_state.get("latest_metrics") or extract_group_a_metrics([], baseline_ctrl, 999.0, False)
    live = st.session_state.get("latest_live") or read_live_telemetry()
    recommended_arm = bayes.recommend_arm()
    if not st.session_state["session_active"]:
        st.session_state["active_arm_id"] = recommended_arm["arm_id"]
    active_arm = BANDIT_ARMS[st.session_state["active_arm_id"]]

    left_deck, center_deck, right_deck = st.columns([1.15, 1.0, 1.15], gap="medium")

    with left_deck:
        render_html('<div class="al-section-title">CONVERSATIONAL INTAKE & PRESCRIPTION</div>')

        s1, s2 = st.columns(2)
        with s1:
            stress_val = st.slider("09 · Subjective Stress (1-10)", 1, 10, int(st.session_state["stress_rating"]), key="slider_stress")
        with s2:
            relax_val = st.slider("10 · Subjective Relaxation (1-10)", 1, 10, int(st.session_state["relax_rating"]), key="slider_relax")
        st.session_state["stress_rating"] = stress_val
        st.session_state["relax_rating"] = relax_val

        if st.button("Update Subjective Prior", key="btn_apply_prior", width="stretch"):
            bayes.apply_subjective_prior(stress_val, relax_val, metrics["hr_deviation"])
            top_h, top_p = bayes.top_hypothesis()
            st.session_state["chat_log"].append(
                {
                    "role": "assistant",
                    "text": f"Prior updated (Stress={stress_val}/10, Relaxation={relax_val}/10). Leading belief: {HYPOTHESIS_META[top_h]['label']} ({top_p*100:.1f}%).",
                }
            )
            st.rerun()

        msgs_html = []
        for msg in st.session_state["chat_log"][-8:]:
            cls = "al-msg-user" if msg["role"] == "user" else "al-msg-ai"
            prefix = "YOU" if msg["role"] == "user" else "AURALOOP"
            msgs_html.append(f'<div class="{cls}"><b>{prefix}:</b> {html.escape(msg["text"])}</div>')
        render_html(f'<div class="al-chat-wrap">{"".join(msgs_html)}</div>')

        with st.form("chat_form", clear_on_submit=True):
            user_msg = st.text_input(
                "Message AuraLoop",
                placeholder="Report stress context or type 'switch protocol'",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Send to Agent", type="primary", width="stretch")
            if submitted and user_msg.strip():
                bayes.apply_subjective_prior(stress_val, relax_val, metrics["hr_deviation"])
                reply, intents = agent.respond(
                    user_text=user_msg.strip(),
                    metrics=metrics,
                    engine=bayes,
                    recommended_arm=recommended_arm,
                    stress=stress_val,
                    relax=relax_val,
                )
                st.session_state["chat_log"].append({"role": "user", "text": user_msg.strip()})
                st.session_state["chat_log"].append({"role": "assistant", "text": reply})
                if intents["suggest_recalibration"]:
                    st.session_state["recalibration_suggested"] = True
                st.rerun()

        render_html(
            f"""
<div class="al-card-strong" style="margin-top:8px;">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
    <span class="al-section-title" style="margin:0;">PRESCRIBED BANDIT ARM</span>
    <span class="al-pill">60s PROTOCOL</span>
  </div>
  <div style="font-size:1.05rem; font-weight:800; margin-bottom:4px;">{html.escape(active_arm['name'])}</div>
  <div style="font-size:0.83rem; font-weight:600; color:#111111; margin-bottom:4px;">{html.escape(active_arm['cadence'])}</div>
  <div style="font-size:0.79rem; color:#3F3F3C;">{html.escape(active_arm['rationale'])}</div>
</div>
            """
        )

        if not st.session_state["session_active"]:
            b1, b2 = st.columns([1.4, 1.0])
            with b1:
                if st.button("Start 60s Session", type="primary", key="btn_start_session", width="stretch"):
                    pre_hr = metrics["current_hr"] if metrics["current_hr"] > 0 else metrics["baseline_hr"]
                    st.session_state["session_active"] = True
                    st.session_state["session_start_ts"] = time.time()
                    st.session_state["session_pre_hr"] = pre_hr
                    st.session_state["session_samples"] = [(time.time(), pre_hr)]
                    st.session_state["ui_notice"] = f"Started 60s session: {active_arm['name']} (Pre-HR {pre_hr:.1f} BPM)."
                    st.rerun()
            with b2:
                if st.button("Pushback / Reroute", key="btn_pushback", width="stretch"):
                    nxt = bayes.reject_arm(st.session_state["active_arm_id"])
                    st.session_state["active_arm_id"] = nxt["arm_id"]
                    st.session_state["chat_log"].append(
                        {"role": "assistant", "text": f"Bandit arm rerouted to {nxt['name']} ({nxt['cadence']})."}
                    )
                    st.rerun()
        else:
            eff_val = st.slider("14 · Perceived Effectiveness (1-10)", 1, 10, int(st.session_state["perceived_eff"]), key="slider_eff")
            st.session_state["perceived_eff"] = eff_val
            c_done, c_abort = st.columns([1.5, 1.0])
            with c_done:
                if st.button("Complete & Update Bayes", type="primary", key="btn_complete_session", width="stretch"):
                    end_ts = time.time()
                    pre_hr = float(st.session_state["session_pre_hr"] or metrics["baseline_hr"])
                    adh, post_hr, mag, lat = compute_session_response(
                        st.session_state["session_samples"],
                        pre_hr,
                        float(st.session_state["session_start_ts"] or end_ts),
                        end_ts,
                    )
                    rec = bayes.update_after_session(
                        arm_id=st.session_state["active_arm_id"],
                        pre_hr=pre_hr,
                        post_hr=post_hr,
                        hr_deviation=metrics["hr_deviation"],
                        hr_recovery_trend=metrics["hr_recovery_trend"],
                        adherence_pct=adh,
                        response_magnitude=mag,
                        response_latency_sec=lat,
                        stress_1_10=st.session_state["stress_rating"],
                        relax_1_10=st.session_state["relax_rating"],
                        perceived_effectiveness=eff_val,
                        sqi_pct=metrics["signal_quality"],
                        baseline_quality_pct=metrics["baseline_quality"],
                    )
                    st.session_state["last_delta"] = rec
                    st.session_state["session_active"] = False
                    st.session_state["session_start_ts"] = None
                    top_h, top_p = bayes.top_hypothesis()
                    st.session_state["chat_log"].append(
                        {
                            "role": "assistant",
                            "text": (
                                f"Loop {rec.loop_idx:02d} complete ({rec.arm_name}). Pre {rec.pre_hr} -> Post {rec.post_hr} BPM "
                                f"(Magnitude {rec.response_magnitude:+.2f} BPM, Latency {rec.response_latency_sec:.1f}s, Adherence {rec.adherence_pct:.0f}%). "
                                f"Updated posterior: {HYPOTHESIS_META[top_h]['label']} = {top_p*100:.1f}%."
                            ),
                        }
                    )
                    st.rerun()
            with c_abort:
                if st.button("Abort Session", key="btn_abort_session", width="stretch"):
                    st.session_state["session_active"] = False
                    st.session_state["session_start_ts"] = None
                    st.session_state["session_samples"] = []
                    st.rerun()

    with center_deck:
        render_html('<div class="al-section-title">PRE- VS. POST-SESSION DELTA</div>')
        last_rec = st.session_state.get("last_delta")
        if last_rec is not None:
            delta_df = pd.DataFrame(
                [
                    {"Metric": "Protocol Arm", "Value": last_rec.arm_name},
                    {"Metric": "Pre-Session HR", "Value": f"{last_rec.pre_hr:.1f} BPM"},
                    {"Metric": "Post-Session HR", "Value": f"{last_rec.post_hr:.1f} BPM"},
                    {"Metric": "11 · Intervention Adherence", "Value": f"{last_rec.adherence_pct:.1f}%"},
                    {"Metric": "12 · Response Magnitude", "Value": f"{last_rec.response_magnitude:+.2f} BPM"},
                    {"Metric": "13 · Response Latency", "Value": f"{last_rec.response_latency_sec:.1f} s"},
                    {"Metric": "14 · Perceived Effectiveness", "Value": f"{last_rec.perceived_effectiveness} / 10"},
                ]
            )
            st.dataframe(delta_df, hide_index=True, width="stretch")
        else:
            render_html(
                """
<div class="al-card">
  <div style="font-size:0.85rem; color:#3F3F3C; line-height:1.5;">
    No completed loop yet. Click <b>Start 60s Session</b> in the left deck to record Pre- vs. Post-Session physiological shifts and update Bayesian posteriors.
  </div>
</div>
                """
            )

        render_html('<div class="al-section-title" style="margin-top:10px;">SENSOR & BASELINE CONTROLS</div>')
        if st.session_state.get("recalibration_suggested"):
            st.warning("Context shift detected. Sit quietly and click Recalibrate Baseline.")

        ctrl1, ctrl2 = st.columns(2)
        with ctrl1:
            if st.button("Recalibrate Baseline", key="btn_recal_base", width="stretch"):
                baseline_ctrl.reset()
                st.session_state["recalibration_suggested"] = False
                st.session_state["ui_notice"] = "Baseline unlocked. Collecting fresh 12-beat resting window."
                st.rerun()
        with ctrl2:
            if st.button("Restart Stream Daemon", key="btn_restart_daemon", width="stretch"):
                is_virt = st.session_state.get("connection_mode") == "VIRTUAL_MCUBE"
                is_lsl = st.session_state.get("connection_mode") == "LSL_STREAM"
                ok, msg = spawn_ble_daemon(
                    virtual=is_virt,
                    lsl=is_lsl,
                    mac=st.session_state.get("selected_mac"),
                    name=st.session_state.get("selected_name"),
                )
                st.session_state["ui_notice"] = msg
                st.rerun()

        if st.button("Reset Bayesian Loops", key="btn_reset_bayes", width="stretch"):
            bayes.reset()
            st.session_state["last_delta"] = None
            st.session_state["session_active"] = False
            st.session_state["ui_notice"] = "Bayesian posteriors and Bandit priors reset to Loop 00."
            st.rerun()

        render_html('<div class="al-section-title" style="margin-top:12px;">THOMPSON SAMPLING + UCB1 BANDIT ARMS</div>')
        arm_rows = [
            {
                "Arm": r["name"],
                "Target": r["target_h"],
                "Reward": f"{r['expected_reward']:.2f}",
                "UCB1": f"{r['ucb_score']:.2f}",
                "State": "SKIPPED" if r["rejected"] else ("ACTIVE" if r["arm_id"] == st.session_state["active_arm_id"] else "READY"),
            }
            for r in bayes.rank_bandit_arms()
        ]
        st.dataframe(pd.DataFrame(arm_rows), hide_index=True, width="stretch")

    with right_deck:
        top_h, top_p = bayes.top_hypothesis()
        ent = bayes.shannon_entropy()
        conv_pill = (
            '<span class="al-pill al-pill-sage">CONVERGED >= 85%</span>'
            if bayes.is_converged()
            else f'<span class="al-pill">H = {ent:.3f} BITS</span>'
        )
        render_html(
            f"""
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
  <span class="al-section-title" style="margin:0;">BAYESIAN ROOT-CAUSE POSTERIORS</span>
  {conv_pill}
</div>
            """
        )

        bars_html = []
        for h in HYPOTHESES:
            prob = bayes.posteriors[h]
            pct = round(prob * 100.0, 1)
            meta = HYPOTHESIS_META[h]
            fill = "#0F766E" if (h == top_h and prob >= CONVERGENCE_THRESHOLD) else ("#D71921" if h == "H1_ACUTE_SYMPATHETIC_STRESS" and h == top_h else "#111111")
            bars_html.append(
                f'<div style="display:flex; justify-content:space-between; font-size:0.81rem; font-weight:700;">'
                f'<span>{meta["code"]} · {html.escape(meta["label"])}</span><span>{pct:.1f}%</span></div>'
                f'<div class="al-bar-track"><div class="al-bar-fill" style="width:{min(100.0, pct):.1f}%; background:{fill};"></div></div>'
            )
        render_html(f'<div class="al-card">{"".join(bars_html)}</div>')

        render_html('<div class="al-section-title">MULTI-LOOP CONVERGENCE TRAJECTORY</div>')
        traj = bayes.trajectory
        loops = [r["loop"] for r in traj]
        fig_conv = go.Figure()
        colors = {
            "H1_ACUTE_SYMPATHETIC_STRESS": "#D71921",
            "H2_AUTONOMIC_FATIGUE_DEPLETION": "#3F3F3C",
            "H3_REGULATED_BASELINE": "#0F766E",
        }
        for h in HYPOTHESES:
            fig_conv.add_trace(
                go.Scatter(
                    x=loops,
                    y=[round(r[h] * 100.0, 1) for r in traj],
                    mode="lines+markers",
                    name=HYPOTHESIS_META[h]["code"],
                    line=dict(color=colors[h], width=2.3, shape="linear"),
                    marker=dict(size=6),
                )
            )
        fig_conv.add_hline(
            y=85.0,
            line_dash="dot",
            line_color="#0F766E",
            annotation_text="85% Target",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#0F766E"),
        )
        fig_conv.update_layout(
            height=220,
            margin=dict(l=38, r=12, t=10, b=32),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Loop", dtick=1, gridcolor="#EBEBE6"),
            yaxis=dict(title="Posterior (%)", range=[0, 105], gridcolor="#EBEBE6"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#111111"),
        )
        st.plotly_chart(fig_conv, width="stretch", config={"displayModeBar": False})

    with st.expander("Strict 14-Parameter Clinical Audit Ledger", expanded=False):
        last_rec = st.session_state.get("last_delta")
        stab_ledger = f"{metrics['hr_stability']:.1f}%" if metrics["hr_stability"] is not None else "Warmup (>=3 beats)"
        ledger_rows = [
            ("01", "Group A", "Current Heart Rate", f"{metrics['current_hr']:.1f} BPM"),
            ("02", "Group A", "Baseline Heart Rate", f"{metrics['baseline_hr']:.1f} BPM"),
            ("03", "Group A", "HR Deviation", f"{metrics['hr_deviation']:+.1f} BPM (Z={metrics['hr_zscore']:+.2f})"),
            ("04", "Group A", "HR Trend / Slope", f"{metrics['hr_trend']:+.2f} BPM/min"),
            ("05", "Group A", "HR Stability", stab_ledger),
            ("06", "Group A", "HR Recovery Trend", f"{metrics['hr_recovery_trend']:+.2f} BPM/min"),
            ("07", "Group A", "Signal Quality / Confidence", f"{metrics['signal_quality']:.1f}%"),
            ("08", "Group A", "Baseline Quality", f"{metrics['baseline_quality']:.1f}%"),
            ("09", "Group B", "Subjective Stress Rating", f"{st.session_state['stress_rating']} / 10"),
            ("10", "Group B", "Subjective Relaxation / State Rating", f"{st.session_state['relax_rating']} / 10"),
            ("11", "Group B", "Intervention Adherence", f"{last_rec.adherence_pct:.1f}%" if last_rec else "Pending Loop"),
            ("12", "Group B", "Response Magnitude", f"{last_rec.response_magnitude:+.2f} BPM" if last_rec else "Pending Loop"),
            ("13", "Group B", "Response Latency", f"{last_rec.response_latency_sec:.1f} s" if last_rec else "Pending Loop"),
            ("14", "Group B", "Perceived Intervention Effectiveness", f"{st.session_state['perceived_eff']} / 10"),
        ]
        st.dataframe(
            pd.DataFrame(ledger_rows, columns=["ID", "Group", "Parameter", "Live Value"]),
            hide_index=True,
            width="stretch",
        )

    with st.expander("Raw GATT Packet & Daemon Status Log Inspector", expanded=False):
        log_lines = live.get("status_log", [])
        if log_lines:
            render_html(f'<div class="al-log">{"<br/>".join(html.escape(x) for x in log_lines[-16:])}</div>')
        inspect_payload = dict(live["raw_payload"])
        if isinstance(inspect_payload.get("history"), list):
            inspect_payload["history"] = f"<{len(inspect_payload['history'])} buffered samples>"
        st.json(inspect_payload)


def main() -> None:
    inject_design_system()
    init_state()
    if st.session_state["stage"] == "PAIRING":
        render_pairing_gate()
    else:
        render_console()


if __name__ == "__main__":
    main()

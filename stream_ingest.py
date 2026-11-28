"""
stream_ingest.py — Multi-protocol real-time telemetry hub supporting:
1. FastAPI REST (POST /ingest)
2. WebSocket (WS /ws/telemetry)
3. Local TCP JSON Socket listener (TCP :8001)
4. Optional non-blocking pylsl inlet listener
5. O(1) collections.deque(maxlen=300) ring buffer + Synthetic Wristband Streamer
"""
from __future__ import annotations
import json, math, socket, threading, time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional
import numpy as np
from extractor import extract_14_parameters

try:
    import pylsl  # type: ignore
    HAS_PYLSL = True
except Exception:
    pylsl = None
    HAS_PYLSL = False

class MultiProtocolStreamHub:
    def __init__(self, tcp_port: int = 8001, auto_start_daemons: bool = False, seed: int = 42) -> None:
        self.tcp_port = int(tcp_port)
        self.rng = np.random.default_rng(seed)
        self._lock = threading.RLock()

        # O(1) Ring Buffers (maxlen=300)
        self.hr_ring: Deque[float] = deque(maxlen=300)
        self.ts_ring: Deque[float] = deque(maxlen=300)
        self.resting_hr_ring: Deque[float] = deque(maxlen=120)
        self.packet_ring: Deque[Dict[str, Any]] = deque(maxlen=300)

        # Subjective & Session state (Group B parameters)
        self.pre_session_hr: float = 86.4
        self.subjective_stress_rating: float = 3.5
        self.subjective_relaxation_rating: float = 7.8
        self.completed_duration_sec: float = 60.0
        self.prescribed_duration_sec: float = 60.0
        self.protocol_compliant: bool = True
        self.perceived_effectiveness_rating: float = 8.6
        self.synthetic_state: str = "recovery"
        self.active_protocol: str = "REST /ingest"

        self._seed_initial_windows()
        if auto_start_daemons:
            self.start_tcp_listener()
            self.start_lsl_listener()

    def _seed_initial_windows(self) -> None:
        now = time.time()
        # 30s resting baseline calibration window (~74.2 BPM with low dispersion)
        rest_series = 74.2 + 1.1 * np.sin(np.linspace(0, 4.0 * np.pi, 30)) + self.rng.normal(0.0, 0.45, size=30)
        # 60s active intervention recovery window (decelerating from 86.4 BPM to 75.8 BPM)
        t = np.arange(60, dtype=float)
        decay_curve = 75.4 + 11.0 * np.exp(-t / 18.0) + 1.4 * np.sin(2.0 * np.pi * (t / 12.0)) + self.rng.normal(0.0, 0.35, size=60)

        with self._lock:
            self.resting_hr_ring.clear()
            self.hr_ring.clear()
            self.ts_ring.clear()
            for r in rest_series:
                self.resting_hr_ring.append(round(float(r), 2))
            for i, h in enumerate(decay_curve):
                self.hr_ring.append(round(float(h), 2))
                self.ts_ring.append(now - (59 - i))
            self.pre_session_hr = round(float(decay_curve[0]), 2)

    def simulate_state_window(
        self,
        state: str = "recovery",
        subjective_stress: Optional[float] = None,
        subjective_relax: Optional[float] = None,
        adherence_pct: float = 98.0,
        perceived_eff: float = 8.8,
    ) -> Dict[str, Any]:
        """Generate realistic 60s synthetic wristband HR window for Rest, Stress, or Recovery."""
        now = time.time()
        t = np.arange(60, dtype=float)
        st_mode = state.strip().lower()

        if st_mode == "stress":
            pre_hr = 81.0
            trace = 81.0 + 0.16 * t + 2.2 * np.sin(2.0 * np.pi * (t / 9.0)) + self.rng.normal(0.0, 0.75, size=60)
            s_val = subjective_stress if subjective_stress is not None else 8.2
            r_val = subjective_relax if subjective_relax is not None else 3.0
        elif st_mode == "rest":
            pre_hr = 74.5
            trace = 74.2 + 1.2 * np.sin(2.0 * np.pi * (t / 14.0)) + self.rng.normal(0.0, 0.35, size=60)
            s_val = subjective_stress if subjective_stress is not None else 2.5
            r_val = subjective_relax if subjective_relax is not None else 8.4
        else:
            pre_hr = 86.4
            trace = 75.2 + 11.2 * np.exp(-t / 16.5) + 1.3 * np.sin(2.0 * np.pi * (t / 13.0)) + self.rng.normal(0.0, 0.35, size=60)
            s_val = subjective_stress if subjective_stress is not None else 3.2
            r_val = subjective_relax if subjective_relax is not None else 8.1

        with self._lock:
            self.synthetic_state = st_mode
            self.pre_session_hr = round(float(pre_hr), 2)
            self.subjective_stress_rating = float(s_val)
            self.subjective_relaxation_rating = float(r_val)
            self.completed_duration_sec = 60.0 * (float(adherence_pct) / 100.0)
            self.perceived_effectiveness_rating = float(perceived_eff)
            self.hr_ring.clear()
            self.ts_ring.clear()
            for i, h in enumerate(trace):
                self.hr_ring.append(round(float(h), 2))
                self.ts_ring.append(now - (59 - i))

        return self.get_14_parameters()

    def ingest_packet(
        self,
        device_name: str,
        current_hr_bpm: float,
        protocol: str = "REST /ingest",
        subjective_stress_rating: Optional[float] = None,
        subjective_relaxation_rating: Optional[float] = None,
        completed_duration_sec: Optional[float] = None,
        perceived_effectiveness_rating: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        clean_hr = float(min(max(current_hr_bpm, 35.0), 210.0))
        with self._lock:
            self.hr_ring.append(round(clean_hr, 2))
            self.ts_ring.append(now)
            self.active_protocol = protocol
            if subjective_stress_rating is not None:
                self.subjective_stress_rating = float(subjective_stress_rating)
            if subjective_relaxation_rating is not None:
                self.subjective_relaxation_rating = float(subjective_relaxation_rating)
            if completed_duration_sec is not None:
                self.completed_duration_sec = float(completed_duration_sec)
            if perceived_effectiveness_rating is not None:
                self.perceived_effectiveness_rating = float(perceived_effectiveness_rating)

            pkt = {
                "timestamp_utc": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                "device_name": str(device_name).strip()[:64] or "mCube-Band-01A",
                "protocol": protocol,
                "current_hr_bpm": round(clean_hr, 2),
            }
            self.packet_ring.append(pkt)

        return self.get_14_parameters()

    def get_14_parameters(self) -> Dict[str, Any]:
        with self._lock:
            hr_win = list(self.hr_ring)[-60:]
            rest_win = list(self.resting_hr_ring)[-30:]
            ts_win = list(self.ts_ring)[-60:]
            pre_hr = self.pre_session_hr
            s_val = self.subjective_stress_rating
            r_val = self.subjective_relaxation_rating
            comp_dur = self.completed_duration_sec
            pres_dur = self.prescribed_duration_sec
            compliant = self.protocol_compliant
            eff_val = self.perceived_effectiveness_rating

        return extract_14_parameters(
            hr_window=hr_win,
            resting_hr_window=rest_win,
            timestamps_sec=ts_win if len(ts_win) == len(hr_win) else None,
            pre_session_hr=pre_hr,
            subjective_stress_rating=s_val,
            subjective_relaxation_rating=r_val,
            completed_duration_sec=comp_dur,
            prescribed_duration_sec=pres_dur,
            protocol_compliant=compliant,
            perceived_effectiveness_rating=eff_val,
            dt_sec=1.0,
        )

    def start_tcp_listener(self) -> None:
        """Background daemon listening for JSON lines on local TCP :8001."""
        def _tcp_worker() -> None:
            try:
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", self.tcp_port))
                srv.listen(4)
                while True:
                    conn, _ = srv.accept()
                    with conn:
                        data = conn.recv(4096)
                        if data:
                            payload = json.loads(data.decode("utf-8").strip().splitlines()[0])
                            hr = float(payload.get("current_hr_bpm", payload.get("hr_bpm", 76.0)))
                            self.ingest_packet(device_name=payload.get("device_name", "TCP-Band"), current_hr_bpm=hr, protocol=f"TCP :{self.tcp_port}")
            except Exception:
                return
        threading.Thread(target=_tcp_worker, daemon=True).start()

    def start_lsl_listener(self) -> None:
        """Optional non-blocking pylsl inlet listener (skipped if pylsl is absent)."""
        if not HAS_PYLSL or pylsl is None:
            return
        def _lsl_worker() -> None:
            try:
                streams = pylsl.resolve_byprop("type", "HR", timeout=0.5)
                if not streams:
                    return
                inlet = pylsl.StreamInlet(streams[0], max_buflen=60)
                while True:
                    sample, _ = inlet.pull_sample(timeout=0.5)
                    if sample and len(sample) > 0:
                        self.ingest_packet("LSL-Wristband", float(sample[0]), protocol="LSL (pylsl)")
            except Exception:
                return
        threading.Thread(target=_lsl_worker, daemon=True).start()

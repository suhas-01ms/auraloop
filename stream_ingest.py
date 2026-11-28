"""
stream_ingest.py — High-throughput O(1) ring-buffer manager (collections.deque(maxlen=300)).
"""
from __future__ import annotations
import atexit, math, os, re, threading, time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.signal import resample
from bayes_engine import DEFAULT_COHORT_CSV_PATH, DEFAULT_COHORT_ID, INTERVENTION_ALIAS_MAP, get_cohort_reference
from extractor import extract_streaming_features, load_indian_normative_cohorts

try:
    import wfdb  # type: ignore
    HAS_WFDB = True
except Exception:
    wfdb = None
    HAS_WFDB = False

DEFAULT_PTT_DIR = os.path.join("data", "ptt_ppg")
DEFAULT_PTT_RECORDS = ("s1_walk", "s1_sit", "s2_walk", "s2_sit")
_SAFE_RECORD_RE = re.compile(r"^[A-Za-z0-9_\-]+$")

MODE_PHYSIONET = "PhysioNet PPG Replay (s1_sit / s1_walk)"
MODE_INDIAN_SIM = "Indian Cohort Synthetic Stream"
MODE_LIVE_LSL = "Live LSL Wristband"

LATENT_STATE_OFFSETS: Dict[str, Dict[str, float]] = {
    "H1_stress": {"hr_offset": 12.0, "rmssd_scale": 0.65, "lf_wave_amp": 3.8},
    "H2_fatigue": {"hr_offset": 6.0, "rmssd_scale": 0.74, "lf_wave_amp": 2.6},
    "H3_somatic": {"hr_offset": 4.0, "rmssd_scale": 0.85, "lf_wave_amp": 2.0},
    "H1_COGNITIVE_OVERLOAD": {"hr_offset": 12.0, "rmssd_scale": 0.65, "lf_wave_amp": 3.8},
    "H2_AUTONOMIC_FATIGUE": {"hr_offset": 6.0, "rmssd_scale": 0.74, "lf_wave_amp": 2.6},
    "H3_OPTIMAL_BASELINE": {"hr_offset": 0.0, "rmssd_scale": 1.00, "lf_wave_amp": 1.4},
}

INTERVENTION_DELTAS: Dict[str, Dict[str, float]] = {
    "box_breathing_60s": {"hr_delta": -5.8, "rmssd_delta": 8.4, "lf_delta": -1.4},
    "breathing_478_60s": {"hr_delta": -7.4, "rmssd_delta": 11.2, "lf_delta": -1.9},
    "visual_decompression_60s": {"hr_delta": -5.4, "rmssd_delta": 8.0, "lf_delta": -1.3},
    "active_rest_60s": {"hr_delta": -4.8, "rmssd_delta": 7.2, "lf_delta": -1.1},
}

def normalize_source_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if any(k in m for k in ("physionet", "ptt", "wfdb", "replay")):
        return MODE_PHYSIONET
    if any(k in m for k in ("lsl", "wristband", "live")):
        return MODE_LIVE_LSL
    return MODE_INDIAN_SIM

def list_available_ptt_records(data_dir: str = DEFAULT_PTT_DIR) -> List[str]:
    found: List[str] = []
    if data_dir and os.path.isdir(data_dir):
        for fname in sorted(os.listdir(data_dir)):
            if fname.lower().endswith(".hea"):
                stem = os.path.splitext(fname)[0]
                if _SAFE_RECORD_RE.match(stem) and os.path.isfile(os.path.join(data_dir, f"{stem}.dat")):
                    found.append(stem)
    return found if found else list(DEFAULT_PTT_RECORDS)

def load_wfdb_ppg_record(record_name: str, data_dir: str = DEFAULT_PTT_DIR) -> Tuple[np.ndarray, int, str]:
    if not HAS_WFDB or wfdb is None:
        raise RuntimeError("wfdb not installed")
    clean_stem = os.path.basename(str(record_name).strip())
    if not _SAFE_RECORD_RE.match(clean_stem):
        raise ValueError(f"Invalid record name: {record_name!r}")
    base_dir_real = os.path.realpath(data_dir)
    candidate_real = os.path.realpath(os.path.join(base_dir_real, clean_stem))
    if os.path.commonpath([base_dir_real, candidate_real]) != base_dir_real:
        raise ValueError("Path traversal blocked")
    record = wfdb.rdrecord(candidate_real)
    sig_names = [str(s) for s in (record.sig_name or [])]
    ch_idx, chosen_name = 0, (sig_names[0] if sig_names else "ch_0")
    for idx, name in enumerate(sig_names):
        if "pleth" in name.lower() or "ppg" in name.lower():
            ch_idx, chosen_name = idx, name
            break
    p_sig = np.asarray(record.p_signal, dtype=float)
    raw = p_sig[:, ch_idx].copy() if p_sig.ndim == 2 else p_sig.flatten().copy()
    finite_mask = np.isfinite(raw)
    if not np.all(finite_mask):
        idx_all = np.arange(len(raw))
        raw[~finite_mask] = np.interp(idx_all[~finite_mask], idx_all[finite_mask], raw[finite_mask]) if np.any(finite_mask) else 0.0
    fs = int(round(float(record.fs))) if getattr(record, "fs", None) else 500
    return raw, int(np.clip(fs, 50, 2000)), chosen_name

class BiometricStreamIngestor:
    def __init__(
        self, primary_window_sec: float = 45.0, ust_window_sec: float = 15.0, step_sec: float = 5.0,
        sampling_rate: int = 250, lsl_stream_name: str = "WristbandPPG", source_mode: str = MODE_INDIAN_SIM,
        latent_state: str = "H2_fatigue", cohort_id: str = DEFAULT_COHORT_ID,
        cohort_csv_path: str = DEFAULT_COHORT_CSV_PATH, ptt_data_dir: str = DEFAULT_PTT_DIR,
        ptt_record: str = "s1_walk", auto_start: bool = True, seed: int = 42,
    ) -> None:
        self.primary_window_sec = float(np.clip(primary_window_sec, 30.0, 60.0))
        self.ust_window_sec = float(np.clip(ust_window_sec, 10.0, 20.0))
        self.step_sec = float(np.clip(step_sec, 1.0, 15.0))
        self.sampling_rate = int(np.clip(sampling_rate, 50, 2000))
        self.lsl_stream_name = str(lsl_stream_name).strip() or "WristbandPPG"
        self.source_mode = normalize_source_mode(source_mode)
        self.latent_state = latent_state if latent_state in LATENT_STATE_OFFSETS else "H2_fatigue"
        self.cohort_id = cohort_id
        self.cohort_csv_path = cohort_csv_path
        self.cohorts = load_indian_normative_cohorts(combined_csv=cohort_csv_path)
        self.cohort_ref = get_cohort_reference(cohort_id=self.cohort_id, csv_path=self.cohort_csv_path)
        self.ptt_data_dir = ptt_data_dir
        self.ptt_record = os.path.basename(str(ptt_record).strip()) or "s1_walk"
        self.rng = np.random.default_rng(seed)

        self.packet_ring: Deque[Dict[str, Any]] = deque(maxlen=300)
        self.rr_ring: Deque[float] = deque(maxlen=300)
        self.hr_ring: Deque[float] = deque(maxlen=300)
        self.spo2_ring: Deque[int] = deque(maxlen=300)

        self.buffer_capacity_sec = max(65.0, self.primary_window_sec + 15.0)
        self._max_samples = int(self.buffer_capacity_sec * self.sampling_rate)
        self._ppg_deque: Deque[float] = deque(maxlen=self._max_samples)
        self._ts_deque: Deque[float] = deque(maxlen=self._max_samples)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._hr_shift, self._rmssd_shift, self._lf_shift, self._sim_phase_sec = 0.0, 0.0, 0.0, 0.0
        self._active_source = f"indian_sim:{self.cohort_id}"
        self._last_step_eval_ts = time.time()

        self._prewarm()
        atexit.register(self.stop)
        if auto_start:
            self.start()

    def ingest_packet(
        self, device_name: str, sampling_rate_hz: int = 1, ppg_raw: Optional[Sequence[float]] = None,
        rr_ms: Optional[Sequence[float]] = None, hr_bpm: float = 78.0, spo2: int = 98,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_hr = float(np.clip(hr_bpm, 30.0, 220.0))
        clean_spo2 = int(np.clip(spo2, 50, 100))
        rr_list = [round(float(v), 2) for v in (rr_ms or []) if math.isfinite(float(v)) and 270.0 <= float(v) <= 2000.0]
        if not rr_list:
            rr_list = [round(60000.0 / clean_hr, 2)]
        ppg_list = [float(x) for x in (ppg_raw or []) if math.isfinite(float(x))][:256]

        pkt = {
            "timestamp_utc": now_iso, "device_name": str(device_name).strip()[:64] or "mCube-Band",
            "sampling_rate_hz": int(np.clip(sampling_rate_hz, 1, 2000)),
            "ppg_raw": ppg_list, "rr_ms": rr_list, "hr_bpm": round(clean_hr, 2), "spo2": clean_spo2,
        }
        with self._lock:
            self.packet_ring.append(pkt)
            self.hr_ring.append(clean_hr)
            self.spo2_ring.append(clean_spo2)
            self.rr_ring.extend(rr_list)
            self._active_source = f"live_ingest:{pkt['device_name']}"
            recent_rr = list(self.rr_ring)[-60:]

        feats = extract_streaming_features(rr_ms=recent_rr, hr_bpm=clean_hr, spo2=clean_spo2, cohort_id=self.cohort_id, cohorts=self.cohorts)
        feats["ingest_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return feats

    def get_latest_features(self) -> Dict[str, Any]:
        with self._lock:
            rr_snap = list(self.rr_ring)[-60:]
            hr_val = self.hr_ring[-1] if self.hr_ring else None
            spo2_val = self.spo2_ring[-1] if self.spo2_ring else 98
        return extract_streaming_features(rr_ms=rr_snap, hr_bpm=hr_val, spo2=spo2_val, cohort_id=self.cohort_id, cohorts=self.cohorts)

    def get_latest_packet(self) -> Dict[str, Any]:
        with self._lock:
            if self.packet_ring:
                return dict(self.packet_ring[-1])
            rr_tail = [round(float(x), 1) for x in list(self.rr_ring)[-8:]]
            hr_val = float(self.hr_ring[-1]) if self.hr_ring else 78.0
            spo2_val = int(self.spo2_ring[-1]) if self.spo2_ring else 98
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "device_name": "mCube-Band-01A",
            "sampling_rate_hz": 1, "ppg_raw": [0.42, 0.64, 0.51, 0.12, -0.31, -0.53, -0.21, 0.19],
            "rr_ms": rr_tail or [769.2, 774.0, 762.5, 771.8], "hr_bpm": round(hr_val, 2), "spo2": spo2_val,
        }

    def _generate_synthetic_rr_batch(self, n_beats: int = 12) -> Tuple[List[float], float]:
        with self._lock:
            cohort = self.cohort_ref
            offsets = LATENT_STATE_OFFSETS.get(self.latent_state, LATENT_STATE_OFFSETS["H2_fatigue"])
            target_hr = float(np.clip(cohort["mean_hr_bpm"] + offsets["hr_offset"] + self._hr_shift, 52.0, 130.0))
            target_rmssd = float(np.clip(cohort["rmssd_ms"] * offsets["rmssd_scale"] + self._rmssd_shift, 12.0, 85.0))
            lf_amp = float(max(offsets["lf_wave_amp"] + self._lf_shift, 0.4))
            t_cur = self._sim_phase_sec
        mean_rr = 60000.0 / target_hr
        rr_out: List[float] = []
        for _ in range(n_beats):
            rsa = (target_rmssd * 0.68) * math.sin(2.0 * math.pi * 0.24 * t_cur)
            mayer = (lf_amp * 4.8) * math.sin(2.0 * math.pi * 0.095 * t_cur + 0.5)
            jitter = float(self.rng.normal(0.0, target_rmssd * 0.12))
            beat_rr = float(np.clip(mean_rr + rsa + mayer + jitter, 380.0, 1450.0))
            rr_out.append(round(beat_rr, 2))
            t_cur += beat_rr / 1000.0
        with self._lock:
            self._sim_phase_sec = t_cur
        return rr_out, round(60000.0 / float(np.mean(rr_out)), 2)

    def _generate_sim_ppg_block(self, duration_sec: float = 5.0) -> np.ndarray:
        with self._lock:
            sr = self.sampling_rate
        rr_batch, inst_hr = self._generate_synthetic_rr_batch(n_beats=max(int(round(duration_sec * 1.4)), 4))
        with self._lock:
            self.rr_ring.extend(rr_batch)
            self.hr_ring.append(inst_hr)
            self.spo2_ring.append(98)
        target_len = max(int(round(duration_sec * sr)), 10)
        t_vec = np.arange(target_len, dtype=float) / float(sr)
        beat_times = np.cumsum([0.0] + [r / 1000.0 for r in rr_batch])
        if beat_times[-1] < duration_sec:
            beat_times = np.append(beat_times, duration_sec + 1.0)
        phase_beats = np.interp(t_vec, beat_times, np.arange(len(beat_times), dtype=float))
        rad = 2.0 * np.pi * phase_beats
        return 0.70 * np.sin(rad - np.pi / 2.0) + 0.25 * np.sin(2.0 * rad)

    def _prewarm(self) -> None:
        self.cohort_ref = get_cohort_reference(cohort_id=self.cohort_id, csv_path=self.cohort_csv_path)
        now = time.time()
        n_blocks = int(np.ceil((self.primary_window_sec + self.step_sec) / self.step_sec))
        start_ts = now - n_blocks * self.step_sec
        for b in range(n_blocks):
            block = self._generate_sim_ppg_block(duration_sec=self.step_sec)
            b_start = start_ts + b * self.step_sec
            dt = 1.0 / float(self.sampling_rate)
            with self._lock:
                self._ppg_deque.extend(block.tolist())
                self._ts_deque.extend([b_start + i * dt for i in range(len(block))])

    def _producer_loop(self) -> None:
        while not self._stop_event.is_set():
            block = self._generate_sim_ppg_block(duration_sec=1.0)
            now = time.time()
            dt = 1.0 / float(self.sampling_rate)
            with self._lock:
                self._ppg_deque.extend(block.tolist())
                self._ts_deque.extend([now - (len(block) - 1 - i) * dt for i in range(len(block))])
            self._stop_event.wait(1.0)

    def start(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._producer_loop, daemon=True)
            self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def apply_intervention(self, action_id: str) -> None:
        arm = INTERVENTION_ALIAS_MAP.get(action_id, "breathing_478_60s")
        d = INTERVENTION_DELTAS.get(arm, INTERVENTION_DELTAS["breathing_478_60s"])
        with self._lock:
            self._hr_shift += d["hr_delta"]
            self._rmssd_shift += d["rmssd_delta"]
            self._lf_shift += d["lf_delta"]

    def advance_simulated_time(self, seconds: float) -> None:
        rem = float(np.clip(seconds, 0.0, 300.0))
        with self._lock:
            cursor_ts = self._ts_deque[-1] if len(self._ts_deque) > 0 else time.time()
        while rem > 0.0:
            dur = min(self.step_sec, rem)
            block = self._generate_sim_ppg_block(duration_sec=dur)
            with self._lock:
                dt = 1.0 / float(self.sampling_rate)
                ts_vals = [cursor_ts + (i + 1) * dt for i in range(len(block))]
                cursor_ts = ts_vals[-1]
                self._ppg_deque.extend(block.tolist())
                self._ts_deque.extend(ts_vals)
            rem -= dur

    def reset(
        self, latent_state: Optional[str] = None, source_mode: Optional[str] = None,
        cohort_id: Optional[str] = None, ptt_record: Optional[str] = None,
    ) -> None:
        with self._lock:
            if latent_state and latent_state in LATENT_STATE_OFFSETS:
                self.latent_state = latent_state
            if source_mode:
                self.source_mode = normalize_source_mode(source_mode)
            if cohort_id:
                self.cohort_id = cohort_id
            if ptt_record:
                self.ptt_record = os.path.basename(str(ptt_record).strip())
            self._hr_shift, self._rmssd_shift, self._lf_shift = 0.0, 0.0, 0.0
            self.packet_ring.clear()
            self.rr_ring.clear()
            self.hr_ring.clear()
            self.spo2_ring.clear()
            self._ppg_deque.clear()
            self._ts_deque.clear()
        self._prewarm()

    def get_buffer_status(self) -> Dict[str, Any]:
        with self._lock:
            n_s = len(self._ppg_deque)
            sr = self.sampling_rate
            p_t = int(self.primary_window_sec * sr)
            u_t = int(self.ust_window_sec * sr)
        return {
            "primary_samples": min(n_s, p_t), "primary_target": p_t,
            "primary_fill_pct": round(min(n_s / max(p_t, 1), 1.0) * 100.0, 1),
            "ust_samples": min(n_s, u_t), "ust_target": u_t,
            "ust_fill_pct": round(min(n_s / max(u_t, 1), 1.0) * 100.0, 1),
            "source": self._active_source, "sampling_rate": sr, "ptt_record": self.ptt_record,
            "cohort_id": self.cohort_id, "step_sec": self.step_sec,
            "primary_window_sec": self.primary_window_sec, "ust_window_sec": self.ust_window_sec,
        }

    def get_sliding_windows(self) -> Dict[str, Any]:
        with self._lock:
            sr = self.sampling_rate
            p_n = int(self.primary_window_sec * sr)
            u_n = int(self.ust_window_sec * sr)
            ppg_l = list(self._ppg_deque)
            ts_l = list(self._ts_deque)
        if len(ppg_l) < sr * 5:
            self._prewarm()
            with self._lock:
                ppg_l = list(self._ppg_deque)
                ts_l = list(self._ts_deque)
        return {
            "primary_ppg": np.asarray(ppg_l[-p_n:], dtype=float),
            "ust_ppg": np.asarray(ppg_l[-u_n:], dtype=float),
            "sampling_rate": sr,
            "window_start_ts": datetime.fromtimestamp(ts_l[-p_n:][0], tz=timezone.utc).isoformat(),
            "window_end_ts": datetime.fromtimestamp(ts_l[-1], tz=timezone.utc).isoformat(),
            "ust_start_ts": datetime.fromtimestamp(ts_l[-u_n:][0], tz=timezone.utc).isoformat(),
            "ust_end_ts": datetime.fromtimestamp(ts_l[-1], tz=timezone.utc).isoformat(),
            "source": self._active_source,
        }

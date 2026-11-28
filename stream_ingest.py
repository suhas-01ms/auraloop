"""
stream_ingest.py
Thread-safe overlapping sliding time-window biometric stream ingestor supporting:
1. "PhysioNet PPG Replay (s1_sit / s1_walk)"
2. "Indian Cohort Synthetic Stream"
3. "Live LSL Wristband"
"""

from __future__ import annotations

import atexit
import os
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

import neurokit2 as nk
import numpy as np
from scipy.signal import resample

from bayes_engine import (
    DEFAULT_COHORT_CSV_PATH,
    DEFAULT_COHORT_ID,
    get_cohort_reference,
)

try:
    import pylsl  # type: ignore

    HAS_PYLSL = True
except Exception:
    pylsl = None
    HAS_PYLSL = False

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
    "H1_stress": {
        "hr_offset": 15.0,
        "rsa_scale": 0.45,
        "ibi_rand": 0.05,
        "lf_wave_amp": 4.2,
        "motion_amp": 0.06,
    },
    "H2_fatigue": {
        "hr_offset": 2.0,
        "rsa_scale": 0.65,
        "ibi_rand": 0.06,
        "lf_wave_amp": 2.4,
        "motion_amp": 0.03,
    },
    "H3_somatic": {
        "hr_offset": 10.0,
        "rsa_scale": 0.55,
        "ibi_rand": 0.07,
        "lf_wave_amp": 3.0,
        "motion_amp": 0.09,
    },
}

INTERVENTION_PHYSIOLOGY_SHIFTS: Dict[Tuple[str, str], Dict[str, float]] = {
    ("A1_breathing", "H1_stress"): {
        "hr_delta": -11.5,
        "rsa_delta": 0.22,
        "ibi_rand_delta": 0.09,
        "lf_wave_delta": -2.4,
    },
    ("A1_breathing", "H2_fatigue"): {
        "hr_delta": -3.0,
        "rsa_delta": 0.06,
        "ibi_rand_delta": 0.03,
        "lf_wave_delta": -0.5,
    },
    ("A1_breathing", "H3_somatic"): {
        "hr_delta": -1.2,
        "rsa_delta": 0.02,
        "ibi_rand_delta": 0.01,
        "lf_wave_delta": -0.2,
    },
    ("A2_sensory_rest", "H1_stress"): {
        "hr_delta": -2.5,
        "rsa_delta": 0.05,
        "ibi_rand_delta": 0.02,
        "lf_wave_delta": -0.4,
    },
    ("A2_sensory_rest", "H2_fatigue"): {
        "hr_delta": -8.5,
        "rsa_delta": 0.18,
        "ibi_rand_delta": 0.08,
        "lf_wave_delta": -1.6,
    },
    ("A2_sensory_rest", "H3_somatic"): {
        "hr_delta": -1.5,
        "rsa_delta": 0.03,
        "ibi_rand_delta": 0.01,
        "lf_wave_delta": -0.2,
    },
    ("A3_hydration_stretch", "H1_stress"): {
        "hr_delta": 0.8,
        "rsa_delta": -0.01,
        "ibi_rand_delta": 0.00,
        "lf_wave_delta": 0.2,
    },
    ("A3_hydration_stretch", "H2_fatigue"): {
        "hr_delta": -2.2,
        "rsa_delta": 0.04,
        "ibi_rand_delta": 0.02,
        "lf_wave_delta": -0.3,
    },
    ("A3_hydration_stretch", "H3_somatic"): {
        "hr_delta": -9.5,
        "rsa_delta": 0.19,
        "ibi_rand_delta": 0.09,
        "lf_wave_delta": -1.8,
    },
}


def normalize_source_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if any(k in m for k in ("physionet", "ptt", "wfdb", "replay")):
        return MODE_PHYSIONET
    if any(k in m for k in ("lsl", "wristband", "live")):
        return MODE_LIVE_LSL
    if any(k in m for k in ("indian", "sim", "synth")):
        return MODE_INDIAN_SIM
    return MODE_LIVE_LSL if m == "auto" else MODE_INDIAN_SIM


def list_available_ptt_records(data_dir: str = DEFAULT_PTT_DIR) -> List[str]:
    found: List[str] = []
    if data_dir and os.path.isdir(data_dir):
        for fname in sorted(os.listdir(data_dir)):
            if fname.lower().endswith(".hea"):
                stem = os.path.splitext(fname)[0]
                if _SAFE_RECORD_RE.match(stem) and os.path.isfile(os.path.join(data_dir, f"{stem}.dat")):
                    found.append(stem)
    return found if found else list(DEFAULT_PTT_RECORDS)


def _resolve_safe_wfdb_path(record_name: str, data_dir: str = DEFAULT_PTT_DIR) -> str:
    clean_stem = os.path.basename(str(record_name).strip())
    if not _SAFE_RECORD_RE.match(clean_stem):
        raise ValueError(f"Invalid WFDB record name: {record_name!r}")

    base_dir_real = os.path.realpath(data_dir)
    candidate_real = os.path.realpath(os.path.join(base_dir_real, clean_stem))

    if os.path.commonpath([base_dir_real, candidate_real]) != base_dir_real:
        raise ValueError(f"Path traversal blocked for record: {record_name!r}")

    if not os.path.isfile(f"{candidate_real}.hea"):
        raise FileNotFoundError(f"WFDB header not found: {candidate_real}.hea")

    return candidate_real


def load_wfdb_ppg_record(
    record_name: str,
    data_dir: str = DEFAULT_PTT_DIR,
) -> Tuple[np.ndarray, int, str]:
    if not HAS_WFDB or wfdb is None:
        raise RuntimeError("`wfdb` package is not installed. Run `pip install wfdb`.")

    record_path = _resolve_safe_wfdb_path(record_name, data_dir=data_dir)
    record = wfdb.rdrecord(record_path)

    sig_names = [str(s) for s in (record.sig_name or [])]
    ch_idx = 0
    chosen_name = sig_names[0] if sig_names else "ch_0"
    for idx, name in enumerate(sig_names):
        low = name.lower()
        if "pleth" in low or "ppg" in low:
            ch_idx = idx
            chosen_name = name
            break

    p_sig = np.asarray(record.p_signal, dtype=float)
    if p_sig.ndim == 2:
        raw = p_sig[:, ch_idx].copy()
    else:
        raw = p_sig.flatten().copy()

    finite_mask = np.isfinite(raw)
    if not np.all(finite_mask):
        if np.any(finite_mask):
            idx_all = np.arange(len(raw))
            raw[~finite_mask] = np.interp(idx_all[~finite_mask], idx_all[finite_mask], raw[finite_mask])
        else:
            raw = np.zeros_like(raw)

    fs = int(round(float(record.fs))) if getattr(record, "fs", None) else 500
    fs = int(np.clip(fs, 50, 2000))
    return raw, fs, chosen_name


class BiometricStreamIngestor:
    """Thread-safe sliding-window PPG ingestor."""

    def __init__(
        self,
        primary_window_sec: float = 45.0,
        ust_window_sec: float = 15.0,
        step_sec: float = 5.0,
        sampling_rate: int = 250,
        lsl_stream_name: str = "WristbandPPG",
        source_mode: str = MODE_INDIAN_SIM,
        latent_state: str = "H1_stress",
        cohort_id: str = DEFAULT_COHORT_ID,
        cohort_csv_path: str = DEFAULT_COHORT_CSV_PATH,
        ptt_data_dir: str = DEFAULT_PTT_DIR,
        ptt_record: str = "s1_walk",
        auto_start: bool = True,
        seed: int = 42,
    ) -> None:
        self.primary_window_sec = float(np.clip(primary_window_sec, 30.0, 60.0))
        self.ust_window_sec = float(np.clip(ust_window_sec, 10.0, 20.0))
        self.step_sec = float(np.clip(step_sec, 1.0, 15.0))
        self.sampling_rate = int(np.clip(sampling_rate, 50, 2000))
        self.lsl_stream_name = str(lsl_stream_name).strip() or "WristbandPPG"
        self.source_mode = normalize_source_mode(source_mode)
        self.latent_state = latent_state if latent_state in LATENT_STATE_OFFSETS else "H1_stress"
        self.cohort_id = cohort_id
        self.cohort_csv_path = cohort_csv_path
        self.cohort_ref = get_cohort_reference(cohort_id=self.cohort_id, csv_path=self.cohort_csv_path)

        self.ptt_data_dir = ptt_data_dir
        self.ptt_record = os.path.basename(str(ptt_record).strip()) or "s1_walk"
        self.rng = np.random.default_rng(seed)

        self._wfdb_signal: Optional[np.ndarray] = None
        self._wfdb_fs: int = 500
        self._wfdb_channel: str = "pleth_1"
        self._wfdb_cursor: int = 0
        self._wfdb_recovery_stretch: float = 1.0

        self.buffer_capacity_sec = max(65.0, self.primary_window_sec + 15.0)
        self._max_samples = int(self.buffer_capacity_sec * self.sampling_rate)
        self._ppg_deque: Deque[float] = deque(maxlen=self._max_samples)
        self._ts_deque: Deque[float] = deque(maxlen=self._max_samples)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._hr_shift: float = 0.0
        self._rsa_shift: float = 0.0
        self._ibi_rand_shift: float = 0.0
        self._lf_wave_shift: float = 0.0
        self._active_intervention: Optional[str] = None
        self._sim_phase_sec: float = 0.0
        self._sim_queue: Deque[float] = deque(maxlen=self.sampling_rate * 20)

        self._lsl_inlet: Any = None
        self._active_source: str = "initializing"
        self._last_step_eval_ts: float = 0.0

        self._configure_and_prewarm()
        atexit.register(self.stop)
        if auto_start:
            self.start()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass

    def _resize_buffer_for_sr(self, new_sr: int) -> None:
        new_sr = int(np.clip(new_sr, 50, 2000))
        with self._lock:
            self.sampling_rate = new_sr
            self._max_samples = int(self.buffer_capacity_sec * self.sampling_rate)
            self._ppg_deque = deque(maxlen=self._max_samples)
            self._ts_deque = deque(maxlen=self._max_samples)
            self._sim_queue = deque(maxlen=self.sampling_rate * 20)

    def _load_ptt_record_into_state(self, record_name: str) -> bool:
        try:
            sig, fs, ch_name = load_wfdb_ppg_record(record_name, data_dir=self.ptt_data_dir)
            if len(sig) < fs * 5:
                return False
            with self._lock:
                self._wfdb_signal = sig
                self._wfdb_fs = fs
                self._wfdb_channel = ch_name
                self._wfdb_cursor = 0
                self.ptt_record = os.path.basename(str(record_name).strip())
            return True
        except Exception:
            with self._lock:
                self._wfdb_signal = None
            return False

    def _pull_wfdb_block(self, duration_sec: float) -> np.ndarray:
        with self._lock:
            if self._wfdb_signal is None:
                return self._generate_sim_block(duration_sec=duration_sec)
            sig = self._wfdb_signal
            fs = self._wfdb_fs
            stretch = self._wfdb_recovery_stretch
            cursor = self._wfdb_cursor
            prev_tail = self._ppg_deque[-1] if len(self._ppg_deque) > 0 else None

        n_total = len(sig)
        target_len = max(int(round(duration_sec * fs)), 10)
        read_len = max(int(round(target_len / stretch)), 10)

        indices = (cursor + np.arange(read_len)) % n_total
        chunk = sig[indices].astype(float)

        with self._lock:
            self._wfdb_cursor = int((cursor + read_len) % n_total)

        if read_len != target_len:
            chunk = np.asarray(resample(chunk, target_len), dtype=float)

        if prev_tail is not None and len(chunk) > 40:
            taper_len = min(40, len(chunk) // 4)
            alpha = np.linspace(0.0, 1.0, taper_len)
            chunk[:taper_len] = (1.0 - alpha) * prev_tail + alpha * chunk[:taper_len]

        return chunk

    def _try_connect_lsl(self, timeout: float = 0.6) -> bool:
        if not HAS_PYLSL or pylsl is None or self.source_mode != MODE_LIVE_LSL:
            return False
        try:
            streams = pylsl.resolve_byprop("name", self.lsl_stream_name, timeout=timeout)
            if not streams:
                streams = pylsl.resolve_byprop("type", "PPG", timeout=timeout * 0.5)
            if not streams:
                return False

            inlet = pylsl.StreamInlet(streams[0], max_buflen=int(self.buffer_capacity_sec))
            info = inlet.info()
            sr = int(info.nominal_srate()) if info.nominal_srate() > 0 else 250
            self._resize_buffer_for_sr(sr)
            with self._lock:
                self._lsl_inlet = inlet
                self._active_source = f"lsl:{info.name()} ({sr} Hz)"
            return True
        except Exception:
            return False

    def _current_sim_params(self) -> Tuple[float, float, float, float]:
        with self._lock:
            cohort = self.cohort_ref
            offsets = LATENT_STATE_OFFSETS[self.latent_state]
            base_hr = float(cohort["mean_hr_bpm"]) + offsets["hr_offset"]
            base_rsa = float(np.clip(float(cohort["rmssd_ms"]) / 240.0, 0.08, 0.32)) * offsets["rsa_scale"]
            base_lf_amp = float(np.clip(float(cohort["lf_hf_ratio"]) * 1.45, 1.2, 4.8))

            mayer_osc = float(
                max(base_lf_amp + self._lf_wave_shift, 0.35)
                * np.sin(2.0 * np.pi * 0.095 * self._sim_phase_sec)
            )
            hr = float(np.clip(base_hr + self._hr_shift + mayer_osc, 50.0, 130.0))
            rsa_mod = float(np.clip(base_rsa + self._rsa_shift, 0.03, 0.65))
            ibi_rand = float(np.clip(offsets["ibi_rand"] + self._ibi_rand_shift, 0.02, 0.35))
            motion = offsets["motion_amp"]
        return hr, rsa_mod, ibi_rand, motion

    def _generate_sim_block(self, duration_sec: float = 5.0) -> np.ndarray:
        hr, rsa_mod, ibi_rand, motion = self._current_sim_params()
        dur_int = max(int(np.ceil(duration_sec)), 5)

        with self._lock:
            sr = self.sampling_rate
            seed = int(self.rng.integers(1, 10_000_000))
            prev_tail = self._ppg_deque[-1] if len(self._ppg_deque) > 0 else None
            self._sim_phase_sec += duration_sec

        raw_ppg = nk.ppg_simulate(
            duration=dur_int,
            sampling_rate=sr,
            heart_rate=hr,
            frequency_modulation=rsa_mod,
            ibi_randomness=ibi_rand,
            drift=0.04,
            motion_amplitude=motion,
            powerline_amplitude=0.004,
            random_state=seed,
        )
        arr = np.asarray(raw_ppg, dtype=float)
        target_len = int(round(duration_sec * sr))
        if len(arr) > target_len:
            arr = arr[:target_len]

        if prev_tail is not None and len(arr) > 25:
            taper_len = min(25, len(arr) // 4)
            alpha = np.linspace(0.0, 1.0, taper_len)
            arr[:taper_len] = (1.0 - alpha) * prev_tail + alpha * arr[:taper_len]

        return arr

    def _configure_and_prewarm(self) -> None:
        with self._lock:
            self.cohort_ref = get_cohort_reference(
                cohort_id=self.cohort_id,
                csv_path=self.cohort_csv_path,
            )

        if self.source_mode == MODE_LIVE_LSL and self._try_connect_lsl(timeout=0.5):
            return

        if self.source_mode == MODE_PHYSIONET and self._load_ptt_record_into_state(self.ptt_record):
            self._resize_buffer_for_sr(self._wfdb_fs)
            now = time.time()
            total_fill_sec = self.primary_window_sec + self.step_sec
            n_blocks = int(np.ceil(total_fill_sec / self.step_sec))
            start_ts = now - n_blocks * self.step_sec

            for b in range(n_blocks):
                block = self._pull_wfdb_block(duration_sec=self.step_sec)
                block_start = start_ts + b * self.step_sec
                dt = 1.0 / float(self.sampling_rate)
                ts_vals = [block_start + i * dt for i in range(len(block))]
                with self._lock:
                    self._ppg_deque.extend(block.tolist())
                    self._ts_deque.extend(ts_vals)

            with self._lock:
                self._active_source = (
                    f"physionet:{self.ptt_record} ({self._wfdb_channel}, {self.sampling_rate} Hz)"
                )
                self._last_step_eval_ts = now
            return

        with self._lock:
            self._wfdb_signal = None
        if self.sampling_rate != 250:
            self._resize_buffer_for_sr(250)
        else:
            with self._lock:
                self._ppg_deque.clear()
                self._ts_deque.clear()

        now = time.time()
        total_fill_sec = self.primary_window_sec + self.step_sec
        n_blocks = int(np.ceil(total_fill_sec / self.step_sec))
        start_ts = now - n_blocks * self.step_sec

        for b in range(n_blocks):
            block = self._generate_sim_block(duration_sec=self.step_sec)
            block_start = start_ts + b * self.step_sec
            dt = 1.0 / float(self.sampling_rate)
            ts_vals = [block_start + i * dt for i in range(len(block))]
            with self._lock:
                self._ppg_deque.extend(block.tolist())
                self._ts_deque.extend(ts_vals)

        with self._lock:
            self._active_source = f"indian_sim:{self.cohort_id} ({self.latent_state}, 250 Hz)"
            self._last_step_eval_ts = now

    def _producer_loop(self) -> None:
        chunk_sec = 0.25

        while not self._stop_event.is_set():
            loop_start = time.time()
            with self._lock:
                sr = self.sampling_rate
                mode = self.source_mode
                inlet = self._lsl_inlet
                has_wfdb_sig = self._wfdb_signal is not None
            chunk_samples = max(int(round(chunk_sec * sr)), 10)

            if inlet is not None and mode == MODE_LIVE_LSL:
                try:
                    chunk, lsl_ts = inlet.pull_chunk(timeout=0.2, max_samples=512)
                    if chunk:
                        now = time.time()
                        dt = 1.0 / float(sr)
                        vals = [float(row[0]) for row in chunk]
                        ts_vals = (
                            [now - (len(vals) - 1 - i) * dt for i in range(len(vals))]
                            if not lsl_ts
                            else [now - (lsl_ts[-1] - t) for t in lsl_ts]
                        )
                        with self._lock:
                            self._ppg_deque.extend(vals)
                            self._ts_deque.extend(ts_vals)
                        continue
                except Exception:
                    with self._lock:
                        self._lsl_inlet = None

            if mode == MODE_PHYSIONET and has_wfdb_sig:
                block = self._pull_wfdb_block(duration_sec=chunk_sec)
                now = time.time()
                dt = 1.0 / float(sr)
                ts_vals = [now - (len(block) - 1 - i) * dt for i in range(len(block))]
                with self._lock:
                    self._ppg_deque.extend(block.tolist())
                    self._ts_deque.extend(ts_vals)
                    self._active_source = (
                        f"physionet:{self.ptt_record} ({self._wfdb_channel}, {self.sampling_rate} Hz)"
                    )
            else:
                with self._lock:
                    need_sim = len(self._sim_queue) < chunk_samples
                if need_sim:
                    block = self._generate_sim_block(duration_sec=self.step_sec)
                    with self._lock:
                        self._sim_queue.extend(block.tolist())

                with self._lock:
                    out_vals = [
                        self._sim_queue.popleft()
                        for _ in range(min(chunk_samples, len(self._sim_queue)))
                    ]
                    now = time.time()
                    dt = 1.0 / float(self.sampling_rate)
                    out_ts = [now - (len(out_vals) - 1 - i) * dt for i in range(len(out_vals))]
                    self._ppg_deque.extend(out_vals)
                    self._ts_deque.extend(out_ts)
                    self._active_source = (
                        f"indian_sim:{self.cohort_id} ({self.latent_state}, {self.sampling_rate} Hz)"
                    )

            elapsed = time.time() - loop_start
            self._stop_event.wait(max(chunk_sec - elapsed, 0.02))

    def start(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._producer_loop,
                name="AuraLoopStreamProducer",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        worker = self._worker_thread
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=1.5)
        with self._lock:
            self._worker_thread = None
            if self._lsl_inlet is not None:
                try:
                    self._lsl_inlet.close_stream()
                except Exception:
                    pass
                self._lsl_inlet = None

    def apply_intervention(self, action_id: str) -> None:
        with self._lock:
            self._active_intervention = action_id
            is_physionet = self.source_mode == MODE_PHYSIONET and self._wfdb_signal is not None
            cur_rec = self.ptt_record

        if is_physionet:
            if cur_rec.endswith("_walk"):
                target_sit = cur_rec.replace("_walk", "_sit")
                if self._load_ptt_record_into_state(target_sit):
                    with self._lock:
                        self._active_source = (
                            f"physionet:{self.ptt_record} ({self._wfdb_channel}, {self.sampling_rate} Hz)"
                        )
                    return
            with self._lock:
                self._wfdb_recovery_stretch = float(min(self._wfdb_recovery_stretch + 0.05, 1.25))
            return

        with self._lock:
            shift = INTERVENTION_PHYSIOLOGY_SHIFTS.get((action_id, self.latent_state))
            if shift is None:
                return
            noise = float(np.clip(self.rng.normal(1.0, 0.08), 0.75, 1.25))
            self._hr_shift += shift["hr_delta"] * noise
            self._rsa_shift += shift["rsa_delta"] * noise
            self._ibi_rand_shift += shift["ibi_rand_delta"] * noise
            self._lf_wave_shift += shift["lf_wave_delta"] * noise
            self._sim_queue.clear()

    def advance_simulated_time(self, seconds: float) -> None:
        with self._lock:
            has_lsl = self._lsl_inlet is not None and self.source_mode == MODE_LIVE_LSL
            last_ts = self._ts_deque[-1] if len(self._ts_deque) > 0 else time.time()
            is_physionet = self.source_mode == MODE_PHYSIONET and self._wfdb_signal is not None

        if has_lsl:
            time.sleep(min(max(seconds, 0.0), 2.0))
            return

        remaining = float(np.clip(seconds, 0.0, 600.0))
        cursor_ts = last_ts
        while remaining > 0.0:
            dur = min(self.step_sec, remaining)
            if is_physionet:
                block = self._pull_wfdb_block(duration_sec=dur)
            else:
                block = self._generate_sim_block(duration_sec=dur)

            with self._lock:
                dt = 1.0 / float(self.sampling_rate)
                ts_vals = [cursor_ts + (i + 1) * dt for i in range(len(block))]
                cursor_ts = ts_vals[-1]
                self._ppg_deque.extend(block.tolist())
                self._ts_deque.extend(ts_vals)
            remaining -= dur

    def reset(
        self,
        latent_state: Optional[str] = None,
        source_mode: Optional[str] = None,
        cohort_id: Optional[str] = None,
        ptt_record: Optional[str] = None,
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

            self._hr_shift = 0.0
            self._rsa_shift = 0.0
            self._ibi_rand_shift = 0.0
            self._lf_wave_shift = 0.0
            self._wfdb_recovery_stretch = 1.0
            self._active_intervention = None
            self._sim_phase_sec = 0.0
            self._sim_queue.clear()

            if self._lsl_inlet is not None:
                try:
                    self._lsl_inlet.close_stream()
                except Exception:
                    pass
                self._lsl_inlet = None
            self._ppg_deque.clear()
            self._ts_deque.clear()

        self._configure_and_prewarm()

    def get_buffer_status(self) -> Dict[str, Any]:
        with self._lock:
            n_samples = len(self._ppg_deque)
            latest_ts = self._ts_deque[-1] if n_samples > 0 else time.time()
            source = self._active_source
            sr = self.sampling_rate
            ptt_rec = self.ptt_record
            cid = self.cohort_id
            last_eval = self._last_step_eval_ts

        primary_target = int(self.primary_window_sec * sr)
        ust_target = int(self.ust_window_sec * sr)
        elapsed_since_step = max(time.time() - last_eval, 0.0)

        return {
            "primary_samples": min(n_samples, primary_target),
            "primary_target": primary_target,
            "primary_fill_pct": round(min(n_samples / max(primary_target, 1), 1.0) * 100.0, 1),
            "ust_samples": min(n_samples, ust_target),
            "ust_target": ust_target,
            "ust_fill_pct": round(min(n_samples / max(ust_target, 1), 1.0) * 100.0, 1),
            "step_progress_pct": round(min((elapsed_since_step % self.step_sec) / self.step_sec, 1.0) * 100.0, 1),
            "source": source,
            "sampling_rate": sr,
            "ptt_record": ptt_rec,
            "cohort_id": cid,
            "latest_timestamp": datetime.fromtimestamp(latest_ts, tz=timezone.utc).isoformat(),
            "step_sec": self.step_sec,
            "primary_window_sec": self.primary_window_sec,
            "ust_window_sec": self.ust_window_sec,
        }

    def get_sliding_windows(self) -> Dict[str, Any]:
        with self._lock:
            sr = self.sampling_rate
            primary_n = int(self.primary_window_sec * sr)
            ust_n = int(self.ust_window_sec * sr)
            ppg_list: List[float] = list(self._ppg_deque)
            ts_list: List[float] = list(self._ts_deque)
            source = self._active_source

        if len(ppg_list) < max(sr * 5, 20):
            self._configure_and_prewarm()
            with self._lock:
                sr = self.sampling_rate
                primary_n = int(self.primary_window_sec * sr)
                ust_n = int(self.ust_window_sec * sr)
                ppg_list = list(self._ppg_deque)
                ts_list = list(self._ts_deque)
                source = self._active_source

        primary_ppg = np.asarray(ppg_list[-primary_n:], dtype=float)
        primary_ts = ts_list[-primary_n:]
        ust_ppg = np.asarray(ppg_list[-ust_n:], dtype=float)
        ust_ts = ts_list[-ust_n:]

        with self._lock:
            self._last_step_eval_ts = time.time()

        return {
            "primary_ppg": primary_ppg,
            "ust_ppg": ust_ppg,
            "sampling_rate": sr,
            "window_start_ts": datetime.fromtimestamp(primary_ts[0], tz=timezone.utc).isoformat(),
            "window_end_ts": datetime.fromtimestamp(primary_ts[-1], tz=timezone.utc).isoformat(),
            "ust_start_ts": datetime.fromtimestamp(ust_ts[0], tz=timezone.utc).isoformat(),
            "ust_end_ts": datetime.fromtimestamp(ust_ts[-1], tz=timezone.utc).isoformat(),
            "source": source,
        }

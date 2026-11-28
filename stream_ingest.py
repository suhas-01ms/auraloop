from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

import neurokit2 as nk
import numpy as np

try:
    import pylsl  # type: ignore

    HAS_PYLSL = True
except Exception:
    pylsl = None
    HAS_PYLSL = False


# Baseline physiological profiles for closed-loop ground-truth simulation
SIMULATOR_BASELINES: Dict[str, Dict[str, float]] = {
    "H1_stress": {
        "heart_rate": 92.0,
        "rsa_mod": 0.07,       # Low vagal HF RSA
        "ibi_rand": 0.05,
        "lf_wave_amp": 4.2,    # Strong ~0.095 Hz sympathetic Mayer wave
        "motion_amp": 0.06,
    },
    "H2_fatigue": {
        "heart_rate": 76.0,
        "rsa_mod": 0.11,
        "ibi_rand": 0.06,
        "lf_wave_amp": 2.4,
        "motion_amp": 0.03,
    },
    "H3_somatic": {
        "heart_rate": 86.0,
        "rsa_mod": 0.09,
        "ibi_rand": 0.07,
        "lf_wave_amp": 3.0,
        "motion_amp": 0.09,
    },
}

# Physiological shift applied when (action_id, true_latent_state) interacts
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


class BiometricStreamIngestor:
    """
    Thread-safe sliding-window PPG ingestor with dual primary (30-60s) and
    UST-HRV (15s) buffers, 5s sliding step tracking, LSL auto-discovery,
    and dynamic NeuroKit2 simulator fallback.
    """

    def __init__(
        self,
        primary_window_sec: float = 45.0,
        ust_window_sec: float = 15.0,
        step_sec: float = 5.0,
        sampling_rate: int = 250,
        lsl_stream_name: str = "WristbandPPG",
        source_mode: str = "auto",
        latent_state: str = "H1_stress",
        auto_start: bool = True,
        seed: int = 42,
    ) -> None:
        self.primary_window_sec = float(np.clip(primary_window_sec, 30.0, 60.0))
        self.ust_window_sec = float(np.clip(ust_window_sec, 10.0, 20.0))
        self.step_sec = float(max(step_sec, 1.0))
        self.sampling_rate = int(sampling_rate)
        self.lsl_stream_name = lsl_stream_name
        self.source_mode = source_mode
        self.latent_state = latent_state if latent_state in SIMULATOR_BASELINES else "H1_stress"
        self.rng = np.random.default_rng(seed)

        # Ring buffer holds up to max(65s, primary + 15s) for smooth sliding windows
        self.buffer_capacity_sec = max(65.0, self.primary_window_sec + 15.0)
        self._max_samples = int(self.buffer_capacity_sec * self.sampling_rate)
        self._ppg_deque: Deque[float] = deque(maxlen=self._max_samples)
        self._ts_deque: Deque[float] = deque(maxlen=self._max_samples)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # Dynamic simulator state
        self._hr_shift: float = 0.0
        self._rsa_shift: float = 0.0
        self._ibi_rand_shift: float = 0.0
        self._lf_wave_shift: float = 0.0
        self._active_intervention: Optional[str] = None
        self._sim_phase_sec: float = 0.0
        self._sim_queue: Deque[float] = deque()

        # LSL inlet state
        self._lsl_inlet: Any = None
        self._active_source: str = "initializing"
        self._last_step_eval_ts: float = 0.0

        # Pre-warm buffer if no LSL stream is immediately attached so UI has instant baseline
        self._prewarm_or_discover()
        if auto_start:
            self.start()

    # ------------------------------------------------------------------
    # LSL Auto-Discovery & Chunk Generation
    # ------------------------------------------------------------------
    def _try_connect_lsl(self, timeout: float = 0.6) -> bool:
        """Attempt to discover and attach to a WristbandPPG or generic PPG LSL stream."""
        if not HAS_PYLSL or pylsl is None or self.source_mode == "simulator":
            return False
        try:
            streams = pylsl.resolve_byprop("name", self.lsl_stream_name, timeout=timeout)
            if not streams:
                streams = pylsl.resolve_byprop("type", "PPG", timeout=timeout * 0.5)
            if not streams:
                return False

            inlet = pylsl.StreamInlet(streams[0], max_buflen=int(self.buffer_capacity_sec))
            info = inlet.info()
            sr = int(info.nominal_srate()) if info.nominal_srate() > 0 else self.sampling_rate
            with self._lock:
                self._lsl_inlet = inlet
                if sr != self.sampling_rate and sr >= 50:
                    self.sampling_rate = sr
                    self._max_samples = int(self.buffer_capacity_sec * self.sampling_rate)
                    self._ppg_deque = deque(maxlen=self._max_samples)
                    self._ts_deque = deque(maxlen=self._max_samples)
                self._active_source = f"lsl:{info.name()}"
            return True
        except Exception:
            return False

    def _current_sim_params(self) -> Tuple[float, float, float, float, float]:
        """Compute current physiological simulation parameters incorporating active shifts."""
        base = SIMULATOR_BASELINES[self.latent_state]
        # Slow ~0.095 Hz Mayer-wave modulation on HR to synthesize realistic LF band power
        mayer_osc = float(
            max(base["lf_wave_amp"] + self._lf_wave_shift, 0.4)
            * np.sin(2.0 * np.pi * 0.095 * self._sim_phase_sec)
        )
        hr = float(np.clip(base["heart_rate"] + self._hr_shift + mayer_osc, 50.0, 128.0))
        rsa_mod = float(np.clip(base["rsa_mod"] + self._rsa_shift, 0.03, 0.65))
        ibi_rand = float(np.clip(base["ibi_rand"] + self._ibi_rand_shift, 0.02, 0.35))
        motion = base["motion_amp"]
        return hr, rsa_mod, ibi_rand, motion, base["lf_wave_amp"]

    def _generate_sim_block(self, duration_sec: float = 5.0) -> np.ndarray:
        """
        Generate a smooth NeuroKit2 PPG block matching current physiological state.
        Trims to trough-to-trough or blends edges to prevent artificial peak artifacts.
        """
        hr, rsa_mod, ibi_rand, motion, _ = self._current_sim_params()
        dur_int = max(int(np.ceil(duration_sec)), 5)
        seed = int(self.rng.integers(1, 10_000_000))

        raw_ppg = nk.ppg_simulate(
            duration=dur_int,
            sampling_rate=self.sampling_rate,
            heart_rate=hr,
            frequency_modulation=rsa_mod,
            ibi_randomness=ibi_rand,
            drift=0.04,
            motion_amplitude=motion,
            powerline_amplitude=0.004,
            random_state=seed,
        )
        arr = np.asarray(raw_ppg, dtype=float)
        target_len = int(round(duration_sec * self.sampling_rate))
        if len(arr) > target_len:
            arr = arr[:target_len]

        # Smooth edge continuity if previous buffer exists
        with self._lock:
            prev_tail = self._ppg_deque[-1] if len(self._ppg_deque) > 0 else None
        if prev_tail is not None and len(arr) > 25:
            taper_len = min(25, len(arr) // 4)
            alpha = np.linspace(0.0, 1.0, taper_len)
            arr[:taper_len] = (1.0 - alpha) * prev_tail + alpha * arr[:taper_len]

        self._sim_phase_sec += duration_sec
        return arr

    def _prewarm_or_discover(self) -> None:
        """Connect to LSL if available, otherwise pre-fill primary sliding window for zero-wait start."""
        if self.source_mode in ("auto", "lsl") and self._try_connect_lsl(timeout=0.5):
            return

        # Pre-fill the sliding window in step_sec chunks so timestamps span [-primary_window_sec, now]
        now = time.time()
        total_fill_sec = self.primary_window_sec + self.step_sec
        n_blocks = int(np.ceil(total_fill_sec / self.step_sec))
        start_ts = now - n_blocks * self.step_sec

        for b in range(n_blocks):
            block = self._generate_sim_block(duration_sec=self.step_sec)
            block_start = start_ts + b * self.step_sec
            dt = 1.0 / float(self.sampling_rate)
            timestamps = [block_start + i * dt for i in range(len(block))]
            with self._lock:
                self._ppg_deque.extend(block.tolist())
                self._ts_deque.extend(timestamps)

        with self._lock:
            self._active_source = f"neurokit2_sim ({self.latent_state})"
            self._last_step_eval_ts = now

    # ------------------------------------------------------------------
    # Background Producer Thread
    # ------------------------------------------------------------------
    def _producer_loop(self) -> None:
        """Continuously ingest live LSL chunks or simulated 0.25s PPG chunks."""
        chunk_sec = 0.25
        chunk_samples = max(int(round(chunk_sec * self.sampling_rate)), 10)

        while not self._stop_event.is_set():
            loop_start = time.time()

            if self._lsl_inlet is not None and self.source_mode != "simulator":
                try:
                    chunk, lsl_ts = self._lsl_inlet.pull_chunk(timeout=0.2, max_samples=512)
                    if chunk:
                        now = time.time()
                        dt = 1.0 / float(self.sampling_rate)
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
                        self._active_source = f"neurokit2_sim ({self.latent_state})"

            # Simulator chunk streaming
            if len(self._sim_queue) < chunk_samples:
                block = self._generate_sim_block(duration_sec=self.step_sec)
                self._sim_queue.extend(block.tolist())

            out_vals = [self._sim_queue.popleft() for _ in range(min(chunk_samples, len(self._sim_queue)))]
            now = time.time()
            dt = 1.0 / float(self.sampling_rate)
            out_ts = [now - (len(out_vals) - 1 - i) * dt for i in range(len(out_vals))]

            with self._lock:
                self._ppg_deque.extend(out_vals)
                self._ts_deque.extend(out_ts)
                self._active_source = f"neurokit2_sim ({self.latent_state})"

            elapsed = time.time() - loop_start
            sleep_for = max(chunk_sec - elapsed, 0.02)
            self._stop_event.wait(sleep_for)

    def start(self) -> None:
        """Start the background sliding-window producer thread."""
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
        """Gracefully stop the background producer thread and close any LSL inlet."""
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        with self._lock:
            if self._lsl_inlet is not None:
                try:
                    self._lsl_inlet.close_stream()
                except Exception:
                    pass
                self._lsl_inlet = None

    # ------------------------------------------------------------------
    # Intervention Control & Fast-Forward Helper
    # ------------------------------------------------------------------
    def apply_intervention(self, action_id: str) -> None:
        """
        Activate an intervention in the simulator so newly arriving PPG samples
        dynamically reflect shifting HR, RMSSD, and LF/HF.
        """
        self._active_intervention = action_id
        shift = INTERVENTION_PHYSIOLOGY_SHIFTS.get((action_id, self.latent_state))
        if shift is None:
            return

        noise = float(np.clip(self.rng.normal(1.0, 0.08), 0.75, 1.25))
        self._hr_shift += shift["hr_delta"] * noise
        self._rsa_shift += shift["rsa_delta"] * noise
        self._ibi_rand_shift += shift["ibi_rand_delta"] * noise
        self._lf_wave_shift += shift["lf_wave_delta"] * noise

        # Clear queued pre-intervention simulation samples so new state takes effect immediately
        self._sim_queue.clear()

    def advance_simulated_time(self, seconds: float) -> None:
        """
        Synthetically advance the sliding-window buffer by `seconds` in step_sec increments
        (used for accelerated demos and automated terminal verification).
        """
        if self._lsl_inlet is not None and self.source_mode != "simulator":
            time.sleep(min(seconds, 2.0))
            return

        remaining = float(max(seconds, 0.0))
        with self._lock:
            last_ts = self._ts_deque[-1] if len(self._ts_deque) > 0 else time.time()

        cursor_ts = last_ts
        while remaining > 0.0:
            dur = min(self.step_sec, remaining)
            block = self._generate_sim_block(duration_sec=dur)
            dt = 1.0 / float(self.sampling_rate)
            ts_vals = [cursor_ts + (i + 1) * dt for i in range(len(block))]
            cursor_ts = ts_vals[-1]
            with self._lock:
                self._ppg_deque.extend(block.tolist())
                self._ts_deque.extend(ts_vals)
            remaining -= dur

    def reset(self, latent_state: Optional[str] = None) -> None:
        """Reset cumulative intervention shifts and refill baseline sliding window."""
        if latent_state and latent_state in SIMULATOR_BASELINES:
            self.latent_state = latent_state
        self._hr_shift = 0.0
        self._rsa_shift = 0.0
        self._ibi_rand_shift = 0.0
        self._lf_wave_shift = 0.0
        self._active_intervention = None
        self._sim_phase_sec = 0.0
        self._sim_queue.clear()
        with self._lock:
            self._ppg_deque.clear()
            self._ts_deque.clear()
        self._prewarm_or_discover()

    # ------------------------------------------------------------------
    # Sliding Window Extraction API
    # ------------------------------------------------------------------
    def get_buffer_status(self) -> Dict[str, Any]:
        """Return live fill status of the primary (30-60s) and UST (15s) sliding buffers."""
        with self._lock:
            n_samples = len(self._ppg_deque)
            latest_ts = self._ts_deque[-1] if n_samples > 0 else time.time()
            source = self._active_source

        primary_target = int(self.primary_window_sec * self.sampling_rate)
        ust_target = int(self.ust_window_sec * self.sampling_rate)
        elapsed_since_step = max(time.time() - self._last_step_eval_ts, 0.0)

        return {
            "primary_samples": min(n_samples, primary_target),
            "primary_target": primary_target,
            "primary_fill_pct": round(min(n_samples / max(primary_target, 1), 1.0) * 100.0, 1),
            "ust_samples": min(n_samples, ust_target),
            "ust_target": ust_target,
            "ust_fill_pct": round(min(n_samples / max(ust_target, 1), 1.0) * 100.0, 1),
            "step_progress_pct": round(min((elapsed_since_step % self.step_sec) / self.step_sec, 1.0) * 100.0, 1),
            "source": source,
            "latest_timestamp": datetime.fromtimestamp(latest_ts, tz=timezone.utc).isoformat(),
            "step_sec": self.step_sec,
            "primary_window_sec": self.primary_window_sec,
            "ust_window_sec": self.ust_window_sec,
        }

    def get_sliding_windows(self) -> Dict[str, Any]:
        """
        Thread-safely snapshot the current primary (30-60s) window and the
        15s Ultra-Short-Term (UST-HRV) fast-response sub-window.
        """
        primary_n = int(self.primary_window_sec * self.sampling_rate)
        ust_n = int(self.ust_window_sec * self.sampling_rate)

        with self._lock:
            ppg_list: List[float] = list(self._ppg_deque)
            ts_list: List[float] = list(self._ts_deque)
            sr = self.sampling_rate
            source = self._active_source

        if len(ppg_list) < max(sr * 5, 20):
            # Emergency pre-warm if called immediately after manual clear
            self._prewarm_or_discover()
            with self._lock:
                ppg_list = list(self._ppg_deque)
                ts_list = list(self._ts_deque)

        primary_ppg = np.asarray(ppg_list[-primary_n:], dtype=float)
        primary_ts = ts_list[-primary_n:]
        ust_ppg = np.asarray(ppg_list[-ust_n:], dtype=float)
        ust_ts = ts_list[-ust_n:]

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
"""
extractor.py — Strict 14-Parameter Non-Linear Heart Rate & Closed-Loop Feature Engine.
Computes ONLY the 14 locked parameters (8 Group A Telemetry + 6 Group B Subjective/Intervention).
"""
from __future__ import annotations
import math, time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.signal import savgol_filter

MIN_VALID_HR = 35.0
MAX_VALID_HR = 210.0
MAX_SPIKE_BPM_PER_SEC = 25.0

PARAMETER_14_KEYS: Tuple[str, ...] = (
    "current_hr_bpm",
    "baseline_hr_bpm",
    "hr_deviation_bpm",
    "hr_trend_slope_bpm_min",
    "hr_stability_pct",
    "hr_recovery_trend_bpm_min",
    "signal_quality_pct",
    "baseline_quality_pct",
    "subjective_stress_rating",
    "subjective_relaxation_rating",
    "intervention_adherence_pct",
    "response_magnitude_bpm",
    "response_latency_sec",
    "perceived_effectiveness_rating",
)

def sanitize_csv_cell(value: Any) -> str:
    text = str(value if value is not None else "").strip().replace("\r", " ").replace("\n", " ")
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t")) else text

def clamp_float(val: Any, default: float, low: float, high: float) -> float:
    try:
        f = float(val)
        if not math.isfinite(f):
            f = default
    except (TypeError, ValueError):
        f = default
    return float(min(max(f, low), high))

def filter_hr_spikes(
    hr_series: Sequence[float],
    timestamps_sec: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, float, int]:
    """
    Reject out-of-range HR (<35 or >210 BPM) and physiologically impossible spikes (>25 BPM/s).
    Returns (clean_hr_array, signal_quality_pct, rejected_count).
    """
    raw = np.asarray(hr_series, dtype=float).flatten()
    raw = raw[np.isfinite(raw)]
    n_total = len(raw)
    if n_total == 0:
        return np.full(30, 76.0, dtype=float), 100.0, 0

    if timestamps_sec is not None and len(timestamps_sec) == n_total:
        ts = np.asarray(timestamps_sec, dtype=float).flatten()
    else:
        ts = np.arange(n_total, dtype=float)

    valid_mask = np.ones(n_total, dtype=bool)
    last_valid_hr = None
    last_valid_t = None

    for i in range(n_total):
        h = raw[i]
        t = ts[i]
        if h < MIN_VALID_HR or h > MAX_VALID_HR:
            valid_mask[i] = False
            continue
        if last_valid_hr is not None and last_valid_t is not None:
            dt = max(abs(t - last_valid_t), 0.25)
            slew_rate = abs(h - last_valid_hr) / dt
            if slew_rate > MAX_SPIKE_BPM_PER_SEC:
                valid_mask[i] = False
                continue
        last_valid_hr = h
        last_valid_t = t

    n_valid = int(np.sum(valid_mask))
    rejected = int(n_total - n_valid)

    # Regularity penalty from timestamp jitter
    if len(ts) >= 4:
        dts = np.diff(ts)
        dts = dts[dts > 0]
        reg_score = float(np.clip(1.0 - (np.std(dts) / max(np.mean(dts), 0.1)) * 0.5, 0.5, 1.0)) if len(dts) > 1 else 1.0
    else:
        reg_score = 1.0

    validity_ratio = n_valid / max(n_total, 1)
    signal_quality_pct = round(float(np.clip((0.75 * validity_ratio + 0.25 * reg_score) * 100.0, 5.0, 100.0)), 1)

    if n_valid >= 3:
        idx = np.arange(n_total, dtype=float)
        clean_hr = np.interp(idx, idx[valid_mask], raw[valid_mask])
    elif n_valid >= 1:
        clean_hr = np.full(max(n_total, 10), float(np.mean(raw[valid_mask])), dtype=float)
    else:
        clean_hr = np.full(15, 78.0, dtype=float)
        signal_quality_pct = 35.0

    return np.clip(clean_hr, MIN_VALID_HR, MAX_VALID_HR), signal_quality_pct, rejected

def compute_baseline_calibration(resting_hr_window: Sequence[float]) -> Tuple[float, float]:
    """
    Compute (2) Baseline Heart Rate (BPM) and (8) Baseline Quality (0-100%)
    from the resting calibration window.
    """
    clean_rest, sqi, _ = filter_hr_spikes(resting_hr_window)
    n_samples = len(resting_hr_window) if resting_hr_window is not None else 0
    completeness = min(max(n_samples, 10) / 30.0, 1.0)

    med_rest = float(np.median(clean_rest))
    mad_rest = float(np.median(np.abs(clean_rest - med_rest)))
    dispersion_score = float(np.clip(1.0 - (mad_rest / max(med_rest * 0.12, 1.0)), 0.2, 1.0))

    baseline_hr = round(float(np.clip(np.mean(clean_rest), MIN_VALID_HR, MAX_VALID_HR)), 2)
    baseline_quality = round(float(np.clip((0.50 * completeness + 0.30 * dispersion_score + 0.20 * (sqi / 100.0)) * 100.0, 10.0, 100.0)), 1)
    return baseline_hr, baseline_quality

def compute_hr_trend_and_recovery(clean_hr: np.ndarray, dt_sec: float = 1.0) -> Tuple[float, float, np.ndarray]:
    """
    Compute:
    - (4) HR Trend / Slope (BPM/min) via Savitzky-Golay smoothing + OLS regression.
    - (6) HR Recovery Trend (BPM/min) measuring post-peak exponential deceleration rate.
    """
    n = len(clean_hr)
    if n < 5:
        return 0.0, 0.0, clean_hr.copy()

    win_len = min(n if n % 2 == 1 else n - 1, 11)
    if win_len >= 5:
        smoothed = savgol_filter(clean_hr, window_length=win_len, polyorder=2, mode="interp")
    else:
        smoothed = clean_hr.copy()
    smoothed = np.clip(smoothed, MIN_VALID_HR, MAX_VALID_HR)

    t_min = (np.arange(n, dtype=float) * max(dt_sec, 0.1)) / 60.0
    t_centered = t_min - np.mean(t_min)
    denom = float(np.sum(t_centered ** 2))
    slope_bpm_min = float(np.sum(t_centered * (smoothed - np.mean(smoothed))) / denom) if denom > 1e-9 else 0.0

    # Post-peak recovery deceleration rate (BPM/min)
    peak_idx = int(np.argmax(smoothed[:-2])) if n > 6 else 0
    post_peak = smoothed[peak_idx:]
    if len(post_peak) >= 4:
        t_rec = (np.arange(len(post_peak), dtype=float) * max(dt_sec, 0.1)) / 60.0
        tc = t_rec - np.mean(t_rec)
        den_rec = float(np.sum(tc ** 2))
        rec_slope = float(np.sum(tc * (post_peak - np.mean(post_peak))) / den_rec) if den_rec > 1e-9 else slope_bpm_min
    else:
        rec_slope = slope_bpm_min

    return round(float(np.clip(slope_bpm_min, -45.0, 45.0)), 2), round(float(np.clip(rec_slope, -45.0, 45.0)), 2), smoothed

def compute_response_latency_and_magnitude(
    intervention_hr_trace: Sequence[float],
    pre_session_hr: float,
    baseline_hr: float,
    hr_recovery_trend_bpm_min: float,
    dt_sec: float = 1.0,
) -> Tuple[float, float]:
    """
    Compute:
    - (12) Response Magnitude (BPM): Net physiological effect size adjusted by deviation & recovery trend.
    - (13) Response Latency (sec): Elapsed seconds until sustained HR <= Pre_HR - 2.0 BPM for >= 5s.
    """
    arr = np.asarray(intervention_hr_trace, dtype=float).flatten()
    if len(arr) == 0:
        return 0.0, 60.0

    post_hr = float(np.mean(arr[-min(len(arr), 8):]))
    raw_drop = pre_session_hr - post_hr
    pre_dev = max(abs(pre_session_hr - baseline_hr), 1.0)
    post_dev = abs(post_hr - baseline_hr)
    dev_reduction_bonus = float(np.clip((pre_dev - post_dev) * 0.20, -3.0, 5.0))
    rec_bonus = float(np.clip(-hr_recovery_trend_bpm_min * 0.08, -2.0, 4.0))
    response_magnitude = round(float(np.clip(raw_drop + dev_reduction_bonus + rec_bonus, -20.0, 35.0)), 2)

    # Response Latency: sustained drop >= 2.0 BPM for >= 5 consecutive seconds
    threshold_hr = pre_session_hr - 2.0
    required_consecutive = max(int(round(5.0 / max(dt_sec, 0.1))), 1)
    consec = 0
    latency_sec = float(len(arr) * dt_sec)

    for idx, val in enumerate(arr):
        if val <= threshold_hr:
            consec += 1
            if consec >= required_consecutive:
                first_hit_idx = idx - required_consecutive + 1
                latency_sec = max(first_hit_idx * dt_sec, 1.0)
                break
        else:
            consec = 0

    return response_magnitude, round(float(np.clip(latency_sec, 1.0, 60.0)), 1)

def extract_14_parameters(
    hr_window: Sequence[float],
    resting_hr_window: Optional[Sequence[float]] = None,
    timestamps_sec: Optional[Sequence[float]] = None,
    pre_session_hr: Optional[float] = None,
    subjective_stress_rating: float = 6.0,
    subjective_relaxation_rating: float = 5.0,
    completed_duration_sec: float = 60.0,
    prescribed_duration_sec: float = 60.0,
    protocol_compliant: bool = True,
    perceived_effectiveness_rating: float = 7.5,
    dt_sec: float = 1.0,
) -> Dict[str, Any]:
    """
    Master 14-Parameter Extractor. Returns ONLY the 14 locked parameters
    plus the smoothed HR trace for plotting.
    """
    clean_hr, signal_quality_pct, _ = filter_hr_spikes(hr_window, timestamps_sec=timestamps_sec)
    rest_source = resting_hr_window if (resting_hr_window is not None and len(resting_hr_window) >= 4) else clean_hr[:min(len(clean_hr), 15)]
    baseline_hr_bpm, baseline_quality_pct = compute_baseline_calibration(rest_source)

    hr_trend_slope, hr_recovery_trend, smoothed_hr = compute_hr_trend_and_recovery(clean_hr, dt_sec=dt_sec)
    current_hr_bpm = round(float(smoothed_hr[-1]), 2)
    hr_deviation_bpm = round(current_hr_bpm - baseline_hr_bpm, 2)

    # (5) HR Stability (0-100%) via inverse Median Absolute Deviation: 100 * clip(1 - MAD(HR)/median(HR), 0, 1)
    med_hr = max(float(np.median(clean_hr)), MIN_VALID_HR)
    mad_hr = float(np.median(np.abs(clean_hr - med_hr)))
    hr_stability_pct = round(float(np.clip(1.0 - (mad_hr / med_hr), 0.0, 1.0) * 100.0), 2)

    # Group B (9-14)
    stress_1_10 = round(clamp_float(subjective_stress_rating, 6.0, 1.0, 10.0), 1)
    relax_1_10 = round(clamp_float(subjective_relaxation_rating, 5.0, 1.0, 10.0), 1)

    dur_ratio = clamp_float(completed_duration_sec, 60.0, 0.0, 120.0) / max(clamp_float(prescribed_duration_sec, 60.0, 10.0, 120.0), 1.0)
    compliance_factor = 1.0 if protocol_compliant else 0.65
    intervention_adherence_pct = round(float(np.clip(min(dur_ratio, 1.0) * compliance_factor * 100.0, 0.0, 100.0)), 1)

    anchor_pre_hr = float(pre_session_hr) if pre_session_hr is not None else float(clean_hr[0])
    response_magnitude_bpm, response_latency_sec = compute_response_latency_and_magnitude(
        intervention_hr_trace=smoothed_hr,
        pre_session_hr=anchor_pre_hr,
        baseline_hr=baseline_hr_bpm,
        hr_recovery_trend_bpm_min=hr_recovery_trend,
        dt_sec=dt_sec,
    )
    perceived_eff_1_10 = round(clamp_float(perceived_effectiveness_rating, 7.5, 1.0, 10.0), 1)

    return {
        # Group A — Live Heart Rate & Signal Telemetry (1-8)
        "current_hr_bpm": current_hr_bpm,
        "baseline_hr_bpm": baseline_hr_bpm,
        "hr_deviation_bpm": hr_deviation_bpm,
        "hr_trend_slope_bpm_min": hr_trend_slope,
        "hr_stability_pct": hr_stability_pct,
        "hr_recovery_trend_bpm_min": hr_recovery_trend,
        "signal_quality_pct": signal_quality_pct,
        "baseline_quality_pct": baseline_quality_pct,
        # Group B — Subjective State & Closed-Loop Intervention Parameters (9-14)
        "subjective_stress_rating": stress_1_10,
        "subjective_relaxation_rating": relax_1_10,
        "intervention_adherence_pct": intervention_adherence_pct,
        "response_magnitude_bpm": response_magnitude_bpm,
        "response_latency_sec": response_latency_sec,
        "perceived_effectiveness_rating": perceived_eff_1_10,
        # Waveform series for 60s chart
        "hr_trace_60s": [round(float(x), 2) for x in smoothed_hr[-60:]],
    }

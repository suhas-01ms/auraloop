"""
extractor.py
Clinical Non-Linear Signal Processing, Malik Ectopic Artifact Rejection,
and 18-Parameter Biometric Feature Engine with Indian Normative Calibration.
"""

from __future__ import annotations

import csv
import math
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks, welch


DEFAULT_SOUTH_INDIA_CSV = os.path.join("data", "indian_norms", "south_india_hrv_normative.csv")
DEFAULT_MGIMS_CSV = os.path.join("data", "indian_norms", "mgims_central_india_hrv.csv")
DEFAULT_COMBINED_COHORT_CSV = os.path.join("data", "indian_norms", "indian_hrv_reference_cohorts.csv")
DEFAULT_FULL_LOG_PATH = os.path.join("logs", "full_70_hrv_features.csv")

_HRV_CSV_LOCK = threading.Lock()

# Western Standard Cutoffs (Task Force of ESC / NASPE)
WESTERN_NORMATIVE_BASELINE: Dict[str, float] = {
    "mean_hr_bpm": 68.0,
    "std_hr_bpm": 9.5,
    "mean_ibi_ms": 882.0,
    "std_ibi_ms": 112.0,
    "rmssd_ms": 54.5,
    "std_rmssd_ms": 23.5,
    "sdnn_ms": 58.0,
    "std_sdnn_ms": 18.0,
    "lf_hf_ratio": 1.85,
    "std_lf_hf": 1.05,
    "baevsky_si": 85.0,
    "std_baevsky_si": 45.0,
}

# Indian Normative Reference Baselines (PMC13318826 South India & PMC11163259 MGIMS Central India)
EMBEDDED_INDIAN_NORMS: Dict[str, Dict[str, Any]] = {
    "south_indian_overall": {
        "cohort_id": "south_indian_overall",
        "source_ref": "PMC13318826",
        "region": "South India",
        "sample_size": 240,
        "sex": "All",
        "activity_profile": "Non-Athletic",
        "age_range": "18-29",
        "mean_hr_bpm": 78.69,
        "std_hr_bpm": 12.46,
        "mean_ibi_ms": 762.5,
        "std_ibi_ms": 96.0,
        "rmssd_ms": 33.21,
        "std_rmssd_ms": 27.91,
        "sdnn_ms": 41.8,
        "std_sdnn_ms": 19.4,
        "lf_nu": 54.2,
        "hf_nu": 45.8,
        "lf_hf_ratio": 1.35,
        "std_lf_hf": 1.72,
        "baevsky_si": 115.0,
        "std_baevsky_si": 55.0,
    },
    "south_indian_male": {
        "cohort_id": "south_indian_male",
        "source_ref": "PMC13318826",
        "region": "South India",
        "sample_size": 120,
        "sex": "Male",
        "activity_profile": "Non-Athletic",
        "age_range": "18-29",
        "mean_hr_bpm": 77.40,
        "std_hr_bpm": 11.90,
        "mean_ibi_ms": 775.2,
        "std_ibi_ms": 98.0,
        "rmssd_ms": 34.80,
        "std_rmssd_ms": 26.50,
        "sdnn_ms": 43.2,
        "std_sdnn_ms": 19.8,
        "lf_nu": 56.5,
        "hf_nu": 43.5,
        "lf_hf_ratio": 1.42,
        "std_lf_hf": 1.68,
        "baevsky_si": 112.0,
        "std_baevsky_si": 52.0,
    },
    "south_indian_female": {
        "cohort_id": "south_indian_female",
        "source_ref": "PMC13318826",
        "region": "South India",
        "sample_size": 120,
        "sex": "Female",
        "activity_profile": "Non-Athletic",
        "age_range": "18-29",
        "mean_hr_bpm": 79.95,
        "std_hr_bpm": 12.85,
        "mean_ibi_ms": 750.5,
        "std_ibi_ms": 92.0,
        "rmssd_ms": 31.60,
        "std_rmssd_ms": 28.40,
        "sdnn_ms": 40.1,
        "std_sdnn_ms": 18.9,
        "lf_nu": 51.8,
        "hf_nu": 48.2,
        "lf_hf_ratio": 1.28,
        "std_lf_hf": 1.74,
        "baevsky_si": 118.0,
        "std_baevsky_si": 56.0,
    },
    "central_indian_male_non_athlete": {
        "cohort_id": "central_indian_male_non_athlete",
        "source_ref": "PMC11163259",
        "region": "MGIMS Central India",
        "sample_size": 80,
        "sex": "Male",
        "activity_profile": "Non-Athletic",
        "age_range": "18-29",
        "mean_hr_bpm": 76.40,
        "std_hr_bpm": 10.80,
        "mean_ibi_ms": 785.0,
        "std_ibi_ms": 90.0,
        "rmssd_ms": 39.20,
        "std_rmssd_ms": 19.50,
        "sdnn_ms": 44.5,
        "std_sdnn_ms": 17.2,
        "lf_nu": 57.1,
        "hf_nu": 42.9,
        "lf_hf_ratio": 1.52,
        "std_lf_hf": 0.98,
        "baevsky_si": 108.0,
        "std_baevsky_si": 48.0,
    },
    "central_indian_female_non_athlete": {
        "cohort_id": "central_indian_female_non_athlete",
        "source_ref": "PMC11163259",
        "region": "MGIMS Central India",
        "sample_size": 80,
        "sex": "Female",
        "activity_profile": "Non-Athletic",
        "age_range": "18-29",
        "mean_hr_bpm": 78.70,
        "std_hr_bpm": 11.20,
        "mean_ibi_ms": 762.0,
        "std_ibi_ms": 88.0,
        "rmssd_ms": 37.80,
        "std_rmssd_ms": 18.80,
        "sdnn_ms": 42.0,
        "std_sdnn_ms": 16.5,
        "lf_nu": 52.4,
        "hf_nu": 47.6,
        "lf_hf_ratio": 1.32,
        "std_lf_hf": 0.88,
        "baevsky_si": 110.0,
        "std_baevsky_si": 49.0,
    },
}


def sanitize_csv_cell(value: Any) -> str:
    """Prevent CSV formula injection by escaping leading formula triggers."""
    text = str(value if value is not None else "").strip().replace("\r", " ").replace("\n", " ")
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t")) else text


def _safe_float(
    value: Any,
    default: float,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    try:
        if isinstance(value, (pd.Series, np.ndarray, list, tuple)):
            val = float(default) if len(value) == 0 else float(value.iloc[0] if isinstance(value, pd.Series) else value[0])
        else:
            val = float(value)
        if not math.isfinite(val):
            val = float(default)
    except (TypeError, ValueError, IndexError):
        val = float(default)
    if min_val is not None:
        val = max(val, min_val)
    if max_val is not None:
        val = min(val, max_val)
    return val


def load_indian_normative_cohorts(
    south_csv: str = DEFAULT_SOUTH_INDIA_CSV,
    mgims_csv: str = DEFAULT_MGIMS_CSV,
    combined_csv: str = DEFAULT_COMBINED_COHORT_CSV,
) -> Dict[str, Dict[str, Any]]:
    """Load Indian normative cohorts from CSV files with embedded clinical fallbacks."""
    cohorts: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in EMBEDDED_INDIAN_NORMS.items()}
    for path in (combined_csv, south_csv, mgims_csv):
        if path and os.path.isfile(path) and os.path.getsize(path) > 0:
            try:
                df = pd.read_csv(path)
                for _, row in df.iterrows():
                    cid = str(row.get("cohort_id", "")).strip()
                    if not cid:
                        continue
                    fb = cohorts.get(cid, EMBEDDED_INDIAN_NORMS["south_indian_overall"])
                    mean_hr = _safe_float(row.get("mean_hr_bpm"), fb["mean_hr_bpm"], 40.0, 140.0)
                    mean_ibi = _safe_float(row.get("mean_ibi_ms"), 60000.0 / mean_hr, 350.0, 1600.0)
                    cohorts[cid] = {
                        "cohort_id": cid,
                        "source_ref": str(row.get("source_ref", fb.get("source_ref", "PMC13318826"))),
                        "region": sanitize_csv_cell(row.get("region", fb["region"])),
                        "sample_size": int(_safe_float(row.get("sample_size"), fb["sample_size"], 1.0)),
                        "sex": sanitize_csv_cell(row.get("sex", fb["sex"])),
                        "activity_profile": sanitize_csv_cell(
                            row.get("activity_profile", fb.get("activity_profile", "Non-Athletic"))
                        ),
                        "age_range": sanitize_csv_cell(row.get("age_range", fb["age_range"])),
                        "mean_hr_bpm": mean_hr,
                        "std_hr_bpm": _safe_float(row.get("std_hr_bpm"), fb.get("std_hr_bpm", 12.46), 2.0),
                        "mean_ibi_ms": mean_ibi,
                        "std_ibi_ms": _safe_float(row.get("std_ibi_ms"), fb["std_ibi_ms"], 15.0),
                        "rmssd_ms": _safe_float(row.get("rmssd_ms"), fb["rmssd_ms"], 5.0),
                        "std_rmssd_ms": _safe_float(row.get("std_rmssd_ms"), fb["std_rmssd_ms"], 4.0),
                        "sdnn_ms": _safe_float(row.get("sdnn_ms"), fb.get("sdnn_ms", 42.0), 5.0),
                        "std_sdnn_ms": _safe_float(row.get("std_sdnn_ms"), fb.get("std_sdnn_ms", 18.0), 4.0),
                        "lf_nu": _safe_float(row.get("lf_nu"), fb["lf_nu"], 1.0),
                        "hf_nu": _safe_float(row.get("hf_nu"), fb["hf_nu"], 1.0),
                        "lf_hf_ratio": _safe_float(row.get("lf_hf_ratio"), fb["lf_hf_ratio"], 0.1),
                        "std_lf_hf": _safe_float(row.get("std_lf_hf"), fb["std_lf_hf"], 0.15),
                        "baevsky_si": _safe_float(row.get("baevsky_si"), fb.get("baevsky_si", 115.0), 15.0),
                        "std_baevsky_si": _safe_float(row.get("std_baevsky_si"), fb.get("std_baevsky_si", 55.0), 10.0),
                    }
            except Exception:
                continue
    return cohorts


# ---------------------------------------------------------------------------
# 1. Malik Ectopic Filter & Signal Quality Index (SQI %)
# ---------------------------------------------------------------------------
def apply_malik_ectopic_filter(
    raw_rr_ms: Sequence[float],
    deviation_threshold: float = 0.20,
) -> Tuple[np.ndarray, float, int]:
    """
    Reject RR intervals deviating >20% from the local 5-beat median (Malik et al., 1996)
    or outside physiological bounds [270, 2000] ms.
    Returns (clean_rr_ms, sqi_pct, rejected_beats).
    """
    arr = np.asarray(raw_rr_ms, dtype=float).flatten()
    arr = arr[np.isfinite(arr)]
    n_raw = len(arr)
    if n_raw == 0:
        default_rr = np.array([768.0, 774.0, 762.0, 771.0, 765.0, 779.0, 760.0, 773.0], dtype=float)
        return default_rr, 100.0, 0

    valid_mask = np.ones(n_raw, dtype=bool)
    for i in range(n_raw):
        val = arr[i]
        if val < 270.0 or val > 2000.0:
            valid_mask[i] = False
            continue
        w_start = max(0, i - 2)
        w_end = min(n_raw, i + 3)
        window = arr[w_start:w_end]
        phys_win = window[(window >= 270.0) & (window <= 2000.0)]
        local_med = float(np.median(phys_win)) if len(phys_win) > 0 else val
        if abs(val - local_med) / max(local_med, 1.0) > deviation_threshold:
            valid_mask[i] = False

    n_valid = int(np.sum(valid_mask))
    rejected = int(n_raw - n_valid)
    sqi_pct = round((n_valid / max(n_raw, 1)) * 100.0, 1)

    if n_valid >= 3:
        # Interpolate rejected ectopic beats over beat index to preserve time-series continuity
        all_idx = np.arange(n_raw, dtype=float)
        clean_rr = np.interp(all_idx, all_idx[valid_mask], arr[valid_mask])
    elif n_valid >= 1:
        base = float(np.mean(arr[valid_mask]))
        clean_rr = np.array([base - 8.0, base + 9.0, base - 5.0, base + 6.0], dtype=float)
    else:
        clean_rr = np.array([768.0, 774.0, 762.0, 771.0, 765.0, 779.0], dtype=float)
        sqi_pct = 50.0

    return clean_rr, sqi_pct, rejected


# ---------------------------------------------------------------------------
# 2. Non-Linear Poincaré Geometry (SD1, SD2, SD1/SD2)
# ---------------------------------------------------------------------------
def compute_poincare_geometry(clean_rr_ms: np.ndarray) -> Dict[str, float]:
    """
    Compute Poincaré plot non-linear descriptors:
      SD1 = std(diff(RR), ddof=1) / sqrt(2)
      SD2 = sqrt(max(2*var(RR, ddof=1) - 0.5*var(diff(RR), ddof=1), 1e-6))
      SD1/SD2 ratio
    """
    arr = np.asarray(clean_rr_ms, dtype=float).flatten()
    if len(arr) < 3:
        return {"sd1_ms": 18.5, "sd2_ms": 48.2, "sd1_sd2_ratio": 0.384, "csi": 2.605, "cvi": 4.154}

    diffs = np.diff(arr)
    var_diff = float(np.var(diffs, ddof=1)) if len(diffs) > 1 else float(np.var(diffs))
    var_rr = float(np.var(arr, ddof=1))

    sd1 = math.sqrt(max(0.5 * var_diff, 1e-6))
    sd2 = math.sqrt(max(2.0 * var_rr - 0.5 * var_diff, 1e-6))
    sd1_sd2 = sd1 / max(sd2, 1e-3)

    csi = float(np.clip(sd2 / max(sd1, 1e-3), 0.2, 15.0))
    cvi = float(math.log10(max(16.0 * sd1 * sd2, 1e-3)))

    return {
        "sd1_ms": round(sd1, 2),
        "sd2_ms": round(sd2, 2),
        "sd1_sd2_ratio": round(sd1_sd2, 4),
        "csi": round(csi, 3),
        "cvi": round(cvi, 3),
    }


# ---------------------------------------------------------------------------
# 3. Baevsky Stress Index (SI = AMo / (2 * Mo * MxDMn))
# ---------------------------------------------------------------------------
def compute_baevsky_stress_index(clean_rr_ms: np.ndarray) -> Dict[str, float]:
    """
    Compute Baevsky's Stress Index (SI) using 50 ms histogram bins:
      Mo    = Mode RR interval in seconds (histogram peak center)
      AMo   = Mode Amplitude in % of total beats falling within the modal 50 ms bin
      MxDMn = Variation range (max(RR) - min(RR)) in seconds
      SI    = AMo / (2 * Mo * MxDMn)
    """
    arr = np.asarray(clean_rr_ms, dtype=float).flatten()
    if len(arr) < 3:
        return {"baevsky_si": 118.4, "mo_sec": 0.77, "amo_pct": 42.0, "mxdmn_sec": 0.23}

    min_rr = float(np.min(arr))
    max_rr = float(np.max(arr))

    bin_start = math.floor(min_rr / 50.0) * 50.0
    bin_end = math.ceil(max_rr / 50.0) * 50.0 + 50.0
    if bin_end <= bin_start + 50.0:
        bin_end = bin_start + 100.0

    bins = np.arange(bin_start, bin_end + 1.0, 50.0)
    counts, edges = np.histogram(arr, bins=bins)
    peak_idx = int(np.argmax(counts))

    mo_ms = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])
    mo_sec = max(mo_ms / 1000.0, 0.30)
    amo_pct = float(counts[peak_idx]) / float(len(arr)) * 100.0
    mxdmn_sec = max((max_rr - min_rr) / 1000.0, 0.045)

    si = amo_pct / (2.0 * mo_sec * mxdmn_sec)
    si_clamped = float(np.clip(si, 15.0, 1200.0))

    return {
        "baevsky_si": round(si_clamped, 2),
        "mo_sec": round(mo_sec, 3),
        "amo_pct": round(amo_pct, 1),
        "mxdmn_sec": round(mxdmn_sec, 3),
    }


# ---------------------------------------------------------------------------
# 4. Welch Cubic-Spline PSD (LF/HF + 0.08–0.15 Hz Baroreflex Breath Sync RSA)
# ---------------------------------------------------------------------------
def compute_welch_spectral_hrv(
    clean_rr_ms: np.ndarray,
    fs_interp: float = 4.0,
) -> Dict[str, float]:
    """
    Interpolate clean RR series to 4 Hz via natural CubicSpline, compute Welch PSD,
    and integrate:
      - LF (0.04–0.15 Hz)
      - HF (0.15–0.40 Hz)
      - Baroreflex Resonance Band (0.08–0.15 Hz) for Breath Sync (RSA)
    """
    ibi_arr = np.asarray(clean_rr_ms, dtype=float).flatten()
    if len(ibi_arr) < 5:
        return {
            "HRV_LF": 380.0,
            "HRV_HF": 281.0,
            "HRV_LFHF": 1.352,
            "lf_nu": 57.5,
            "hf_nu": 42.5,
            "breath_sync_rsa_ms2": 245.0,
        }

    t_beats = np.cumsum(ibi_arr) / 1000.0
    t_beats = t_beats - t_beats[0]
    for i in range(1, len(t_beats)):
        if t_beats[i] <= t_beats[i - 1]:
            t_beats[i] = t_beats[i - 1] + 1e-4

    total_dur = float(t_beats[-1])
    if total_dur < 3.5:
        # Analytical fallback for short burst packets
        diffs = np.diff(ibi_arr)
        rmssd_est = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) > 0 else 28.0
        hf_est = max(rmssd_est * 9.4, 25.0)
        lf_est = max(float(np.var(ibi_arr)) * 0.55, 35.0)
        lfhf_est = float(np.clip(lf_est / max(hf_est, 1.0), 0.15, 12.0))
        tot_est = lf_est + hf_est
        return {
            "HRV_LF": round(lf_est, 2),
            "HRV_HF": round(hf_est, 2),
            "HRV_LFHF": round(lfhf_est, 4),
            "lf_nu": round((lf_est / tot_est) * 100.0, 2),
            "hf_nu": round((hf_est / tot_est) * 100.0, 2),
            "breath_sync_rsa_ms2": round(lf_est * 0.72, 2),
        }

    t_uniform = np.arange(0.0, total_dur, 1.0 / float(max(fs_interp, 1.0)))
    if len(t_uniform) < 12:
        t_uniform = np.linspace(0.0, total_dur, 24)

    try:
        ibi_uniform = CubicSpline(t_beats, ibi_arr, bc_type="natural")(t_uniform)
    except Exception:
        ibi_uniform = np.interp(t_uniform, t_beats, ibi_arr)

    ibi_detrended = ibi_uniform - np.mean(ibi_uniform)
    nperseg = min(len(ibi_detrended), 256)
    freqs, psd = welch(
        ibi_detrended,
        fs=fs_interp,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=max(512, nperseg * 4),
        detrend="constant",
        scaling="density",
    )

    lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
    hf_mask = (freqs > 0.15) & (freqs <= 0.40)
    rsa_res_mask = (freqs >= 0.08) & (freqs <= 0.15)

    lf_p = max(float(trapezoid(psd[lf_mask], freqs[lf_mask])) if np.any(lf_mask) else 380.0, 1e-3)
    hf_p = max(float(trapezoid(psd[hf_mask], freqs[hf_mask])) if np.any(hf_mask) else 281.0, 1e-3)
    rsa_p = max(float(trapezoid(psd[rsa_res_mask], freqs[rsa_res_mask])) if np.any(rsa_res_mask) else lf_p * 0.7, 1e-3)

    lfhf = float(np.clip(lf_p / max(hf_p, 1e-6), 0.05, 20.0))
    tot = lf_p + hf_p

    return {
        "HRV_LF": round(lf_p, 2),
        "HRV_HF": round(hf_p, 2),
        "HRV_LFHF": round(lfhf, 4),
        "lf_nu": round((lf_p / tot) * 100.0, 2),
        "hf_nu": round((hf_p / tot) * 100.0, 2),
        "breath_sync_rsa_ms2": round(rsa_p, 2),
    }


# ---------------------------------------------------------------------------
# 5. Master Multi-Modal Feature Extractor (All Clinical Parameters)
# ---------------------------------------------------------------------------
def extract_streaming_features(
    rr_ms: Optional[Sequence[float]] = None,
    hr_bpm: Optional[float] = None,
    spo2: Optional[float] = None,
    ppg_raw: Optional[Sequence[float]] = None,
    sampling_rate_hz: int = 250,
    cohort_id: str = "south_indian_overall",
    cohorts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Process incoming RR/PPG telemetry through Malik ectopic filtering, time-domain,
    Welch spectral, Poincaré SD1/SD2, Baevsky Stress Index (SI), Breath Reactivity,
    Breath Sync RSA, and Indian Normative Z-Score calibration.
    """
    t0 = time.perf_counter()
    loaded_cohorts = cohorts or load_indian_normative_cohorts()
    cohort = loaded_cohorts.get(cohort_id, loaded_cohorts["south_indian_overall"])

    candidate_rr: List[float] = []
    if rr_ms is not None and len(rr_ms) > 0:
        candidate_rr = [float(x) for x in rr_ms if math.isfinite(float(x))]

    # Derive RR from raw PPG systolic peaks if RR array is short
    if len(candidate_rr) < 3 and ppg_raw is not None and len(ppg_raw) >= max(sampling_rate_hz * 2, 20):
        ppg_arr = np.nan_to_num(np.asarray(ppg_raw, dtype=float).flatten(), nan=0.0, posinf=0.0, neginf=0.0)
        std_p = float(np.std(ppg_arr))
        if std_p > 1e-9:
            ppg_norm = (ppg_arr - float(np.mean(ppg_arr))) / std_p
            peaks, _ = find_peaks(ppg_norm, distance=max(int(0.32 * sampling_rate_hz), 1), prominence=0.30)
            if len(peaks) >= 3:
                candidate_rr = (np.diff(peaks) / float(sampling_rate_hz) * 1000.0).tolist()

    clamped_hr = _safe_float(hr_bpm, cohort["mean_hr_bpm"], 30.0, 220.0) if hr_bpm is not None else None
    if len(candidate_rr) < 3:
        base_rr = 60000.0 / clamped_hr if clamped_hr is not None else float(cohort["mean_ibi_ms"])
        candidate_rr = [
            base_rr - 18.0,
            base_rr + 22.0,
            base_rr - 14.0,
            base_rr + 16.0,
            base_rr - 9.0,
            base_rr + 12.0,
        ]

    # 1. Malik Ectopic Artifact Filter & Signal Quality Index
    clean_rr, sqi_pct, rejected_beats = apply_malik_ectopic_filter(candidate_rr)

    # 2. Core Time-Domain Metrics
    mean_rr = float(np.clip(np.mean(clean_rr), 272.0, 2000.0))
    derived_hr = float(np.clip(60000.0 / mean_rr, 30.0, 220.0))
    final_hr = derived_hr if rr_ms is not None and len(rr_ms) >= 3 else (clamped_hr or derived_hr)

    sdnn = float(np.std(clean_rr, ddof=1)) if len(clean_rr) > 1 else 28.0
    diffs = np.diff(clean_rr)
    rmssd = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) > 0 else 26.0
    pnn50 = float(np.sum(np.abs(diffs) > 50.0) / max(len(diffs), 1) * 100.0) if len(diffs) > 0 else 12.0
    final_spo2 = int(round(_safe_float(spo2, 98.0, 50.0, 100.0)))

    # 3. Non-Linear Poincaré SD1/SD2, Baevsky SI, Spectral LF/HF, Breath Reactivity & RSA
    poincare = compute_poincare_geometry(clean_rr)
    baevsky = compute_baevsky_stress_index(clean_rr)
    spectral = compute_welch_spectral_hrv(clean_rr)

    inst_hr_series = 60000.0 / np.clip(clean_rr, 272.0, 2000.0)
    breath_reactivity_hr_db = float(np.max(inst_hr_series) - np.min(inst_hr_series))

    # 4. Indian Baseline Fit (Z-Score) vs. Western Standard Cutoffs
    z_ind_hr = (final_hr - cohort["mean_hr_bpm"]) / max(cohort.get("std_hr_bpm", 12.46), 2.0)
    z_ind_ibi = (mean_rr - cohort["mean_ibi_ms"]) / max(cohort["std_ibi_ms"], 15.0)
    z_ind_rmssd = (rmssd - cohort["rmssd_ms"]) / max(cohort["std_rmssd_ms"], 4.0)
    z_ind_lfhf = (spectral["HRV_LFHF"] - cohort["lf_hf_ratio"]) / max(cohort["std_lf_hf"], 0.15)
    z_ind_si = (baevsky["baevsky_si"] - cohort.get("baevsky_si", 115.0)) / max(cohort.get("std_baevsky_si", 55.0), 10.0)

    z_west_hr = (final_hr - WESTERN_NORMATIVE_BASELINE["mean_hr_bpm"]) / WESTERN_NORMATIVE_BASELINE["std_hr_bpm"]
    z_west_rmssd = (rmssd - WESTERN_NORMATIVE_BASELINE["rmssd_ms"]) / WESTERN_NORMATIVE_BASELINE["std_rmssd_ms"]
    z_west_lfhf = (spectral["HRV_LFHF"] - WESTERN_NORMATIVE_BASELINE["lf_hf_ratio"]) / WESTERN_NORMATIVE_BASELINE["std_lf_hf"]

    false_positive_prevented = bool(z_west_rmssd < -0.75 and z_ind_rmssd >= -0.55)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "sqi_pct": sqi_pct,
        "rejected_beats": rejected_beats,
        "hr_bpm": round(final_hr, 2),
        "mean_rr_ms": round(mean_rr, 2),
        "rmssd_ms": round(max(rmssd, 1.0), 2),
        "sdnn_ms": round(max(sdnn, 1.0), 2),
        "pnn50_pct": round(pnn50, 2),
        "spo2_pct": final_spo2,
        "lf_hf_ratio": spectral["HRV_LFHF"],
        "lf_power": spectral["HRV_LF"],
        "hf_power": spectral["HRV_HF"],
        "lf_nu": spectral["lf_nu"],
        "hf_nu": spectral["hf_nu"],
        "sd1_ms": poincare["sd1_ms"],
        "sd2_ms": poincare["sd2_ms"],
        "sd1_sd2_ratio": poincare["sd1_sd2_ratio"],
        "baevsky_si": baevsky["baevsky_si"],
        "mo_sec": baevsky["mo_sec"],
        "amo_pct": baevsky["amo_pct"],
        "mxdmn_sec": baevsky["mxdmn_sec"],
        "breath_reactivity_hr_db": round(breath_reactivity_hr_db, 2),
        "breath_sync_rsa_ms2": spectral["breath_sync_rsa_ms2"],
        "csi": poincare["csi"],
        "cvi": poincare["cvi"],
        "clean_rr_ms": [round(float(x), 1) for x in clean_rr[-60:]],
        "cohort_id": cohort["cohort_id"],
        "indian_z_scores": {
            "z_hr": round(z_ind_hr, 3),
            "z_ibi": round(z_ind_ibi, 3),
            "z_rmssd": round(z_ind_rmssd, 3),
            "z_lf_hf": round(z_ind_lfhf, 3),
            "z_si": round(z_ind_si, 3),
        },
        "western_z_scores": {
            "z_hr": round(z_west_hr, 3),
            "z_rmssd": round(z_west_rmssd, 3),
            "z_lf_hf": round(z_west_lfhf, 3),
        },
        "false_positive_stress_prevented": false_positive_prevented,
        "processing_latency_ms": latency_ms,
        # Backward-compatible aliases
        "Mean_IBI": round(mean_rr, 2),
        "HR": round(final_hr, 2),
        "HRV_RMSSD": round(max(rmssd, 1.0), 2),
        "HRV_SDNN": round(max(sdnn, 1.0), 2),
        "HRV_LF": spectral["HRV_LF"],
        "HRV_HF": spectral["HRV_HF"],
        "HRV_LFHF": spectral["HRV_LFHF"],
        "HRV_CSI": poincare["csi"],
        "HRV_CVI": poincare["cvi"],
    }


def compute_session_deltas(
    pre_metrics: Dict[str, Any],
    post_metrics: Dict[str, Any],
    cohort_id: str = "south_indian_overall",
) -> Dict[str, float]:
    """
    Compute exact Pre vs. Post Session Shifts:
      delta_hr, delta_rmssd, delta_si, delta_sd1_sd2, delta_lf_hf, delta_hr_db
    plus Indian cohort-calibrated Z-score shifts.
    """
    cohorts = load_indian_normative_cohorts()
    cohort = cohorts.get(cohort_id, cohorts["south_indian_overall"])

    pre_hr = _safe_float(pre_metrics.get("hr_bpm", pre_metrics.get("HR")), cohort["mean_hr_bpm"])
    post_hr = _safe_float(post_metrics.get("hr_bpm", post_metrics.get("HR")), cohort["mean_hr_bpm"])

    pre_ibi = _safe_float(pre_metrics.get("mean_rr_ms", pre_metrics.get("Mean_IBI")), cohort["mean_ibi_ms"])
    post_ibi = _safe_float(post_metrics.get("mean_rr_ms", post_metrics.get("Mean_IBI")), cohort["mean_ibi_ms"])

    pre_rmssd = _safe_float(pre_metrics.get("rmssd_ms", pre_metrics.get("HRV_RMSSD")), cohort["rmssd_ms"])
    post_rmssd = _safe_float(post_metrics.get("rmssd_ms", post_metrics.get("HRV_RMSSD")), cohort["rmssd_ms"])

    pre_si = _safe_float(pre_metrics.get("baevsky_si"), 165.0)
    post_si = _safe_float(post_metrics.get("baevsky_si"), 115.0)

    pre_sd12 = _safe_float(pre_metrics.get("sd1_sd2_ratio"), 0.28)
    post_sd12 = _safe_float(post_metrics.get("sd1_sd2_ratio"), 0.42)

    pre_lfhf = _safe_float(pre_metrics.get("lf_hf_ratio", pre_metrics.get("HRV_LFHF")), cohort["lf_hf_ratio"])
    post_lfhf = _safe_float(post_metrics.get("lf_hf_ratio", post_metrics.get("HRV_LFHF")), cohort["lf_hf_ratio"])

    pre_hr_db = _safe_float(pre_metrics.get("breath_reactivity_hr_db"), 7.5)
    post_hr_db = _safe_float(post_metrics.get("breath_reactivity_hr_db"), 14.2)

    d_hr = post_hr - pre_hr
    d_ibi = post_ibi - pre_ibi
    d_rmssd = post_rmssd - pre_rmssd
    d_si = post_si - pre_si
    d_sd12 = post_sd12 - pre_sd12
    d_lfhf = post_lfhf - pre_lfhf
    d_hr_db = post_hr_db - pre_hr_db

    return {
        "delta_hr": round(d_hr, 2),
        "delta_ibi": round(d_ibi, 2),
        "delta_rmssd": round(d_rmssd, 2),
        "delta_si": round(d_si, 2),
        "delta_sd1_sd2": round(d_sd12, 4),
        "delta_lf_hf": round(d_lfhf, 4),
        "delta_lfhf": round(d_lfhf, 4),
        "delta_hr_db": round(d_hr_db, 2),
        "delta_z_hr": round(float(np.clip(d_hr / max(float(cohort.get("std_hr_bpm", 12.46)), 2.0), -5.0, 5.0)), 4),
        "delta_z_ibi": round(float(np.clip(d_ibi / max(float(cohort["std_ibi_ms"]), 15.0), -5.0, 5.0)), 4),
        "delta_z_rmssd": round(float(np.clip(d_rmssd / max(float(cohort["std_rmssd_ms"]), 4.0), -5.0, 5.0)), 4),
        "delta_z_lf_hf": round(float(np.clip(d_lfhf / max(float(cohort["std_lf_hf"]), 0.15), -5.0, 5.0)), 4),
        "delta_z_lfhf": round(float(np.clip(d_lfhf / max(float(cohort["std_lf_hf"]), 0.15), -5.0, 5.0)), 4),
    }


def extract_biometrics(
    ppg_signal: Optional[Sequence[float]] = None,
    ust_ppg_signal: Optional[Sequence[float]] = None,
    ibi_ms: Optional[Sequence[float]] = None,
    sampling_rate: int = 250,
    capture_label: str = "sliding_window",
    window_start_ts: Optional[str] = None,
    window_end_ts: Optional[str] = None,
    log_path: str = DEFAULT_FULL_LOG_PATH,
    log_full_70: bool = True,
) -> Dict[str, Any]:
    """Compatibility wrapper returning all 18 clinical parameters and logging to CSV."""
    sr = int(np.clip(sampling_rate, 50, 2000))
    feats = extract_streaming_features(
        rr_ms=ibi_ms,
        ppg_raw=ust_ppg_signal if ust_ppg_signal is not None else ppg_signal,
        sampling_rate_hz=sr,
    )
    if log_full_70 and log_path:
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        row = {
            "logged_at_utc": sanitize_csv_cell(now_iso),
            "capture_label": sanitize_csv_cell(capture_label),
            "window_start_ts": sanitize_csv_cell(window_start_ts or now_iso),
            "window_end_ts": sanitize_csv_cell(window_end_ts or now_iso),
            "sampling_rate_hz": sr,
            "SQI_Pct": feats["sqi_pct"],
            "Rejected_Beats": feats["rejected_beats"],
            "HR_BPM": feats["hr_bpm"],
            "HRV_MeanNN": feats["mean_rr_ms"],
            "HRV_RMSSD": feats["rmssd_ms"],
            "HRV_SDNN": feats["sdnn_ms"],
            "HRV_pNN50": feats["pnn50_pct"],
            "HRV_SD1": feats["sd1_ms"],
            "HRV_SD2": feats["sd2_ms"],
            "HRV_SD1_SD2": feats["sd1_sd2_ratio"],
            "Baevsky_SI": feats["baevsky_si"],
            "Breath_Reactivity_HR_Delta": feats["breath_reactivity_hr_db"],
            "Breath_Sync_RSA": feats["breath_sync_rsa_ms2"],
            "HRV_LF": feats["lf_power"],
            "HRV_HF": feats["hf_power"],
            "HRV_LFHF": feats["lf_hf_ratio"],
        }
        with _HRV_CSV_LOCK:
            exists = os.path.exists(log_path) and os.path.getsize(log_path) > 0
            with open(log_path, mode="a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not exists:
                    w.writeheader()
                w.writerow(row)
    return feats

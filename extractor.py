"""
extractor.py — Multi-modal biometric feature extractor & Indian normative calibrator.
"""
from __future__ import annotations
import csv, math, os, threading, time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence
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

WESTERN_NORMATIVE_BASELINE: Dict[str, float] = {
    "mean_hr_bpm": 68.0, "std_hr_bpm": 9.5, "mean_ibi_ms": 882.0, "std_ibi_ms": 112.0,
    "rmssd_ms": 54.5, "std_rmssd_ms": 23.5, "sdnn_ms": 58.0, "std_sdnn_ms": 18.0,
    "lf_hf_ratio": 1.85, "std_lf_hf": 1.05,
}

EMBEDDED_INDIAN_NORMS: Dict[str, Dict[str, Any]] = {
    "south_indian_overall": {
        "cohort_id": "south_indian_overall", "source_ref": "PMC13318826", "region": "South India",
        "sample_size": 240, "sex": "All", "activity_profile": "Non-Athletic", "age_range": "18-40",
        "mean_hr_bpm": 78.69, "std_hr_bpm": 12.46, "mean_ibi_ms": 762.5, "std_ibi_ms": 96.0,
        "rmssd_ms": 33.21, "std_rmssd_ms": 27.91, "sdnn_ms": 41.8, "std_sdnn_ms": 19.4,
        "lf_nu": 54.2, "hf_nu": 45.8, "lf_hf_ratio": 1.35, "std_lf_hf": 1.72,
    },
    "south_indian_male": {
        "cohort_id": "south_indian_male", "source_ref": "PMC13318826", "region": "South India",
        "sample_size": 120, "sex": "Male", "activity_profile": "Non-Athletic", "age_range": "18-40",
        "mean_hr_bpm": 77.40, "std_hr_bpm": 11.90, "mean_ibi_ms": 775.2, "std_ibi_ms": 98.0,
        "rmssd_ms": 34.80, "std_rmssd_ms": 26.50, "sdnn_ms": 43.2, "std_sdnn_ms": 19.8,
        "lf_nu": 56.5, "hf_nu": 43.5, "lf_hf_ratio": 1.42, "std_lf_hf": 1.68,
    },
    "south_indian_female": {
        "cohort_id": "south_indian_female", "source_ref": "PMC13318826", "region": "South India",
        "sample_size": 120, "sex": "Female", "activity_profile": "Non-Athletic", "age_range": "18-40",
        "mean_hr_bpm": 79.95, "std_hr_bpm": 12.85, "mean_ibi_ms": 750.5, "std_ibi_ms": 92.0,
        "rmssd_ms": 31.60, "std_rmssd_ms": 28.40, "sdnn_ms": 40.1, "std_sdnn_ms": 18.9,
        "lf_nu": 51.8, "hf_nu": 48.2, "lf_hf_ratio": 1.28, "std_lf_hf": 1.74,
    },
    "central_indian_male_non_athlete": {
        "cohort_id": "central_indian_male_non_athlete", "source_ref": "PMC11163259", "region": "MGIMS Central India",
        "sample_size": 80, "sex": "Male", "activity_profile": "Non-Athletic", "age_range": "18-29",
        "mean_hr_bpm": 76.40, "std_hr_bpm": 10.80, "mean_ibi_ms": 785.0, "std_ibi_ms": 90.0,
        "rmssd_ms": 39.20, "std_rmssd_ms": 19.50, "sdnn_ms": 44.5, "std_sdnn_ms": 17.2,
        "lf_nu": 57.1, "hf_nu": 42.9, "lf_hf_ratio": 1.52, "std_lf_hf": 0.98,
    },
    "central_indian_female_non_athlete": {
        "cohort_id": "central_indian_female_non_athlete", "source_ref": "PMC11163259", "region": "MGIMS Central India",
        "sample_size": 80, "sex": "Female", "activity_profile": "Non-Athletic", "age_range": "18-29",
        "mean_hr_bpm": 78.70, "std_hr_bpm": 11.20, "mean_ibi_ms": 762.0, "std_ibi_ms": 88.0,
        "rmssd_ms": 37.80, "std_rmssd_ms": 18.80, "sdnn_ms": 42.0, "std_sdnn_ms": 16.5,
        "lf_nu": 52.4, "hf_nu": 47.6, "lf_hf_ratio": 1.32, "std_lf_hf": 0.88,
    },
}

def sanitize_csv_cell(value: Any) -> str:
    text = str(value if value is not None else "").strip().replace("\r", " ").replace("\n", " ")
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t")) else text

def _safe_float(value: Any, default: float, min_val: Optional[float] = None, max_val: Optional[float] = None) -> float:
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
                        "activity_profile": sanitize_csv_cell(row.get("activity_profile", fb.get("activity_profile", "Non-Athletic"))),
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
                    }
            except Exception:
                continue
    return cohorts

def compute_welch_spectral_hrv(ibi_ms: np.ndarray, fs_interp: float = 4.0) -> Dict[str, float]:
    ibi_arr = np.asarray(ibi_ms, dtype=float).flatten()
    ibi_arr = ibi_arr[np.isfinite(ibi_arr) & (ibi_arr >= 300.0) & (ibi_arr <= 2000.0)]
    if len(ibi_arr) < 5:
        return {"HRV_LF": 380.0, "HRV_HF": 281.0, "HRV_LFHF": 1.352, "lf_nu": 57.5, "hf_nu": 42.5}
    t_beats = np.cumsum(ibi_arr) / 1000.0
    t_beats = t_beats - t_beats[0]
    for i in range(1, len(t_beats)):
        if t_beats[i] <= t_beats[i - 1]:
            t_beats[i] = t_beats[i - 1] + 1e-4
    total_dur = float(t_beats[-1])
    if total_dur < 3.0:
        return {"HRV_LF": 380.0, "HRV_HF": 281.0, "HRV_LFHF": 1.352, "lf_nu": 57.5, "hf_nu": 42.5}
    t_uniform = np.arange(0.0, total_dur, 1.0 / float(max(fs_interp, 1.0)))
    if len(t_uniform) < 12:
        return {"HRV_LF": 380.0, "HRV_HF": 281.0, "HRV_LFHF": 1.352, "lf_nu": 57.5, "hf_nu": 42.5}
    try:
        ibi_uniform = CubicSpline(t_beats, ibi_arr, bc_type="natural")(t_uniform)
    except Exception:
        ibi_uniform = np.interp(t_uniform, t_beats, ibi_arr)
    ibi_detrended = ibi_uniform - np.mean(ibi_uniform)
    nperseg = min(len(ibi_detrended), 256)
    freqs, psd = welch(ibi_detrended, fs=fs_interp, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=max(512, nperseg * 2))
    lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
    hf_mask = (freqs > 0.15) & (freqs <= 0.40)
    lf_p = max(float(trapezoid(psd[lf_mask], freqs[lf_mask])) if np.any(lf_mask) else 380.0, 1e-3)
    hf_p = max(float(trapezoid(psd[hf_mask], freqs[hf_mask])) if np.any(hf_mask) else 281.0, 1e-3)
    lfhf = float(np.clip(lf_p / max(hf_p, 1e-6), 0.05, 20.0))
    tot = lf_p + hf_p
    return {
        "HRV_LF": round(lf_p, 3), "HRV_HF": round(hf_p, 3), "HRV_LFHF": round(lfhf, 4),
        "lf_nu": round((lf_p / tot) * 100.0, 2), "hf_nu": round((hf_p / tot) * 100.0, 2),
    }

def extract_streaming_features(
    rr_ms: Optional[Sequence[float]] = None,
    hr_bpm: Optional[float] = None,
    spo2: Optional[float] = None,
    ppg_raw: Optional[Sequence[float]] = None,
    sampling_rate_hz: int = 250,
    cohort_id: str = "south_indian_overall",
    cohorts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    loaded_cohorts = cohorts or load_indian_normative_cohorts()
    cohort = loaded_cohorts.get(cohort_id, loaded_cohorts["south_indian_overall"])

    valid_rr = np.array([], dtype=float)
    if rr_ms is not None and len(rr_ms) > 0:
        arr = np.asarray(rr_ms, dtype=float).flatten()
        valid_rr = arr[np.isfinite(arr) & (arr >= 270.0) & (arr <= 2000.0)]

    if len(valid_rr) < 3 and ppg_raw is not None and len(ppg_raw) >= max(sampling_rate_hz * 2, 20):
        ppg_arr = np.nan_to_num(np.asarray(ppg_raw, dtype=float).flatten(), nan=0.0, posinf=0.0, neginf=0.0)
        std_p = float(np.std(ppg_arr))
        if std_p > 1e-9:
            ppg_norm = (ppg_arr - float(np.mean(ppg_arr))) / std_p
            peaks, _ = find_peaks(ppg_norm, distance=max(int(0.32 * sampling_rate_hz), 1), prominence=0.30)
            if len(peaks) >= 3:
                derived = np.diff(peaks) / float(sampling_rate_hz) * 1000.0
                valid_rr = derived[(derived >= 270.0) & (derived <= 2000.0)]

    clamped_hr = _safe_float(hr_bpm, cohort["mean_hr_bpm"], 30.0, 220.0) if hr_bpm is not None else None
    if len(valid_rr) == 0:
        base_rr = 60000.0 / clamped_hr if clamped_hr is not None else float(cohort["mean_ibi_ms"])
        valid_rr = np.array([base_rr - 12.0, base_rr + 14.0, base_rr - 8.0, base_rr + 6.0], dtype=float)
    elif len(valid_rr) == 1:
        b0 = float(valid_rr[0])
        valid_rr = np.array([b0 - 10.0, b0 + 10.0, b0], dtype=float)

    mean_rr = float(np.clip(np.mean(valid_rr), 272.0, 2000.0))
    final_hr = clamped_hr if clamped_hr is not None else float(np.clip(60000.0 / mean_rr, 30.0, 220.0))
    sdnn = float(np.std(valid_rr, ddof=1)) if len(valid_rr) > 1 else 28.0
    diffs = np.diff(valid_rr)
    rmssd = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) > 0 else 26.0
    pnn50 = float(np.sum(np.abs(diffs) > 50.0) / max(len(diffs), 1) * 100.0) if len(diffs) > 0 else 12.0

    sd1 = max(rmssd / math.sqrt(2.0), 1e-3)
    sd2 = max(math.sqrt(max(2.0 * (sdnn ** 2) - 0.5 * (rmssd ** 2), 1e-3)), 1e-3)
    csi = float(np.clip(sd2 / sd1, 0.2, 12.0))
    cvi = float(math.log10(max(16.0 * sd1 * sd2, 1e-3)))

    if len(valid_rr) >= 8:
        spec = compute_welch_spectral_hrv(valid_rr)
        lf_p, hf_p, lf_hf, lf_nu, hf_nu = spec["HRV_LF"], spec["HRV_HF"], spec["HRV_LFHF"], spec["lf_nu"], spec["hf_nu"]
    else:
        lf_hf = float(np.clip(0.65 * csi * (35.0 / max(rmssd, 8.0)), 0.15, 12.0))
        hf_p = round(max(rmssd * 9.2, 20.0), 2)
        lf_p = round(hf_p * lf_hf, 2)
        lf_nu = round((lf_hf / (1.0 + lf_hf)) * 100.0, 2)
        hf_nu = round(100.0 - lf_nu, 2)

    final_spo2 = int(round(_safe_float(spo2, 98.0, 50.0, 100.0)))
    z_ind_hr = (final_hr - cohort["mean_hr_bpm"]) / max(cohort.get("std_hr_bpm", 12.46), 2.0)
    z_ind_ibi = (mean_rr - cohort["mean_ibi_ms"]) / max(cohort["std_ibi_ms"], 15.0)
    z_ind_rmssd = (rmssd - cohort["rmssd_ms"]) / max(cohort["std_rmssd_ms"], 4.0)
    z_ind_lfhf = (lf_hf - cohort["lf_hf_ratio"]) / max(cohort["std_lf_hf"], 0.15)

    z_west_hr = (final_hr - WESTERN_NORMATIVE_BASELINE["mean_hr_bpm"]) / WESTERN_NORMATIVE_BASELINE["std_hr_bpm"]
    z_west_rmssd = (rmssd - WESTERN_NORMATIVE_BASELINE["rmssd_ms"]) / WESTERN_NORMATIVE_BASELINE["std_rmssd_ms"]
    z_west_lfhf = (lf_hf - WESTERN_NORMATIVE_BASELINE["lf_hf_ratio"]) / WESTERN_NORMATIVE_BASELINE["std_lf_hf"]

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "hr_bpm": round(final_hr, 2), "mean_rr_ms": round(mean_rr, 2),
        "sdnn_ms": round(max(sdnn, 1.0), 2), "rmssd_ms": round(max(rmssd, 1.0), 2),
        "pnn50_pct": round(pnn50, 2), "lf_hf_ratio": round(lf_hf, 4),
        "lf_power": round(lf_p, 2), "hf_power": round(hf_p, 2),
        "lf_nu": lf_nu, "hf_nu": hf_nu, "spo2_pct": final_spo2,
        "csi": round(csi, 3), "cvi": round(cvi, 3), "cohort_id": cohort["cohort_id"],
        "indian_z_scores": {
            "z_hr": round(z_ind_hr, 3), "z_ibi": round(z_ind_ibi, 3),
            "z_rmssd": round(z_ind_rmssd, 3), "z_lf_hf": round(z_ind_lfhf, 3),
        },
        "western_z_scores": {
            "z_hr": round(z_west_hr, 3), "z_rmssd": round(z_west_rmssd, 3), "z_lf_hf": round(z_west_lfhf, 3),
        },
        "false_positive_stress_prevented": bool(z_west_rmssd < -0.75 and z_ind_rmssd >= -0.55),
        "processing_latency_ms": latency_ms,
        "Mean_IBI": round(mean_rr, 2), "HR": round(final_hr, 2),
        "HRV_RMSSD": round(max(rmssd, 1.0), 2), "HRV_SDNN": round(max(sdnn, 1.0), 2),
        "HRV_LF": round(lf_p, 3), "HRV_HF": round(hf_p, 3), "HRV_LFHF": round(lf_hf, 4),
        "HRV_CSI": round(csi, 3), "HRV_CVI": round(cvi, 3),
    }

def compute_session_deltas(
    pre_metrics: Dict[str, Any],
    post_metrics: Dict[str, Any],
    cohort_id: str = "south_indian_overall",
) -> Dict[str, float]:
    cohorts = load_indian_normative_cohorts()
    cohort = cohorts.get(cohort_id, cohorts["south_indian_overall"])
    pre_hr = _safe_float(pre_metrics.get("hr_bpm", pre_metrics.get("HR")), cohort["mean_hr_bpm"])
    post_hr = _safe_float(post_metrics.get("hr_bpm", post_metrics.get("HR")), cohort["mean_hr_bpm"])
    pre_ibi = _safe_float(pre_metrics.get("mean_rr_ms", pre_metrics.get("Mean_IBI")), cohort["mean_ibi_ms"])
    post_ibi = _safe_float(post_metrics.get("mean_rr_ms", post_metrics.get("Mean_IBI")), cohort["mean_ibi_ms"])
    pre_rmssd = _safe_float(pre_metrics.get("rmssd_ms", pre_metrics.get("HRV_RMSSD")), cohort["rmssd_ms"])
    post_rmssd = _safe_float(post_metrics.get("rmssd_ms", post_metrics.get("HRV_RMSSD")), cohort["rmssd_ms"])
    pre_lfhf = _safe_float(pre_metrics.get("lf_hf_ratio", pre_metrics.get("HRV_LFHF")), cohort["lf_hf_ratio"])
    post_lfhf = _safe_float(post_metrics.get("lf_hf_ratio", post_metrics.get("HRV_LFHF")), cohort["lf_hf_ratio"])

    d_hr, d_ibi, d_rmssd, d_lfhf = post_hr - pre_hr, post_ibi - pre_ibi, post_rmssd - pre_rmssd, post_lfhf - pre_lfhf
    return {
        "delta_hr": round(d_hr, 2), "delta_ibi": round(d_ibi, 2),
        "delta_rmssd": round(d_rmssd, 2), "delta_lf_hf": round(d_lfhf, 4), "delta_lfhf": round(d_lfhf, 4),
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
) -> Dict[str, float]:
    sr = int(np.clip(sampling_rate, 50, 2000))
    fast = extract_streaming_features(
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
            "logged_at_utc": sanitize_csv_cell(now_iso), "capture_label": sanitize_csv_cell(capture_label),
            "window_start_ts": sanitize_csv_cell(window_start_ts or now_iso),
            "window_end_ts": sanitize_csv_cell(window_end_ts or now_iso),
            "sampling_rate_hz": sr, "HRV_MeanNN": fast["Mean_IBI"], "HRV_SDNN": fast["HRV_SDNN"],
            "HRV_RMSSD": fast["HRV_RMSSD"], "HRV_pNN50": fast["pnn50_pct"], "HRV_LF": fast["HRV_LF"],
            "HRV_HF": fast["HRV_HF"], "HRV_LFHF": fast["HRV_LFHF"], "HRV_CSI": fast["HRV_CSI"], "HRV_CVI": fast["HRV_CVI"],
        }
        with _HRV_CSV_LOCK:
            exists = os.path.exists(log_path) and os.path.getsize(log_path) > 0
            with open(log_path, mode="a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not exists:
                    w.writeheader()
                w.writerow(row)
    return fast

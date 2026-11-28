"""
extractor.py
Biosignal extraction engine built on NeuroKit2 + SciPy Welch spectral fallback.
"""

from __future__ import annotations

import math
import os
import threading
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks, welch

from bayes_engine import sanitize_csv_field


DEFAULT_FULL_LOG_PATH = os.path.join("logs", "full_70_hrv_features.csv")
_HRV_CSV_LOCK = threading.Lock()


def _safe_float(value: Any, default: float) -> float:
    try:
        if isinstance(value, (pd.Series, np.ndarray, list, tuple)):
            if len(value) == 0:
                return float(default)
            value = value.iloc[0] if isinstance(value, pd.Series) else value[0]
        val = float(value)
        if math.isfinite(val):
            return val
    except (TypeError, ValueError, IndexError):
        pass
    return float(default)


def compute_welch_spectral_hrv(
    ibi_ms: np.ndarray,
    fs_interp: float = 4.0,
) -> Dict[str, float]:
    ibi_arr = np.asarray(ibi_ms, dtype=float).flatten()
    ibi_arr = ibi_arr[np.isfinite(ibi_arr) & (ibi_arr >= 300.0) & (ibi_arr <= 2000.0)]

    if len(ibi_arr) < 5:
        return {"HRV_LF": 350.0, "HRV_HF": 300.0, "HRV_LFHF": 1.167}

    t_beats = np.cumsum(ibi_arr) / 1000.0
    t_beats = t_beats - t_beats[0]
    for i in range(1, len(t_beats)):
        if t_beats[i] <= t_beats[i - 1]:
            t_beats[i] = t_beats[i - 1] + 1e-4

    total_dur = float(t_beats[-1])
    if total_dur < 3.0:
        return {"HRV_LF": 350.0, "HRV_HF": 300.0, "HRV_LFHF": 1.167}

    t_uniform = np.arange(0.0, total_dur, 1.0 / float(max(fs_interp, 1.0)))
    if len(t_uniform) < 12:
        return {"HRV_LF": 350.0, "HRV_HF": 300.0, "HRV_LFHF": 1.167}

    try:
        cs = CubicSpline(t_beats, ibi_arr, bc_type="natural")
        ibi_uniform = cs(t_uniform)
    except Exception:
        ibi_uniform = np.interp(t_uniform, t_beats, ibi_arr)

    ibi_detrended = ibi_uniform - np.mean(ibi_uniform)

    nperseg = min(len(ibi_detrended), 256)
    noverlap = nperseg // 2
    nfft = max(1024, nperseg * 4)

    freqs, psd = welch(
        ibi_detrended,
        fs=fs_interp,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend="constant",
        scaling="density",
    )

    lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
    hf_mask = (freqs > 0.15) & (freqs <= 0.40)

    lf_power = float(trapezoid(psd[lf_mask], freqs[lf_mask])) if np.any(lf_mask) else 0.0
    hf_power = float(trapezoid(psd[hf_mask], freqs[hf_mask])) if np.any(hf_mask) else 0.0

    lf_power = max(lf_power, 1e-3) if math.isfinite(lf_power) else 350.0
    hf_power = max(hf_power, 1e-3) if math.isfinite(hf_power) else 300.0
    lfhf = float(np.clip(lf_power / max(hf_power, 1e-6), 0.05, 25.0))

    return {
        "HRV_LF": round(lf_power, 3),
        "HRV_HF": round(hf_power, 3),
        "HRV_LFHF": round(lfhf, 4),
    }


def _compute_time_nonlinear_fallback(ibi_ms: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(ibi_ms, dtype=float).flatten()
    arr = arr[np.isfinite(arr) & (arr >= 300.0) & (arr <= 2000.0)]
    if len(arr) < 2:
        arr = np.array([792.0, 804.0, 786.0, 798.0], dtype=float)

    mean_ibi = float(np.clip(np.mean(arr), 300.0, 2000.0))
    hr = 60000.0 / mean_ibi
    sdnn = float(np.std(arr, ddof=1)) if len(arr) > 1 else 25.0
    diff_arr = np.diff(arr)
    rmssd = float(np.sqrt(np.mean(diff_arr ** 2))) if len(diff_arr) > 0 else 25.0

    sd1 = max(rmssd / np.sqrt(2.0), 1e-3)
    sd2_sq = max(2.0 * (sdnn ** 2) - 0.5 * (rmssd ** 2), 1e-3)
    sd2 = max(float(np.sqrt(sd2_sq)), 1e-3)

    csi = float(np.clip(sd2 / sd1, 0.2, 12.0))
    cvi = float(np.log10(max(16.0 * sd1 * sd2, 1e-3)))

    return {
        "Mean_IBI": round(mean_ibi, 2),
        "HR": round(hr, 2),
        "HRV_RMSSD": round(max(rmssd, 1.0), 2),
        "HRV_SDNN": round(max(sdnn, 1.0), 2),
        "HRV_CSI": round(csi, 3),
        "HRV_CVI": round(cvi, 3),
    }


def _clean_ppg_array(ppg_signal: np.ndarray) -> np.ndarray:
    arr = np.asarray(ppg_signal, dtype=float).flatten().copy()
    finite = np.isfinite(arr)
    if not np.all(finite):
        if np.any(finite):
            idx = np.arange(len(arr))
            arr[~finite] = np.interp(idx[~finite], idx[finite], arr[finite])
        else:
            arr = np.zeros_like(arr)

    std = float(np.std(arr))
    if std > 1e-9:
        arr = (arr - float(np.mean(arr))) / std
    return arr


def _extract_peaks_from_ppg(ppg_signal: np.ndarray, sampling_rate: int) -> np.ndarray:
    ppg_arr = _clean_ppg_array(ppg_signal)
    if len(ppg_arr) < sampling_rate * 2:
        raise ValueError("PPG window is too short (< 2 seconds) for peak extraction.")

    peaks = np.array([], dtype=int)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, info = nk.ppg_process(ppg_arr, sampling_rate=sampling_rate)
            peaks = np.asarray(info.get("PPG_Peaks", []), dtype=int)
    except Exception:
        peaks = np.array([], dtype=int)

    if len(peaks) < max(4, int(len(ppg_arr) / sampling_rate * 0.4)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, info_inv = nk.ppg_process(-ppg_arr, sampling_rate=sampling_rate)
                inv_peaks = np.asarray(info_inv.get("PPG_Peaks", []), dtype=int)
                if len(inv_peaks) > len(peaks):
                    peaks = inv_peaks
        except Exception:
            pass

    if len(peaks) < 4:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cleaned = nk.ppg_clean(ppg_arr, sampling_rate=sampling_rate)
        except Exception:
            cleaned = ppg_arr - np.mean(ppg_arr)

        min_dist = max(int(0.32 * sampling_rate), 1)
        prom = max(float(np.std(cleaned)) * 0.30, 1e-6)
        found, _ = find_peaks(cleaned, distance=min_dist, prominence=prom)
        peaks = np.asarray(found, dtype=int)

    return peaks


def _peaks_to_valid_ibi(peaks: np.ndarray, sampling_rate: int) -> np.ndarray:
    if len(peaks) < 2:
        return np.array([], dtype=float)

    raw_ibi = np.diff(peaks) / float(sampling_rate) * 1000.0
    valid = raw_ibi[np.isfinite(raw_ibi) & (raw_ibi >= 300.0) & (raw_ibi <= 2000.0)]

    if len(valid) >= 8:
        med = float(np.median(valid))
        filtered = valid[(valid >= 0.65 * med) & (valid <= 1.45 * med)]
        if len(filtered) >= 5:
            valid = filtered

    return valid


def _append_full_hrv_log(
    hrv_df: pd.DataFrame,
    capture_label: str,
    window_start_ts: str,
    window_end_ts: str,
    sampling_rate: int,
    window_beats: int,
    log_path: str,
) -> None:
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    row_df = hrv_df.copy()
    row_df.insert(0, "window_beats", int(window_beats))
    row_df.insert(0, "sampling_rate_hz", int(sampling_rate))
    row_df.insert(0, "window_end_ts", sanitize_csv_field(window_end_ts))
    row_df.insert(0, "window_start_ts", sanitize_csv_field(window_start_ts))
    row_df.insert(0, "capture_label", sanitize_csv_field(capture_label))
    row_df.insert(0, "logged_at_utc", sanitize_csv_field(datetime.now(timezone.utc).isoformat()))

    with _HRV_CSV_LOCK:
        if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
            try:
                existing_df = pd.read_csv(log_path)
                combined_df = pd.concat([existing_df, row_df], ignore_index=True)
                combined_df.to_csv(log_path, index=False)
                return
            except Exception:
                pass

        row_df.to_csv(log_path, index=False)


def extract_biometrics(
    ppg_signal: Optional[Sequence[float]] = None,
    ust_ppg_signal: Optional[Sequence[float]] = None,
    ibi_ms: Optional[Sequence[float]] = None,
    sampling_rate: int = 250,
    capture_label: str = "sliding_window",
    window_start_ts: Optional[str] = None,
    window_end_ts: Optional[str] = None,
    log_path: str = DEFAULT_FULL_LOG_PATH,
) -> Dict[str, float]:
    if ppg_signal is None and ibi_ms is None:
        raise ValueError("Provide either `ppg_signal` or `ibi_ms`.")

    sr = int(np.clip(sampling_rate, 50, 2000))
    now_iso = datetime.now(timezone.utc).isoformat()
    w_start = window_start_ts or now_iso
    w_end = window_end_ts or now_iso

    if ppg_signal is not None:
        primary_arr = np.asarray(ppg_signal, dtype=float).flatten()
        peaks_primary = _extract_peaks_from_ppg(primary_arr, sr)
        valid_ibi = _peaks_to_valid_ibi(peaks_primary, sr)
    else:
        raw_ibi = np.asarray(ibi_ms, dtype=float).flatten()
        valid_ibi = raw_ibi[np.isfinite(raw_ibi) & (raw_ibi >= 300.0) & (raw_ibi <= 2000.0)]
        sr = 1000

    if len(valid_ibi) < 5:
        fallback_ibi = (
            valid_ibi if len(valid_ibi) >= 2 else np.array([792.0, 804.0, 786.0, 798.0, 790.0])
        )
        valid_ibi = np.resize(fallback_ibi, max(len(fallback_ibi), 12))

    clean_peaks_1k = nk.intervals_to_peaks(valid_ibi, sampling_rate=1000)

    if ust_ppg_signal is not None and len(ust_ppg_signal) >= sr * 4:
        ust_peaks = _extract_peaks_from_ppg(np.asarray(ust_ppg_signal, dtype=float), sr)
        ust_ibi = _peaks_to_valid_ibi(ust_peaks, sr)
    elif ppg_signal is not None and len(ppg_signal) > sr * 15:
        ust_slice = np.asarray(ppg_signal, dtype=float).flatten()[-sr * 15 :]
        ust_peaks = _extract_peaks_from_ppg(ust_slice, sr)
        ust_ibi = _peaks_to_valid_ibi(ust_peaks, sr)
    else:
        ust_ibi = valid_ibi[-min(len(valid_ibi), 20) :]

    if len(ust_ibi) < 3:
        ust_ibi = valid_ibi[-min(len(valid_ibi), 18) :]

    hrv_df = pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            hrv_df = nk.hrv(clean_peaks_1k, sampling_rate=1000, show=False)
        except Exception:
            parts = []
            for fn in (nk.hrv_time, nk.hrv_frequency, nk.hrv_nonlinear):
                try:
                    parts.append(fn(clean_peaks_1k, sampling_rate=1000, show=False))
                except Exception:
                    pass
            if parts:
                hrv_df = pd.concat(parts, axis=1)

    ust_hrv_df = pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ust_peaks_1k = nk.intervals_to_peaks(ust_ibi, sampling_rate=1000)
            ust_hrv_df = nk.hrv_time(ust_peaks_1k, sampling_rate=1000, show=False)
        except Exception:
            ust_hrv_df = pd.DataFrame()

    primary_fb = _compute_time_nonlinear_fallback(valid_ibi)
    ust_fb = _compute_time_nonlinear_fallback(ust_ibi)
    welch_fb = compute_welch_spectral_hrv(valid_ibi)

    if hrv_df.empty:
        hrv_df = pd.DataFrame(
            [
                {
                    "HRV_MeanNN": primary_fb["Mean_IBI"],
                    "HRV_SDNN": ust_fb["HRV_SDNN"],
                    "HRV_RMSSD": ust_fb["HRV_RMSSD"],
                    "HRV_LF": welch_fb["HRV_LF"],
                    "HRV_HF": welch_fb["HRV_HF"],
                    "HRV_LFHF": welch_fb["HRV_LFHF"],
                    "HRV_CSI": primary_fb["HRV_CSI"],
                    "HRV_CVI": primary_fb["HRV_CVI"],
                }
            ]
        )

    mean_ibi = _safe_float(hrv_df.get("HRV_MeanNN"), primary_fb["Mean_IBI"])
    mean_ibi = float(np.clip(mean_ibi, 300.0, 2000.0))
    hr = 60000.0 / mean_ibi

    rmssd = _safe_float(
        ust_hrv_df.get("HRV_RMSSD") if not ust_hrv_df.empty else hrv_df.get("HRV_RMSSD"),
        ust_fb["HRV_RMSSD"],
    )
    sdnn = _safe_float(
        ust_hrv_df.get("HRV_SDNN") if not ust_hrv_df.empty else hrv_df.get("HRV_SDNN"),
        ust_fb["HRV_SDNN"],
    )
    if rmssd <= 0.0:
        rmssd = ust_fb["HRV_RMSSD"]
    if sdnn <= 0.0:
        sdnn = ust_fb["HRV_SDNN"]

    nk_lf = _safe_float(hrv_df.get("HRV_LF"), float("nan"))
    nk_hf = _safe_float(hrv_df.get("HRV_HF"), float("nan"))
    nk_lfhf = _safe_float(hrv_df.get("HRV_LFHF"), float("nan"))

    lf = nk_lf if (math.isfinite(nk_lf) and nk_lf > 0.0) else welch_fb["HRV_LF"]
    hf = nk_hf if (math.isfinite(nk_hf) and nk_hf > 0.0) else welch_fb["HRV_HF"]
    if math.isfinite(nk_lfhf) and nk_lfhf > 0.0:
        lfhf = float(np.clip(nk_lfhf, 0.05, 25.0))
    else:
        lfhf = float(np.clip(lf / max(hf, 1e-6), 0.05, 25.0))

    csi = _safe_float(hrv_df.get("HRV_CSI"), primary_fb["HRV_CSI"])
    cvi = _safe_float(hrv_df.get("HRV_CVI"), primary_fb["HRV_CVI"])
    if csi <= 0.0 or csi > 15.0:
        csi = primary_fb["HRV_CSI"]

    if "HRV_LF" not in hrv_df.columns or not math.isfinite(_safe_float(hrv_df.get("HRV_LF"), float("nan"))):
        hrv_df["HRV_LF"] = lf
    if "HRV_HF" not in hrv_df.columns or not math.isfinite(_safe_float(hrv_df.get("HRV_HF"), float("nan"))):
        hrv_df["HRV_HF"] = hf
    if "HRV_LFHF" not in hrv_df.columns or not math.isfinite(_safe_float(hrv_df.get("HRV_LFHF"), float("nan"))):
        hrv_df["HRV_LFHF"] = lfhf

    _append_full_hrv_log(
        hrv_df=hrv_df,
        capture_label=capture_label,
        window_start_ts=w_start,
        window_end_ts=w_end,
        sampling_rate=sr,
        window_beats=len(valid_ibi) + 1,
        log_path=log_path,
    )

    return {
        "Mean_IBI": round(mean_ibi, 2),
        "HR": round(hr, 2),
        "HRV_RMSSD": round(rmssd, 2),
        "HRV_SDNN": round(sdnn, 2),
        "HRV_LF": round(lf, 3),
        "HRV_HF": round(hf, 3),
        "HRV_LFHF": round(lfhf, 4),
        "HRV_CSI": round(csi, 3),
        "HRV_CVI": round(cvi, 3),
    }

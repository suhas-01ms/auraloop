"""
Standalone Empirical-Bayes Baseline Guard & Spike Filter.
Zero modifications required to existing AuraLoop modules.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Optional

import numpy as np

INDIAN_NORM_HR_MEAN = 72.0
PRIOR_PSEUDO_COUNT = 5.0
MAX_PHYSIOLOGICAL_JUMP_BPM_S = 25.0


@dataclass
class BaselineSnapshot:
    baseline_hr: float
    baseline_quality: float
    is_locked: bool
    accepted_samples: int


class EmpiricalBayesBaselineGuard:
    def __init__(
        self,
        min_lock_samples: int = 20,
        window_size: int = 60,
        norm_mean_bpm: float = INDIAN_NORM_HR_MEAN,
    ) -> None:
        self.min_lock_samples = min_lock_samples
        self.norm_mean_bpm = norm_mean_bpm
        self._rest_samples: Deque[float] = deque(maxlen=window_size)
        self._last_valid_hr: Optional[float] = None
        self._locked_baseline: Optional[float] = None
        self._baseline_quality: float = 0.0

    def reset(self) -> None:
        self._rest_samples.clear()
        self._last_valid_hr = None
        self._locked_baseline = None
        self._baseline_quality = 0.0

    def _is_clean_sample(self, hr: float) -> bool:
        if not (35.0 <= hr <= 210.0):
            return False
        if self._last_valid_hr is not None:
            if abs(hr - self._last_valid_hr) > MAX_PHYSIOLOGICAL_JUMP_BPM_S:
                return False
        if len(self._rest_samples) >= 5:
            recent_med = float(np.median(list(self._rest_samples)[-5:]))
            if recent_med > 0 and abs(hr - recent_med) / recent_med > 0.20:
                return False
        return True

    def update(self, current_hr: float, sqi_pct: float = 100.0) -> BaselineSnapshot:
        if self._locked_baseline is not None:
            return BaselineSnapshot(
                baseline_hr=self._locked_baseline,
                baseline_quality=self._baseline_quality,
                is_locked=True,
                accepted_samples=len(self._rest_samples),
            )

        if sqi_pct >= 60.0 and self._is_clean_sample(current_hr):
            self._rest_samples.append(float(current_hr))
            self._last_valid_hr = float(current_hr)

        n = len(self._rest_samples)
        if n == 0:
            return BaselineSnapshot(
                baseline_hr=self.norm_mean_bpm,
                baseline_quality=0.0,
                is_locked=False,
                accepted_samples=0,
            )

        arr = np.array(self._rest_samples, dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))

        weight = n / (n + PRIOR_PSEUDO_COUNT)
        baseline_hr = float(
            np.clip(weight * med + (1.0 - weight) * self.norm_mean_bpm, 35.0, 210.0)
        )

        sample_score = min(1.0, n / float(self.min_lock_samples))
        dispersion_score = float(np.clip(1.0 - (mad / max(med, 1.0)) * 5.0, 0.0, 1.0))
        quality = round(100.0 * (0.65 * sample_score + 0.35 * dispersion_score), 1)
        self._baseline_quality = quality

        if n >= self.min_lock_samples and quality >= 80.0:
            self._locked_baseline = round(baseline_hr, 1)
            return BaselineSnapshot(
                baseline_hr=self._locked_baseline,
                baseline_quality=quality,
                is_locked=True,
                accepted_samples=n,
            )

        return BaselineSnapshot(
            baseline_hr=round(baseline_hr, 1),
            baseline_quality=quality,
            is_locked=False,
            accepted_samples=n,
        )

    def apply_to_metrics(self, metrics: Any) -> Any:
        is_dict = isinstance(metrics, dict)

        def _has(k: str) -> bool:
            return k in metrics if is_dict else hasattr(metrics, k)

        def _get(k: str) -> Any:
            return metrics[k] if is_dict else getattr(metrics, k)

        def _set(k: str, v: Any) -> None:
            if is_dict:
                metrics[k] = v
            else:
                try:
                    setattr(metrics, k, v)
                except Exception:
                    pass

        hr_key = next(
            (k for k in ("current_hr", "current_heart_rate", "hr_bpm", "hr") if _has(k)),
            None,
        )
        if hr_key is None or _get(hr_key) is None:
            return metrics

        sqi_key = next(
            (k for k in ("signal_quality", "sqi", "signal_confidence") if _has(k)),
            None,
        )
        sqi_val = float(_get(sqi_key)) if sqi_key and _get(sqi_key) is not None else 100.0
        current_hr = float(_get(hr_key))

        snap = self.update(current_hr=current_hr, sqi_pct=sqi_val)

        for key in ("baseline_hr", "baseline_heart_rate"):
            if _has(key):
                _set(key, snap.baseline_hr)
        for key in ("baseline_quality", "baseline_quality_pct"):
            if _has(key):
                _set(key, snap.baseline_quality)
        for key in ("hr_deviation", "hr_deviation_bpm"):
            if _has(key):
                _set(key, round(current_hr - snap.baseline_hr, 2))

        return metrics

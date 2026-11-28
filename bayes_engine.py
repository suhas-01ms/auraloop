"""
bayes_engine.py
Exact discrete Bayesian hypothesis tracker, Expected Information Gain (EIG)
evaluator, and Thompson Sampling Multi-Armed Bandit controller calibrated to
Indian population HRV reference norms.
"""

from __future__ import annotations

import math
import os
import re
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal


HYPOTHESES: Dict[str, str] = {
    "H1_stress": "Acute Sympathetic Overdrive",
    "H2_fatigue": "Cognitive / Mental Fatigue",
    "H3_somatic": "Somatic Load / Dehydration",
}

INTERVENTIONS: Dict[str, Dict[str, str]] = {
    "A1_breathing": {
        "title": "60s Paced Resonance Breathing",
        "instructions": (
            "Inhale smoothly through your nose for 4 seconds, pause gently, "
            "and exhale slowly for 6 seconds to stimulate vagal recovery."
        ),
    },
    "A2_sensory_rest": {
        "title": "60s Eyes-Closed Sensory Offload",
        "instructions": (
            "Close your eyes, look away from all screens, soften your jaw "
            "and shoulders, and rest in passive silence."
        ),
    },
    "A3_hydration_stretch": {
        "title": "60s Hydration + Posture Reset",
        "instructions": (
            "Stand or elongate your spine, decompress your neck and shoulders, "
            "and slowly drink 150–200 ml of water."
        ),
    },
}

HYPOTHESIS_IDS: Tuple[str, ...] = tuple(HYPOTHESES.keys())
INTERVENTION_IDS: Tuple[str, ...] = tuple(INTERVENTIONS.keys())

DEFAULT_COHORT_CSV_PATH = os.path.join("data", "indian_norms", "indian_hrv_reference_cohorts.csv")
DEFAULT_CONVERGENCE_LOG_PATH = os.path.join("logs", "convergence_log.csv")
DEFAULT_COHORT_ID = "south_indian_overall"
CONVERGENCE_THRESHOLD = 0.80

_CSV_LOCK = threading.Lock()
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-\.]+$")

EMBEDDED_INDIAN_COHORTS: Dict[str, Dict[str, Any]] = {
    "south_indian_overall": {
        "cohort_id": "south_indian_overall",
        "region": "South India",
        "sample_size": 200,
        "sex": "All",
        "age_range": "18-30",
        "mean_ibi_ms": 792.0,
        "std_ibi_ms": 96.0,
        "mean_hr_bpm": 75.8,
        "rmssd_ms": 42.5,
        "std_rmssd_ms": 21.0,
        "lf_nu": 54.2,
        "hf_nu": 45.8,
        "lf_hf_ratio": 1.38,
        "std_lf_hf": 0.92,
    },
    "south_indian_male": {
        "cohort_id": "south_indian_male",
        "region": "South India",
        "sample_size": 100,
        "sex": "Male",
        "age_range": "18-30",
        "mean_ibi_ms": 808.0,
        "std_ibi_ms": 98.0,
        "mean_hr_bpm": 74.3,
        "rmssd_ms": 44.0,
        "std_rmssd_ms": 22.0,
        "lf_nu": 56.5,
        "hf_nu": 43.5,
        "lf_hf_ratio": 1.48,
        "std_lf_hf": 0.96,
    },
    "south_indian_female": {
        "cohort_id": "south_indian_female",
        "region": "South India",
        "sample_size": 100,
        "sex": "Female",
        "age_range": "18-30",
        "mean_ibi_ms": 776.0,
        "std_ibi_ms": 92.0,
        "mean_hr_bpm": 77.3,
        "rmssd_ms": 41.0,
        "std_rmssd_ms": 20.0,
        "lf_nu": 51.8,
        "hf_nu": 48.2,
        "lf_hf_ratio": 1.28,
        "std_lf_hf": 0.85,
    },
    "central_indian_male_non_athlete": {
        "cohort_id": "central_indian_male_non_athlete",
        "region": "Central India",
        "sample_size": 80,
        "sex": "Male",
        "age_range": "18-25",
        "mean_ibi_ms": 785.0,
        "std_ibi_ms": 90.0,
        "mean_hr_bpm": 76.4,
        "rmssd_ms": 39.2,
        "std_rmssd_ms": 19.5,
        "lf_nu": 57.1,
        "hf_nu": 42.9,
        "lf_hf_ratio": 1.52,
        "std_lf_hf": 0.98,
    },
    "central_indian_female_non_athlete": {
        "cohort_id": "central_indian_female_non_athlete",
        "region": "Central India",
        "sample_size": 80,
        "sex": "Female",
        "age_range": "18-25",
        "mean_ibi_ms": 762.0,
        "std_ibi_ms": 88.0,
        "mean_hr_bpm": 78.7,
        "rmssd_ms": 37.8,
        "std_rmssd_ms": 18.8,
        "lf_nu": 52.4,
        "hf_nu": 47.6,
        "lf_hf_ratio": 1.32,
        "std_lf_hf": 0.88,
    },
}


def sanitize_csv_field(value: Any) -> str:
    """Prevent CSV formula injection by neutralizing leading dangerous characters."""
    text = str(value if value is not None else "").strip()
    text = text.replace("\r", " ").replace("\n", " ")
    if text.startswith(("=", "+", "-", "@", "\t")):
        return f"'{text}"
    return text


def _safe_num(val: Any, default: float, min_val: Optional[float] = None) -> float:
    """Parse finite numeric value safely with optional lower clamp."""
    try:
        num = float(val)
        if not math.isfinite(num):
            num = float(default)
    except (TypeError, ValueError):
        num = float(default)
    if min_val is not None:
        num = max(num, min_val)
    return num


def load_indian_cohorts(csv_path: str = DEFAULT_COHORT_CSV_PATH) -> Dict[str, Dict[str, Any]]:
    """Dynamically load Indian normative HRV reference cohorts from CSV via pandas."""
    cohorts: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in EMBEDDED_INDIAN_COHORTS.items()}

    if csv_path and os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            df = pd.read_csv(csv_path)
            if "cohort_id" in df.columns and len(df) > 0:
                loaded: Dict[str, Dict[str, Any]] = {}
                for _, row in df.iterrows():
                    cid = str(row["cohort_id"]).strip()
                    if not cid or not _SAFE_ID_RE.match(cid):
                        continue
                    fb = cohorts.get(cid, EMBEDDED_INDIAN_COHORTS[DEFAULT_COHORT_ID])
                    loaded[cid] = {
                        "cohort_id": cid,
                        "region": sanitize_csv_field(row.get("region", fb["region"])),
                        "sample_size": int(_safe_num(row.get("sample_size"), fb["sample_size"], 1.0)),
                        "sex": sanitize_csv_field(row.get("sex", fb["sex"])),
                        "age_range": sanitize_csv_field(row.get("age_range", fb["age_range"])),
                        "mean_ibi_ms": _safe_num(row.get("mean_ibi_ms"), fb["mean_ibi_ms"], 350.0),
                        "std_ibi_ms": _safe_num(row.get("std_ibi_ms"), fb["std_ibi_ms"], 15.0),
                        "mean_hr_bpm": _safe_num(row.get("mean_hr_bpm"), fb["mean_hr_bpm"], 40.0),
                        "rmssd_ms": _safe_num(row.get("rmssd_ms"), fb["rmssd_ms"], 5.0),
                        "std_rmssd_ms": _safe_num(row.get("std_rmssd_ms"), fb["std_rmssd_ms"], 4.0),
                        "lf_nu": _safe_num(row.get("lf_nu"), fb["lf_nu"], 1.0),
                        "hf_nu": _safe_num(row.get("hf_nu"), fb["hf_nu"], 1.0),
                        "lf_hf_ratio": _safe_num(row.get("lf_hf_ratio"), fb["lf_hf_ratio"], 0.1),
                        "std_lf_hf": _safe_num(row.get("std_lf_hf"), fb["std_lf_hf"], 0.15),
                    }
                if loaded:
                    return loaded
        except Exception:
            pass

    return cohorts


def get_cohort_reference(
    cohort_id: str = DEFAULT_COHORT_ID,
    csv_path: str = DEFAULT_COHORT_CSV_PATH,
) -> Dict[str, Any]:
    """Return normative parameters for a specific Indian cohort_id."""
    cohorts = load_indian_cohorts(csv_path=csv_path)
    if cohort_id in cohorts:
        return dict(cohorts[cohort_id])
    if DEFAULT_COHORT_ID in cohorts:
        return dict(cohorts[DEFAULT_COHORT_ID])
    return dict(next(iter(cohorts.values())))


def _build_cov(
    stds: Tuple[float, float, float],
    rho_ibi_rmssd: float = 0.35,
    rho_ibi_lfhf: float = -0.30,
    rho_rmssd_lfhf: float = -0.35,
) -> np.ndarray:
    """Construct a strictly symmetric positive-definite 3x3 covariance matrix."""
    s0, s1, s2 = stds
    corr = np.array(
        [
            [1.0, rho_ibi_rmssd, rho_ibi_lfhf],
            [rho_ibi_rmssd, 1.0, rho_rmssd_lfhf],
            [rho_ibi_lfhf, rho_rmssd_lfhf, 1.0],
        ],
        dtype=float,
    )
    diag = np.diag([s0, s1, s2])
    cov = diag @ corr @ diag
    return 0.5 * (cov + cov.T) + np.eye(3, dtype=float) * 1e-6


Z_LIKELIHOOD_MATRIX: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
    "A1_breathing": {
        "H1_stress": {
            "mu": np.array([0.82, 0.78, -0.95], dtype=float),
            "cov": _build_cov((0.46, 0.48, 0.56)),
        },
        "H2_fatigue": {
            "mu": np.array([0.22, 0.18, -0.22], dtype=float),
            "cov": _build_cov((0.42, 0.44, 0.48)),
        },
        "H3_somatic": {
            "mu": np.array([0.08, 0.06, -0.05], dtype=float),
            "cov": _build_cov((0.42, 0.44, 0.48)),
        },
    },
    "A2_sensory_rest": {
        "H1_stress": {
            "mu": np.array([0.18, 0.16, -0.20], dtype=float),
            "cov": _build_cov((0.42, 0.44, 0.48)),
        },
        "H2_fatigue": {
            "mu": np.array([0.72, 0.68, -0.82], dtype=float),
            "cov": _build_cov((0.46, 0.48, 0.52)),
        },
        "H3_somatic": {
            "mu": np.array([0.10, 0.08, -0.08], dtype=float),
            "cov": _build_cov((0.42, 0.44, 0.48)),
        },
    },
    "A3_hydration_stretch": {
        "H1_stress": {
            "mu": np.array([0.05, 0.04, 0.05], dtype=float),
            "cov": _build_cov((0.42, 0.44, 0.48)),
        },
        "H2_fatigue": {
            "mu": np.array([0.16, 0.14, -0.15], dtype=float),
            "cov": _build_cov((0.42, 0.44, 0.48)),
        },
        "H3_somatic": {
            "mu": np.array([0.76, 0.72, -0.88], dtype=float),
            "cov": _build_cov((0.46, 0.48, 0.54)),
        },
    },
}

WEARABLE_NOISE_RAW = np.array([8.0, 2.5, 0.12], dtype=float)


class BayesianBiometricEngine:
    """Autonomous Closed-Loop Bayesian & Thompson Sampling Bandit Controller."""

    def __init__(
        self,
        log_path: str = DEFAULT_CONVERGENCE_LOG_PATH,
        cohort_csv_path: str = DEFAULT_COHORT_CSV_PATH,
        cohort_id: str = DEFAULT_COHORT_ID,
        convergence_threshold: float = CONVERGENCE_THRESHOLD,
        seed: int = 42,
    ) -> None:
        self.log_path = log_path
        self.cohort_csv_path = cohort_csv_path
        self.cohorts = load_indian_cohorts(csv_path=cohort_csv_path)
        self.cohort_id = cohort_id if cohort_id in self.cohorts else DEFAULT_COHORT_ID
        self.convergence_threshold = float(np.clip(convergence_threshold, 0.5, 0.99))
        self.rng = np.random.default_rng(seed)

        self.posteriors: Dict[str, float] = {h: 1.0 / len(HYPOTHESIS_IDS) for h in HYPOTHESIS_IDS}
        self.bandit_alpha: Dict[str, float] = {a: 1.5 for a in INTERVENTION_IDS}
        self.bandit_beta: Dict[str, float] = {a: 1.5 for a in INTERVENTION_IDS}
        self.iteration: int = 0

    def get_cohort(self, cohort_id: Optional[str] = None) -> Dict[str, Any]:
        cid = cohort_id or self.cohort_id
        if cid in self.cohorts:
            return dict(self.cohorts[cid])
        if DEFAULT_COHORT_ID in self.cohorts:
            return dict(self.cohorts[DEFAULT_COHORT_ID])
        return dict(next(iter(self.cohorts.values())))

    def set_cohort(self, cohort_id: str) -> Dict[str, Any]:
        if cohort_id in self.cohorts:
            self.cohort_id = cohort_id
        return self.get_cohort(self.cohort_id)

    def reset(self) -> None:
        self.posteriors = {h: 1.0 / len(HYPOTHESIS_IDS) for h in HYPOTHESIS_IDS}
        self.bandit_alpha = {a: 1.5 for a in INTERVENTION_IDS}
        self.bandit_beta = {a: 1.5 for a in INTERVENTION_IDS}
        self.iteration = 0

    @staticmethod
    def normalize_probs(probs: Dict[str, float], floor: float = 1e-4) -> Dict[str, float]:
        cleaned: Dict[str, float] = {}
        for h in HYPOTHESIS_IDS:
            val = _safe_num(probs.get(h), 1.0 / len(HYPOTHESIS_IDS), floor)
            cleaned[h] = val
        total = sum(cleaned.values())
        if total <= 0.0 or not math.isfinite(total):
            return {h: 1.0 / len(HYPOTHESIS_IDS) for h in HYPOTHESIS_IDS}
        return {h: cleaned[h] / total for h in HYPOTHESIS_IDS}

    def set_priors(self, priors: Dict[str, float]) -> Dict[str, float]:
        self.posteriors = self.normalize_probs(priors, floor=0.02)
        return dict(self.posteriors)

    @staticmethod
    def shannon_entropy(probs: Dict[str, float]) -> float:
        entropy = 0.0
        for h in HYPOTHESIS_IDS:
            p = _safe_num(probs.get(h), 0.0)
            if p > 1e-12:
                entropy -= p * math.log2(p)
        return float(max(entropy, 0.0))

    @property
    def is_converged(self) -> bool:
        return max(self.posteriors.values()) >= self.convergence_threshold

    def compute_cohort_z_deltas(
        self,
        pre_metrics: Dict[str, float],
        post_metrics: Dict[str, float],
        cohort_id: str = DEFAULT_COHORT_ID,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        cohort = self.get_cohort(cohort_id)
        std_ibi = max(float(cohort["std_ibi_ms"]), 15.0)
        std_rmssd = max(float(cohort["std_rmssd_ms"]), 4.0)
        std_lfhf = max(float(cohort["std_lf_hf"]), 0.15)

        pre_ibi = _safe_num(pre_metrics.get("Mean_IBI"), cohort["mean_ibi_ms"])
        post_ibi = _safe_num(post_metrics.get("Mean_IBI"), cohort["mean_ibi_ms"])
        pre_rmssd = _safe_num(pre_metrics.get("HRV_RMSSD"), cohort["rmssd_ms"])
        post_rmssd = _safe_num(post_metrics.get("HRV_RMSSD"), cohort["rmssd_ms"])
        pre_lfhf = _safe_num(pre_metrics.get("HRV_LFHF"), cohort["lf_hf_ratio"])
        post_lfhf = _safe_num(post_metrics.get("HRV_LFHF"), cohort["lf_hf_ratio"])

        d_ibi = float(post_ibi - pre_ibi)
        d_rmssd = float(post_rmssd - pre_rmssd)
        d_lfhf = float(post_lfhf - pre_lfhf)

        dz_ibi = float(np.clip(d_ibi / std_ibi, -6.0, 6.0))
        dz_rmssd = float(np.clip(d_rmssd / std_rmssd, -6.0, 6.0))
        dz_lfhf = float(np.clip(d_lfhf / std_lfhf, -6.0, 6.0))

        z_vec = np.array([dz_ibi, dz_rmssd, dz_lfhf], dtype=float)
        details = {
            "delta_ibi": round(d_ibi, 2),
            "delta_rmssd": round(d_rmssd, 2),
            "delta_lfhf": round(d_lfhf, 4),
            "delta_z_ibi": round(dz_ibi, 4),
            "delta_z_rmssd": round(dz_rmssd, 4),
            "delta_z_lfhf": round(dz_lfhf, 4),
        }
        return z_vec, details

    def _effective_z_cov(self, base_cov: np.ndarray, cohort_id: str) -> np.ndarray:
        cohort = self.get_cohort(cohort_id)
        cohort_stds = np.array(
            [
                max(float(cohort["std_ibi_ms"]), 15.0),
                max(float(cohort["std_rmssd_ms"]), 4.0),
                max(float(cohort["std_lf_hf"]), 0.15),
            ],
            dtype=float,
        )
        sensor_z_var = (WEARABLE_NOISE_RAW / cohort_stds) ** 2
        cov = base_cov + np.diag(sensor_z_var) + np.eye(3, dtype=float) * 1e-6
        return 0.5 * (cov + cov.T)

    def _compute_posterior_batch(
        self,
        prior_vec: np.ndarray,
        action_id: str,
        z_deltas_batch: np.ndarray,
        cohort_id: str = DEFAULT_COHORT_ID,
    ) -> np.ndarray:
        z_2d = np.atleast_2d(np.asarray(z_deltas_batch, dtype=float))
        z_2d = np.nan_to_num(z_2d, nan=0.0, posinf=6.0, neginf=-6.0)
        log_priors = np.log(np.clip(prior_vec, 1e-12, 1.0))
        log_joints = np.zeros((len(z_2d), len(HYPOTHESIS_IDS)), dtype=float)

        for idx, hyp in enumerate(HYPOTHESIS_IDS):
            params = Z_LIKELIHOOD_MATRIX[action_id][hyp]
            eff_cov = self._effective_z_cov(params["cov"], cohort_id=cohort_id)
            log_lik = multivariate_normal.logpdf(
                z_2d,
                mean=params["mu"],
                cov=eff_cov,
                allow_singular=True,
            )
            log_joints[:, idx] = log_priors[idx] + np.atleast_1d(log_lik)

        max_log = np.max(log_joints, axis=1, keepdims=True)
        unnorm = np.exp(np.clip(log_joints - max_log, -500.0, 0.0))
        denom = np.sum(unnorm, axis=1, keepdims=True)
        denom = np.where(denom <= 0.0, 1.0, denom)
        return unnorm / denom

    def expected_information_gain(
        self,
        action_id: str,
        cohort_id: str = DEFAULT_COHORT_ID,
        n_samples: int = 300,
    ) -> float:
        if action_id not in Z_LIKELIHOOD_MATRIX:
            raise ValueError(f"Unknown intervention action: {action_id}")

        cid = cohort_id or self.cohort_id
        n_samples = int(np.clip(n_samples, 30, 5000))
        current_entropy = self.shannon_entropy(self.posteriors)
        prior_vec = np.array([self.posteriors[h] for h in HYPOTHESIS_IDS], dtype=float)
        prior_vec = prior_vec / np.sum(prior_vec)

        rng_eig = np.random.default_rng(101)
        counts = rng_eig.multinomial(n_samples, prior_vec)
        sampled_z = []

        for idx, hyp in enumerate(HYPOTHESIS_IDS):
            c = int(counts[idx])
            if c <= 0:
                continue
            params = Z_LIKELIHOOD_MATRIX[action_id][hyp]
            eff_cov = self._effective_z_cov(params["cov"], cohort_id=cid)
            draws = rng_eig.multivariate_normal(mean=params["mu"], cov=eff_cov, size=c)
            sampled_z.append(np.atleast_2d(draws))

        z_batch = np.vstack(sampled_z)
        post_batch = self._compute_posterior_batch(
            prior_vec, action_id, z_batch, cohort_id=cid
        )

        clipped = np.clip(post_batch, 1e-12, 1.0)
        expected_post_entropy = float(np.mean(-np.sum(clipped * np.log2(clipped), axis=1)))
        return float(max(current_entropy - expected_post_entropy, 0.0))

    def select_next_intervention(
        self,
        blocked_actions: Optional[Iterable[str]] = None,
        cohort_id: str = DEFAULT_COHORT_ID,
    ) -> Dict[str, Any]:
        cid = cohort_id or self.cohort_id
        blocked_set = {a for a in (blocked_actions or []) if a in INTERVENTION_IDS}
        available = [a for a in INTERVENTION_IDS if a not in blocked_set]

        if not available:
            raise ValueError(
                "All micro-interventions are blocked. Unblock at least one intervention to continue."
            )

        thompson_samples: Dict[str, float] = {}
        eig_by_action: Dict[str, float] = {}
        combined_scores: Dict[str, float] = {}

        for a in available:
            alpha = max(float(self.bandit_alpha[a]), 1e-3)
            beta = max(float(self.bandit_beta[a]), 1e-3)
            theta = float(self.rng.beta(alpha, beta))
            eig = self.expected_information_gain(a, cohort_id=cid)
            thompson_samples[a] = round(theta, 4)
            eig_by_action[a] = round(eig, 4)
            combined_scores[a] = theta * (1.0 + 1.5 * eig)

        selected_action = max(available, key=lambda a: combined_scores[a])

        return {
            "action": selected_action,
            "title": INTERVENTIONS[selected_action]["title"],
            "instructions": INTERVENTIONS[selected_action]["instructions"],
            "cohort_id": cid,
            "thompson_sample": thompson_samples[selected_action],
            "eig_bits": eig_by_action[selected_action],
            "all_thompson_samples": thompson_samples,
            "all_eig_bits": eig_by_action,
            "blocked_actions": sorted(blocked_set),
        }

    def update_posterior(
        self,
        action: str,
        pre_metrics: Dict[str, float],
        post_metrics: Dict[str, float],
        cohort_id: str = DEFAULT_COHORT_ID,
        pre_window_bounds: Optional[Tuple[str, str]] = None,
        post_window_bounds: Optional[Tuple[str, str]] = None,
        eig_bits: Optional[float] = None,
        thompson_sample: Optional[float] = None,
    ) -> Dict[str, Any]:
        if action not in Z_LIKELIHOOD_MATRIX:
            raise ValueError(f"Unknown intervention action: {action}")

        cid = cohort_id or self.cohort_id
        self.cohort_id = cid if cid in self.cohorts else DEFAULT_COHORT_ID
        self.iteration += 1

        prior_snapshot = dict(self.posteriors)
        entropy_pre = self.shannon_entropy(prior_snapshot)

        z_vec, delta_details = self.compute_cohort_z_deltas(
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            cohort_id=self.cohort_id,
        )

        prior_vec = np.array([prior_snapshot[h] for h in HYPOTHESIS_IDS], dtype=float)
        post_vec = self._compute_posterior_batch(
            prior_vec, action, z_vec.reshape(1, 3), cohort_id=self.cohort_id
        )[0]

        new_posteriors = {h: float(post_vec[i]) for i, h in enumerate(HYPOTHESIS_IDS)}
        self.posteriors = self.normalize_probs(new_posteriors, floor=1e-4)
        entropy_post = self.shannon_entropy(self.posteriors)

        max_entropy = math.log2(len(HYPOTHESIS_IDS))
        info_gain_norm = max(entropy_pre - entropy_post, 0.0) / max_entropy
        linear_vagal = float(np.clip(z_vec[0] * 0.9 + z_vec[1] * 0.9 - z_vec[2] * 0.8, -30.0, 30.0))
        vagal_recovery = 1.0 / (1.0 + math.exp(-linear_vagal))
        reward = float(
            np.clip(0.55 * min(info_gain_norm * 2.5, 1.0) + 0.45 * vagal_recovery, 0.0, 1.0)
        )

        self.bandit_alpha[action] += reward
        self.bandit_beta[action] += (1.0 - reward)

        top_hyp = max(HYPOTHESIS_IDS, key=lambda h: self.posteriors[h])
        top_prob = self.posteriors[top_hyp]
        converged = top_prob >= self.convergence_threshold

        now_iso = datetime.now(timezone.utc).isoformat()
        pre_bounds = pre_window_bounds or (now_iso, now_iso)
        post_bounds = post_window_bounds or (now_iso, now_iso)

        result = {
            "iteration": self.iteration,
            "cohort_id": self.cohort_id,
            "action": action,
            "deltas": delta_details,
            "priors": prior_snapshot,
            "posteriors": dict(self.posteriors),
            "entropy_pre": round(entropy_pre, 4),
            "entropy_post": round(entropy_post, 4),
            "eig_bits": round(_safe_num(eig_bits, 0.0), 4),
            "thompson_sample": round(_safe_num(thompson_sample, 0.0), 4),
            "reward": round(reward, 4),
            "top_hypothesis": top_hyp,
            "top_probability": round(top_prob, 4),
            "converged": converged,
            "pre_window_bounds": pre_bounds,
            "post_window_bounds": post_bounds,
        }

        self._append_convergence_log(pre_metrics, post_metrics, result)
        return result

    def update_beliefs(
        self,
        action: str,
        pre_metrics: Dict[str, float],
        post_metrics: Dict[str, float],
        pre_window_bounds: Optional[Tuple[str, str]] = None,
        post_window_bounds: Optional[Tuple[str, str]] = None,
        eig_bits: Optional[float] = None,
        thompson_sample: Optional[float] = None,
        cohort_id: str = DEFAULT_COHORT_ID,
    ) -> Dict[str, Any]:
        return self.update_posterior(
            action=action,
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            cohort_id=cohort_id,
            pre_window_bounds=pre_window_bounds,
            post_window_bounds=post_window_bounds,
            eig_bits=eig_bits,
            thompson_sample=thompson_sample,
        )

    def _append_convergence_log(
        self,
        pre_metrics: Dict[str, float],
        post_metrics: Dict[str, float],
        result: Dict[str, Any],
    ) -> None:
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        row_df = pd.DataFrame(
            [
                {
                    "logged_at_utc": sanitize_csv_field(datetime.now(timezone.utc).isoformat()),
                    "iteration": int(result["iteration"]),
                    "cohort_id": sanitize_csv_field(result["cohort_id"]),
                    "action": sanitize_csv_field(result["action"]),
                    "pre_window_start": sanitize_csv_field(result["pre_window_bounds"][0]),
                    "pre_window_end": sanitize_csv_field(result["pre_window_bounds"][1]),
                    "post_window_start": sanitize_csv_field(result["post_window_bounds"][0]),
                    "post_window_end": sanitize_csv_field(result["post_window_bounds"][1]),
                    "pre_Mean_IBI": _safe_num(pre_metrics.get("Mean_IBI"), 0.0),
                    "pre_HRV_RMSSD": _safe_num(pre_metrics.get("HRV_RMSSD"), 0.0),
                    "pre_HRV_SDNN": _safe_num(pre_metrics.get("HRV_SDNN"), 0.0),
                    "pre_HRV_LFHF": _safe_num(pre_metrics.get("HRV_LFHF"), 0.0),
                    "post_Mean_IBI": _safe_num(post_metrics.get("Mean_IBI"), 0.0),
                    "post_HRV_RMSSD": _safe_num(post_metrics.get("HRV_RMSSD"), 0.0),
                    "post_HRV_SDNN": _safe_num(post_metrics.get("HRV_SDNN"), 0.0),
                    "post_HRV_LFHF": _safe_num(post_metrics.get("HRV_LFHF"), 0.0),
                    "delta_ibi": result["deltas"]["delta_ibi"],
                    "delta_rmssd": result["deltas"]["delta_rmssd"],
                    "delta_lfhf": result["deltas"]["delta_lfhf"],
                    "delta_z_ibi": result["deltas"]["delta_z_ibi"],
                    "delta_z_rmssd": result["deltas"]["delta_z_rmssd"],
                    "delta_z_lfhf": result["deltas"]["delta_z_lfhf"],
                    "prior_H1_stress": round(result["priors"]["H1_stress"], 6),
                    "prior_H2_fatigue": round(result["priors"]["H2_fatigue"], 6),
                    "prior_H3_somatic": round(result["priors"]["H3_somatic"], 6),
                    "posterior_H1_stress": round(result["posteriors"]["H1_stress"], 6),
                    "posterior_H2_fatigue": round(result["posteriors"]["H2_fatigue"], 6),
                    "posterior_H3_somatic": round(result["posteriors"]["H3_somatic"], 6),
                    "entropy_pre": result["entropy_pre"],
                    "entropy_post": result["entropy_post"],
                    "eig_bits": result["eig_bits"],
                    "thompson_sample": result["thompson_sample"],
                    "reward": result["reward"],
                    "top_hypothesis": sanitize_csv_field(result["top_hypothesis"]),
                    "converged": bool(result["converged"]),
                }
            ]
        )

        with _CSV_LOCK:
            if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > 0:
                try:
                    existing_df = pd.read_csv(self.log_path)
                    combined_df = pd.concat([existing_df, row_df], ignore_index=True)
                    combined_df.to_csv(self.log_path, index=False)
                    return
                except Exception:
                    pass
            row_df.to_csv(self.log_path, index=False)

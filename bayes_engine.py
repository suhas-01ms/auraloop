"""
bayes_engine.py
4D Multivariate Gaussian-Likelihood Discrete Bayesian Updater +
Thompson Sampling / UCB1 Multi-Armed Bandit + Expected Information Gain (EIG).

Joint Observation Vector:
  x = [delta_rmssd, delta_si, delta_sd1_sd2, delta_hr_db]
"""

from __future__ import annotations

import csv
import math
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.stats import multivariate_normal

from extractor import (
    DEFAULT_COMBINED_COHORT_CSV,
    compute_session_deltas,
    load_indian_normative_cohorts,
    sanitize_csv_cell,
)


H1_COGNITIVE_OVERLOAD = "H1_COGNITIVE_OVERLOAD"
H2_AUTONOMIC_FATIGUE = "H2_AUTONOMIC_FATIGUE"
H3_OPTIMAL_BASELINE = "H3_OPTIMAL_BASELINE"

CANONICAL_HYPOTHESES: Tuple[str, str, str] = (
    H1_COGNITIVE_OVERLOAD,
    H2_AUTONOMIC_FATIGUE,
    H3_OPTIMAL_BASELINE,
)

HYPOTHESES: Dict[str, str] = {
    H1_COGNITIVE_OVERLOAD: "Cognitive Overload (High Sympathetic Tension & Baevsky SI)",
    H2_AUTONOMIC_FATIGUE: "Autonomic Fatigue (Parasympathetic Depletion & Blunted RMSSD)",
    H3_OPTIMAL_BASELINE: "Optimal Baseline (Regulated Autonomic State Within Indian Norms)",
    "H1_stress": "Cognitive Overload (High Sympathetic Tension)",
    "H2_fatigue": "Autonomic Fatigue (Parasympathetic Depletion)",
    "H3_somatic": "Optimal Baseline (Regulated Autonomic State)",
}

LEGACY_HYPOTHESIS_MAP: Dict[str, str] = {
    "H1_stress": H1_COGNITIVE_OVERLOAD,
    "H2_fatigue": H2_AUTONOMIC_FATIGUE,
    "H3_somatic": H3_OPTIMAL_BASELINE,
    H1_COGNITIVE_OVERLOAD: H1_COGNITIVE_OVERLOAD,
    H2_AUTONOMIC_FATIGUE: H2_AUTONOMIC_FATIGUE,
    H3_OPTIMAL_BASELINE: H3_OPTIMAL_BASELINE,
}

REVERSE_LEGACY_MAP: Dict[str, str] = {
    H1_COGNITIVE_OVERLOAD: "H1_stress",
    H2_AUTONOMIC_FATIGUE: "H2_fatigue",
    H3_OPTIMAL_BASELINE: "H3_somatic",
}

HYPOTHESIS_IDS: Tuple[str, ...] = ("H1_stress", "H2_fatigue", "H3_somatic")

CANDIDATE_ARMS: Dict[str, Dict[str, str]] = {
    "breathing_478_60s": {
        "id": "breathing_478_60s",
        "title": "4-7-8 Breathing (60s)",
        "instructions": "Inhale quietly through nose 4s · Hold 7s · Exhale slowly 8s to trigger vagal braking.",
        "target_hypothesis": H2_AUTONOMIC_FATIGUE,
    },
    "box_breathing_60s": {
        "id": "box_breathing_60s",
        "title": "Box Breathing (60s)",
        "instructions": "Inhale 4s · Hold 4s · Exhale 4s · Hold 4s to stabilize baroreflex resonance.",
        "target_hypothesis": H1_COGNITIVE_OVERLOAD,
    },
    "visual_decompression_60s": {
        "id": "visual_decompression_60s",
        "title": "Visual Decompression (60s)",
        "instructions": "Close eyes completely, relax extraocular and jaw muscles, and offload visual cortex.",
        "target_hypothesis": H1_COGNITIVE_OVERLOAD,
    },
    "active_rest_60s": {
        "id": "active_rest_60s",
        "title": "Active Rest (60s)",
        "instructions": "Stand or extend thoracic spine, roll shoulders back, and sip 150ml water slowly.",
        "target_hypothesis": H3_OPTIMAL_BASELINE,
    },
}

INTERVENTION_ALIAS_MAP: Dict[str, str] = {
    "A1_breathing": "breathing_478_60s",
    "A2_sensory_rest": "visual_decompression_60s",
    "A3_hydration_stretch": "active_rest_60s",
    "A4_box_breathing": "box_breathing_60s",
    "4-7-8 Breathing (60s)": "breathing_478_60s",
    "Box Breathing (60s)": "box_breathing_60s",
    "Visual Decompression (60s)": "visual_decompression_60s",
    "Active Rest (60s)": "active_rest_60s",
    "breathing_478_60s": "breathing_478_60s",
    "box_breathing_60s": "box_breathing_60s",
    "visual_decompression_60s": "visual_decompression_60s",
    "active_rest_60s": "active_rest_60s",
}

INTERVENTIONS: Dict[str, Dict[str, str]] = {
    **CANDIDATE_ARMS,
    "A1_breathing": CANDIDATE_ARMS["breathing_478_60s"],
    "A2_sensory_rest": CANDIDATE_ARMS["visual_decompression_60s"],
    "A3_hydration_stretch": CANDIDATE_ARMS["active_rest_60s"],
}
INTERVENTION_IDS: Tuple[str, ...] = tuple(CANDIDATE_ARMS.keys())

DEFAULT_COHORT_CSV_PATH = DEFAULT_COMBINED_COHORT_CSV
DEFAULT_CONVERGENCE_LOG_PATH = os.path.join("logs", "convergence_log.csv")
DEFAULT_COHORT_ID = "south_indian_overall"
CONVERGENCE_THRESHOLD = 0.85

_CONV_LOG_LOCK = threading.Lock()


def _build_4d_cov(stds: Tuple[float, float, float, float]) -> np.ndarray:
    """
    Construct a symmetric positive-definite 4x4 covariance matrix over
    [delta_rmssd, delta_si, delta_sd1_sd2, delta_hr_db].
    """
    corr = np.array(
        [
            [1.00, -0.42, 0.48, 0.35],
            [-0.42, 1.00, -0.38, -0.30],
            [0.48, -0.38, 1.00, 0.32],
            [0.35, -0.30, 0.32, 1.00],
        ],
        dtype=float,
    )
    d = np.diag(stds)
    cov = d @ corr @ d
    return 0.5 * (cov + cov.T) + np.eye(4, dtype=float) * 1e-5


# 4D Multivariate Gaussian Likelihood Models over [delta_rmssd, delta_si, delta_sd1_sd2, delta_hr_db]
MULTIVARIATE_4D_LIKELIHOODS: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
    "breathing_478_60s": {
        H1_COGNITIVE_OVERLOAD: {
            "mu": np.array([4.5, -24.0, 0.05, 3.2], dtype=float),
            "cov": _build_4d_cov((4.2, 22.0, 0.06, 3.0)),
        },
        H2_AUTONOMIC_FATIGUE: {
            "mu": np.array([10.5, -56.0, 0.14, 7.4], dtype=float),
            "cov": _build_4d_cov((4.5, 24.0, 0.06, 3.2)),
        },
        H3_OPTIMAL_BASELINE: {
            "mu": np.array([1.8, -8.0, 0.02, 1.2], dtype=float),
            "cov": _build_4d_cov((3.8, 18.0, 0.05, 2.5)),
        },
    },
    "box_breathing_60s": {
        H1_COGNITIVE_OVERLOAD: {
            "mu": np.array([9.6, -52.0, 0.13, 6.8], dtype=float),
            "cov": _build_4d_cov((4.5, 24.0, 0.06, 3.2)),
        },
        H2_AUTONOMIC_FATIGUE: {
            "mu": np.array([4.2, -20.0, 0.05, 2.8], dtype=float),
            "cov": _build_4d_cov((4.2, 22.0, 0.06, 3.0)),
        },
        H3_OPTIMAL_BASELINE: {
            "mu": np.array([1.5, -6.0, 0.02, 1.0], dtype=float),
            "cov": _build_4d_cov((3.8, 18.0, 0.05, 2.5)),
        },
    },
    "visual_decompression_60s": {
        H1_COGNITIVE_OVERLOAD: {
            "mu": np.array([8.4, -46.0, 0.11, 5.6], dtype=float),
            "cov": _build_4d_cov((4.4, 23.0, 0.06, 3.0)),
        },
        H2_AUTONOMIC_FATIGUE: {
            "mu": np.array([5.4, -26.0, 0.07, 3.6], dtype=float),
            "cov": _build_4d_cov((4.2, 22.0, 0.06, 3.0)),
        },
        H3_OPTIMAL_BASELINE: {
            "mu": np.array([1.2, -5.0, 0.01, 0.8], dtype=float),
            "cov": _build_4d_cov((3.8, 18.0, 0.05, 2.5)),
        },
    },
    "active_rest_60s": {
        H1_COGNITIVE_OVERLOAD: {
            "mu": np.array([1.4, -6.0, 0.01, 1.0], dtype=float),
            "cov": _build_4d_cov((4.0, 20.0, 0.05, 2.8)),
        },
        H2_AUTONOMIC_FATIGUE: {
            "mu": np.array([3.2, -15.0, 0.04, 2.2], dtype=float),
            "cov": _build_4d_cov((4.0, 20.0, 0.05, 2.8)),
        },
        H3_OPTIMAL_BASELINE: {
            "mu": np.array([8.8, -44.0, 0.12, 6.2], dtype=float),
            "cov": _build_4d_cov((4.3, 22.0, 0.06, 3.0)),
        },
    },
}


def sanitize_csv_field(value: Any) -> str:
    return sanitize_csv_cell(value)


def load_indian_cohorts(csv_path: str = DEFAULT_COHORT_CSV_PATH) -> Dict[str, Dict[str, Any]]:
    return load_indian_normative_cohorts(combined_csv=csv_path)


def get_cohort_reference(
    cohort_id: str = DEFAULT_COHORT_ID,
    csv_path: str = DEFAULT_COHORT_CSV_PATH,
) -> Dict[str, Any]:
    cohorts = load_indian_normative_cohorts(combined_csv=csv_path)
    return dict(cohorts.get(cohort_id, cohorts[DEFAULT_COHORT_ID]))


class BayesianBiometricEngine:
    """
    4D Multivariate Gaussian Log-Likelihood Discrete Bayesian Updater +
    Thompson Sampling / UCB1 Multi-Armed Bandit + Expected Information Gain (EIG).
    """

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
        self.cohorts = load_indian_normative_cohorts(combined_csv=cohort_csv_path)
        self.cohort_id = cohort_id if cohort_id in self.cohorts else DEFAULT_COHORT_ID
        self.convergence_threshold = float(np.clip(convergence_threshold, 0.50, 0.99))
        self.rng = np.random.default_rng(seed)

        self.beliefs: Dict[str, float] = {h: 1.0 / 3.0 for h in CANONICAL_HYPOTHESES}
        self.bandit_alpha: Dict[str, float] = {arm: 2.0 for arm in CANDIDATE_ARMS}
        self.bandit_beta: Dict[str, float] = {arm: 1.5 for arm in CANDIDATE_ARMS}
        self.bandit_pulls: Dict[str, int] = {arm: 1 for arm in CANDIDATE_ARMS}
        self.bandit_reward_sum: Dict[str, float] = {arm: 0.68 for arm in CANDIDATE_ARMS}
        self.total_bandit_pulls: int = len(CANDIDATE_ARMS)

        self.iteration: int = 0
        self.last_selected_arm: str = "breathing_478_60s"

    @property
    def posteriors(self) -> Dict[str, float]:
        return {
            H1_COGNITIVE_OVERLOAD: self.beliefs[H1_COGNITIVE_OVERLOAD],
            H2_AUTONOMIC_FATIGUE: self.beliefs[H2_AUTONOMIC_FATIGUE],
            H3_OPTIMAL_BASELINE: self.beliefs[H3_OPTIMAL_BASELINE],
            "H1_stress": self.beliefs[H1_COGNITIVE_OVERLOAD],
            "H2_fatigue": self.beliefs[H2_AUTONOMIC_FATIGUE],
            "H3_somatic": self.beliefs[H3_OPTIMAL_BASELINE],
        }

    @posteriors.setter
    def posteriors(self, new_probs: Dict[str, float]) -> None:
        self.set_priors(new_probs)

    def get_cohort(self, cohort_id: Optional[str] = None) -> Dict[str, Any]:
        cid = cohort_id or self.cohort_id
        return dict(self.cohorts.get(cid, self.cohorts[DEFAULT_COHORT_ID]))

    def set_cohort(self, cohort_id: str) -> Dict[str, Any]:
        if cohort_id in self.cohorts:
            self.cohort_id = cohort_id
        return self.get_cohort(self.cohort_id)

    def reset(self) -> None:
        self.beliefs = {h: 1.0 / 3.0 for h in CANONICAL_HYPOTHESES}
        self.bandit_alpha = {arm: 2.0 for arm in CANDIDATE_ARMS}
        self.bandit_beta = {arm: 1.5 for arm in CANDIDATE_ARMS}
        self.bandit_pulls = {arm: 1 for arm in CANDIDATE_ARMS}
        self.bandit_reward_sum = {arm: 0.68 for arm in CANDIDATE_ARMS}
        self.total_bandit_pulls = len(CANDIDATE_ARMS)
        self.iteration = 0

    @staticmethod
    def normalize_probs(probs: Dict[str, float], floor: float = 1e-4) -> Dict[str, float]:
        mapped: Dict[str, float] = {h: 0.0 for h in CANONICAL_HYPOTHESES}
        for k, v in probs.items():
            if k in LEGACY_HYPOTHESIS_MAP:
                target = LEGACY_HYPOTHESIS_MAP[k]
                try:
                    fval = float(v)
                    if math.isfinite(fval) and fval > 0.0:
                        mapped[target] = max(mapped[target], fval)
                except (TypeError, ValueError):
                    pass
        for h in CANONICAL_HYPOTHESES:
            if mapped[h] < floor:
                mapped[h] = floor
        tot = sum(mapped.values())
        return {h: mapped[h] / tot for h in CANONICAL_HYPOTHESES}

    def set_priors(self, priors: Dict[str, float]) -> Dict[str, float]:
        self.beliefs = self.normalize_probs(priors, floor=0.02)
        return self.posteriors

    @staticmethod
    def shannon_entropy(probs: Optional[Dict[str, float]] = None) -> float:
        if probs is None:
            return 1.5850
        if H1_COGNITIVE_OVERLOAD in probs:
            vals = [probs[h] for h in CANONICAL_HYPOTHESES]
        else:
            vals = [probs.get("H1_stress", 1 / 3), probs.get("H2_fatigue", 1 / 3), probs.get("H3_somatic", 1 / 3)]
        tot = sum(max(float(v), 0.0) for v in vals)
        if tot <= 0.0:
            return 1.5850
        ent = 0.0
        for v in vals:
            p = float(v) / tot
            if p > 1e-12:
                ent -= p * math.log2(p)
        return round(float(max(ent, 0.0)), 4)

    @property
    def is_converged(self) -> bool:
        return max(self.beliefs.values()) >= self.convergence_threshold

    def _compute_4d_posterior_batch(
        self,
        prior_vec: np.ndarray,
        arm_id: str,
        x_batch: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluate 4D multivariate Gaussian log-likelihoods over
        [delta_rmssd, delta_si, delta_sd1_sd2, delta_hr_db] and normalize via log-sum-exp.
        """
        x_2d = np.atleast_2d(np.asarray(x_batch, dtype=float))
        x_2d = np.nan_to_num(x_2d, nan=0.0, posinf=50.0, neginf=-50.0)
        log_priors = np.log(np.clip(prior_vec, 1e-12, 1.0))
        log_joints = np.zeros((len(x_2d), len(CANONICAL_HYPOTHESES)), dtype=float)

        models = MULTIVARIATE_4D_LIKELIHOODS[arm_id]
        for idx, hyp in enumerate(CANONICAL_HYPOTHESES):
            log_lik = multivariate_normal.logpdf(
                x_2d,
                mean=models[hyp]["mu"],
                cov=models[hyp]["cov"],
                allow_singular=True,
            )
            log_joints[:, idx] = log_priors[idx] + np.atleast_1d(log_lik)

        max_lj = np.max(log_joints, axis=1, keepdims=True)
        unnorm = np.exp(np.clip(log_joints - max_lj, -500.0, 0.0))
        denom = np.sum(unnorm, axis=1, keepdims=True)
        denom = np.where(denom <= 0.0, 1.0, denom)
        return unnorm / denom

    def expected_information_gain(
        self,
        action_id: str,
        cohort_id: str = DEFAULT_COHORT_ID,
        n_samples: int = 120,
    ) -> float:
        """Compute Expected Information Gain (EIG = H_pre - E[H_post]) in bits."""
        arm_id = INTERVENTION_ALIAS_MAP.get(action_id, "breathing_478_60s")
        models = MULTIVARIATE_4D_LIKELIHOODS[arm_id]
        current_h = self.shannon_entropy(self.beliefs)
        prior_vec = np.array([self.beliefs[h] for h in CANONICAL_HYPOTHESES], dtype=float)
        prior_vec = prior_vec / np.sum(prior_vec)

        rng_eig = np.random.default_rng(101)
        counts = rng_eig.multinomial(int(np.clip(n_samples, 30, 500)), prior_vec)
        draws_list = []

        for idx, hyp in enumerate(CANONICAL_HYPOTHESES):
            c = int(counts[idx])
            if c <= 0:
                continue
            samples = rng_eig.multivariate_normal(
                mean=models[hyp]["mu"],
                cov=models[hyp]["cov"],
                size=c,
            )
            draws_list.append(np.atleast_2d(samples))

        if not draws_list:
            return 0.15
        x_batch = np.vstack(draws_list)
        post_batch = self._compute_4d_posterior_batch(prior_vec, arm_id, x_batch)
        clipped = np.clip(post_batch, 1e-12, 1.0)
        exp_post_h = float(np.mean(-np.sum(clipped * np.log2(clipped), axis=1)))
        return round(float(max(current_h - exp_post_h, 0.02)), 4)

    def update_beliefs(
        self,
        pre_metrics: Optional[Dict[str, Any]] = None,
        post_metrics: Optional[Dict[str, Any]] = None,
        intervention_id: str = "breathing_478_60s",
        action: Optional[str] = None,
        cohort_id: str = DEFAULT_COHORT_ID,
        pre_window_bounds: Optional[Tuple[str, str]] = None,
        post_window_bounds: Optional[Tuple[str, str]] = None,
        eig_bits: Optional[float] = None,
        thompson_sample: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Update discrete Bayesian beliefs over the 4D physiological delta vector:
          [delta_rmssd, delta_si, delta_sd1_sd2, delta_hr_db]
        via log-sum-exp normalization.
        """
        t0 = time.perf_counter()
        raw_arm = action if action is not None else intervention_id
        arm_id = INTERVENTION_ALIAS_MAP.get(raw_arm, "breathing_478_60s")
        cid = cohort_id if cohort_id in self.cohorts else self.cohort_id
        self.cohort_id = cid
        self.iteration += 1

        pre_m = pre_metrics or {
            "hr_bpm": 84.4,
            "rmssd_ms": 24.8,
            "baevsky_si": 168.0,
            "sd1_sd2_ratio": 0.28,
            "breath_reactivity_hr_db": 7.5,
            "lf_hf_ratio": 2.18,
            "mean_rr_ms": 710.9,
        }
        post_m = post_metrics or {
            "hr_bpm": 78.0,
            "rmssd_ms": 34.4,
            "baevsky_si": 114.0,
            "sd1_sd2_ratio": 0.41,
            "breath_reactivity_hr_db": 14.3,
            "lf_hf_ratio": 1.24,
            "mean_rr_ms": 769.2,
        }

        prior_snapshot = dict(self.beliefs)
        entropy_before = self.shannon_entropy(prior_snapshot)

        deltas = compute_session_deltas(pre_m, post_m, cohort_id=cid)
        obs_4d = np.array(
            [
                float(deltas["delta_rmssd"]),
                float(deltas["delta_si"]),
                float(deltas["delta_sd1_sd2"]),
                float(deltas["delta_hr_db"]),
            ],
            dtype=float,
        )

        prior_vec = np.array([prior_snapshot[h] for h in CANONICAL_HYPOTHESES], dtype=float)
        post_vec = self._compute_4d_posterior_batch(prior_vec, arm_id, obs_4d.reshape(1, 4))[0]

        self.beliefs = self.normalize_probs(
            {h: float(post_vec[i]) for i, h in enumerate(CANONICAL_HYPOTHESES)},
            floor=1e-4,
        )
        entropy_after = self.shannon_entropy(self.beliefs)

        entropy_drop = max(entropy_before - entropy_after, 0.0)
        rmssd_gain = max(deltas["delta_rmssd"], 0.0) / 11.0
        reward = float(np.clip(0.55 * min(entropy_drop / 0.45, 1.0) + 0.45 * min(rmssd_gain, 1.0), 0.05, 0.98))

        self.bandit_alpha[arm_id] = round(self.bandit_alpha[arm_id] + reward, 4)
        self.bandit_beta[arm_id] = round(self.bandit_beta[arm_id] + (1.0 - reward), 4)
        self.bandit_pulls[arm_id] += 1
        self.bandit_reward_sum[arm_id] += reward
        self.total_bandit_pulls += 1

        top_hyp = max(CANONICAL_HYPOTHESES, key=lambda h: self.beliefs[h])
        top_prob = float(self.beliefs[top_hyp])
        converged = top_prob >= self.convergence_threshold

        now_iso = datetime.now(timezone.utc).isoformat()
        eig_val = eig_bits if eig_bits is not None else self.expected_information_gain(arm_id, cohort_id=cid)
        ts_val = (
            thompson_sample
            if thompson_sample is not None
            else round(self.bandit_alpha[arm_id] / (self.bandit_alpha[arm_id] + self.bandit_beta[arm_id]), 4)
        )

        result = {
            "iteration": self.iteration,
            "cohort_id": cid,
            "intervention_id": arm_id,
            "action": raw_arm,
            "deltas": deltas,
            "priors": {
                **prior_snapshot,
                "H1_stress": prior_snapshot[H1_COGNITIVE_OVERLOAD],
                "H2_fatigue": prior_snapshot[H2_AUTONOMIC_FATIGUE],
                "H3_somatic": prior_snapshot[H3_OPTIMAL_BASELINE],
            },
            "posteriors": self.posteriors,
            "entropy_pre": round(entropy_before, 4),
            "entropy_post": round(entropy_after, 4),
            "entropy_reduction_bits": round(entropy_before - entropy_after, 4),
            "eig_bits": round(float(eig_val), 4),
            "thompson_sample": round(float(ts_val), 4),
            "reward": round(reward, 4),
            "top_hypothesis": top_hyp,
            "top_hypothesis_legacy": REVERSE_LEGACY_MAP[top_hyp],
            "top_probability": round(top_prob, 4),
            "diagnosis_confidence_pct": round(top_prob * 100.0, 2),
            "converged": converged,
            "pre_window_bounds": pre_window_bounds or (now_iso, now_iso),
            "post_window_bounds": post_window_bounds or (now_iso, now_iso),
            "processing_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        self._append_convergence_log(pre_m, post_m, result)
        return result

    def update_posterior(
        self,
        action: str,
        pre_metrics: Dict[str, Any],
        post_metrics: Dict[str, Any],
        cohort_id: str = DEFAULT_COHORT_ID,
        pre_window_bounds: Optional[Tuple[str, str]] = None,
        post_window_bounds: Optional[Tuple[str, str]] = None,
        eig_bits: Optional[float] = None,
        thompson_sample: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.update_beliefs(
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            intervention_id=action,
            action=action,
            cohort_id=cohort_id,
            pre_window_bounds=pre_window_bounds,
            post_window_bounds=post_window_bounds,
            eig_bits=eig_bits,
            thompson_sample=thompson_sample,
        )

    def select_intervention(
        self,
        method: str = "thompson",
        blocked_arms: Optional[Iterable[str]] = None,
        cohort_id: str = DEFAULT_COHORT_ID,
    ) -> Dict[str, Any]:
        cid = cohort_id or self.cohort_id
        canonical_blocked = {INTERVENTION_ALIAS_MAP.get(b, b) for b in (blocked_arms or [])}
        available = [arm for arm in CANDIDATE_ARMS if arm not in canonical_blocked] or list(CANDIDATE_ARMS.keys())
        method_clean = (method or "thompson").strip().lower()

        rankings: List[Dict[str, Any]] = []
        scores_by_arm: Dict[str, float] = {}
        thompson_by_arm: Dict[str, float] = {}
        ucb_by_arm: Dict[str, float] = {}
        eig_by_arm: Dict[str, float] = {}
        leading_hyp = max(CANONICAL_HYPOTHESES, key=lambda h: self.beliefs[h])

        for arm in CANDIDATE_ARMS:
            alpha = max(float(self.bandit_alpha[arm]), 1e-3)
            beta = max(float(self.bandit_beta[arm]), 1e-3)
            pulls = max(int(self.bandit_pulls[arm]), 1)
            mean_reward = float(self.bandit_reward_sum[arm]) / pulls

            theta = float(self.rng.beta(alpha, beta))
            ucb = mean_reward + math.sqrt((2.0 * math.log(max(self.total_bandit_pulls, 2))) / pulls)
            eig = self.expected_information_gain(arm, cohort_id=cid, n_samples=90)

            target_hyp = CANDIDATE_ARMS[arm]["target_hypothesis"]
            bonus = 0.20 * self.beliefs[target_hyp] + (0.12 if target_hyp == leading_hyp else 0.0)
            combined = (ucb * (1.0 + eig) + bonus) if "ucb" in method_clean else (theta * (1.0 + 1.4 * eig) + bonus)
            is_blocked = arm in canonical_blocked

            thompson_by_arm[arm] = round(theta, 4)
            ucb_by_arm[arm] = round(ucb, 4)
            eig_by_arm[arm] = round(eig, 4)
            scores_by_arm[arm] = -1.0 if is_blocked else round(combined, 4)

            rankings.append(
                {
                    "arm_id": arm,
                    "title": CANDIDATE_ARMS[arm]["title"],
                    "instructions": CANDIDATE_ARMS[arm]["instructions"],
                    "target_hypothesis": target_hyp,
                    "alpha": round(alpha, 3),
                    "beta": round(beta, 3),
                    "pulls": pulls,
                    "thompson_sample": round(theta, 4),
                    "ucb1_score": round(ucb, 4),
                    "eig_bits": round(eig, 4),
                    "combined_score": round(combined, 4),
                    "blocked": is_blocked,
                }
            )

        selected_arm = max(available, key=lambda a: scores_by_arm[a])
        self.last_selected_arm = selected_arm
        rankings.sort(key=lambda r: (not r["blocked"], r["combined_score"]), reverse=True)
        for r in rankings:
            r["selected"] = r["arm_id"] == selected_arm

        return {
            "intervention_id": selected_arm,
            "action": selected_arm,
            "method": "ucb1" if "ucb" in method_clean else "thompson",
            "title": CANDIDATE_ARMS[selected_arm]["title"],
            "instructions": CANDIDATE_ARMS[selected_arm]["instructions"],
            "cohort_id": cid,
            "thompson_sample": thompson_by_arm[selected_arm],
            "ucb1_score": ucb_by_arm[selected_arm],
            "eig_bits": eig_by_arm[selected_arm],
            "all_thompson_samples": thompson_by_arm,
            "all_ucb1_scores": ucb_by_arm,
            "all_eig_bits": eig_by_arm,
            "rankings": rankings,
            "blocked_actions": sorted(canonical_blocked),
        }

    def select_next_intervention(
        self,
        blocked_actions: Optional[Iterable[str]] = None,
        cohort_id: str = DEFAULT_COHORT_ID,
        method: str = "thompson",
    ) -> Dict[str, Any]:
        return self.select_intervention(method=method, blocked_arms=blocked_actions, cohort_id=cohort_id)

    def _append_convergence_log(
        self,
        pre_metrics: Dict[str, Any],
        post_metrics: Dict[str, Any],
        result: Dict[str, Any],
    ) -> None:
        if not self.log_path:
            return
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        d = result["deltas"]
        row = {
            "logged_at_utc": sanitize_csv_cell(datetime.now(timezone.utc).isoformat()),
            "iteration": int(result["iteration"]),
            "cohort_id": sanitize_csv_cell(result["cohort_id"]),
            "action": sanitize_csv_cell(result["intervention_id"]),
            "pre_hr_bpm": pre_metrics.get("hr_bpm", pre_metrics.get("HR", 0.0)),
            "post_hr_bpm": post_metrics.get("hr_bpm", post_metrics.get("HR", 0.0)),
            "pre_HRV_RMSSD": pre_metrics.get("rmssd_ms", pre_metrics.get("HRV_RMSSD", 0.0)),
            "post_HRV_RMSSD": post_metrics.get("rmssd_ms", post_metrics.get("HRV_RMSSD", 0.0)),
            "delta_hr": d["delta_hr"],
            "delta_rmssd": d["delta_rmssd"],
            "delta_si": d["delta_si"],
            "delta_sd1_sd2": d["delta_sd1_sd2"],
            "delta_hr_db": d["delta_hr_db"],
            "delta_lfhf": d["delta_lf_hf"],
            "posterior_H1_COGNITIVE_OVERLOAD": round(result["posteriors"][H1_COGNITIVE_OVERLOAD], 6),
            "posterior_H2_AUTONOMIC_FATIGUE": round(result["posteriors"][H2_AUTONOMIC_FATIGUE], 6),
            "posterior_H3_OPTIMAL_BASELINE": round(result["posteriors"][H3_OPTIMAL_BASELINE], 6),
            "entropy_pre": result["entropy_pre"],
            "entropy_post": result["entropy_post"],
            "eig_bits": result["eig_bits"],
            "thompson_sample": result["thompson_sample"],
            "top_hypothesis": sanitize_csv_cell(result["top_hypothesis"]),
            "converged": bool(result["converged"]),
        }
        with _CONV_LOG_LOCK:
            exists = os.path.exists(self.log_path) and os.path.getsize(self.log_path) > 0
            with open(self.log_path, mode="a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not exists:
                    w.writeheader()
                w.writerow(row)

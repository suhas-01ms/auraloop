from __future__ import annotations

import csv
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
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
    return diag @ corr @ diag


# 3x3 Multivariate Gaussian Likelihood Matrix over (delta_IBI_ms, delta_RMSSD_ms, delta_LFHF)
LIKELIHOOD_MATRIX: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
    "A1_breathing": {
        "H1_stress": {
            "mu": np.array([72.0, 15.5, -1.05], dtype=float),
            "cov": _build_cov((34.0, 8.5, 0.65)),
        },
        "H2_fatigue": {
            "mu": np.array([20.0, 4.0, -0.22], dtype=float),
            "cov": _build_cov((30.0, 7.5, 0.55)),
        },
        "H3_somatic": {
            "mu": np.array([8.0, 1.5, -0.05], dtype=float),
            "cov": _build_cov((30.0, 7.5, 0.55)),
        },
    },
    "A2_sensory_rest": {
        "H1_stress": {
            "mu": np.array([18.0, 3.5, -0.20], dtype=float),
            "cov": _build_cov((30.0, 7.5, 0.55)),
        },
        "H2_fatigue": {
            "mu": np.array([62.0, 13.0, -0.85], dtype=float),
            "cov": _build_cov((32.0, 8.0, 0.60)),
        },
        "H3_somatic": {
            "mu": np.array([10.0, 2.0, -0.08], dtype=float),
            "cov": _build_cov((30.0, 7.5, 0.55)),
        },
    },
    "A3_hydration_stretch": {
        "H1_stress": {
            "mu": np.array([4.0, 1.0, 0.05], dtype=float),
            "cov": _build_cov((30.0, 7.5, 0.55)),
        },
        "H2_fatigue": {
            "mu": np.array([16.0, 3.0, -0.15], dtype=float),
            "cov": _build_cov((30.0, 7.5, 0.55)),
        },
        "H3_somatic": {
            "mu": np.array([68.0, 14.0, -0.95], dtype=float),
            "cov": _build_cov((32.0, 8.0, 0.60)),
        },
    },
}

DEFAULT_CONVERGENCE_LOG_PATH = os.path.join("logs", "convergence_log.csv")
CONVERGENCE_THRESHOLD = 0.80


class BayesianBiometricEngine:
    """
    Autonomous Closed-Loop Bayesian & Thompson Sampling Bandit Controller.
    """

    def __init__(
        self,
        log_path: str = DEFAULT_CONVERGENCE_LOG_PATH,
        convergence_threshold: float = CONVERGENCE_THRESHOLD,
        seed: int = 42,
    ) -> None:
        self.log_path = log_path
        self.convergence_threshold = float(convergence_threshold)
        self.rng = np.random.default_rng(seed)

        self.posteriors: Dict[str, float] = {h: 1.0 / len(HYPOTHESIS_IDS) for h in HYPOTHESIS_IDS}
        self.bandit_alpha: Dict[str, float] = {a: 1.5 for a in INTERVENTION_IDS}
        self.bandit_beta: Dict[str, float] = {a: 1.5 for a in INTERVENTION_IDS}
        self.iteration: int = 0

    def reset(self) -> None:
        """Reset posterior beliefs, bandit Beta parameters, and loop counter."""
        self.posteriors = {h: 1.0 / len(HYPOTHESIS_IDS) for h in HYPOTHESIS_IDS}
        self.bandit_alpha = {a: 1.5 for a in INTERVENTION_IDS}
        self.bandit_beta = {a: 1.5 for a in INTERVENTION_IDS}
        self.iteration = 0

    @staticmethod
    def normalize_probs(probs: Dict[str, float], floor: float = 1e-4) -> Dict[str, float]:
        """Validate and normalize discrete probabilities to sum strictly to 1.0."""
        cleaned: Dict[str, float] = {}
        for h in HYPOTHESIS_IDS:
            val = float(probs.get(h, 1.0 / len(HYPOTHESIS_IDS)))
            if not math.isfinite(val) or val < floor:
                val = floor
            cleaned[h] = val
        total = sum(cleaned.values())
        return {h: cleaned[h] / total for h in HYPOTHESIS_IDS}

    def set_priors(self, priors: Dict[str, float]) -> Dict[str, float]:
        """Initialize belief state from conversational intake priors."""
        self.posteriors = self.normalize_probs(priors, floor=0.02)
        return dict(self.posteriors)

    @staticmethod
    def shannon_entropy(probs: Dict[str, float]) -> float:
        """Compute Shannon entropy H(P) = -sum(P(H_i) * log2(P(H_i))) in bits."""
        entropy = 0.0
        for h in HYPOTHESIS_IDS:
            p = float(probs[h])
            if p > 1e-12:
                entropy -= p * math.log2(p)
        return float(max(entropy, 0.0))

    @property
    def is_converged(self) -> bool:
        """True if any hypothesis posterior probability reaches >= convergence_threshold."""
        return max(self.posteriors.values()) >= self.convergence_threshold

    def _compute_posterior_batch(
        self,
        prior_vec: np.ndarray,
        action_id: str,
        deltas_batch: np.ndarray,
    ) -> np.ndarray:
        """
        Compute exact Bayes' rule posteriors over a batch of 3D physiological delta
        vectors using multivariate Gaussian log-likelihoods and log-sum-exp normalization.
        """
        deltas_2d = np.atleast_2d(np.asarray(deltas_batch, dtype=float))
        log_priors = np.log(np.clip(prior_vec, 1e-12, 1.0))
        log_joints = np.zeros((len(deltas_2d), len(HYPOTHESIS_IDS)), dtype=float)

        for idx, hyp in enumerate(HYPOTHESIS_IDS):
            params = LIKELIHOOD_MATRIX[action_id][hyp]
            log_lik = multivariate_normal.logpdf(
                deltas_2d,
                mean=params["mu"],
                cov=params["cov"],
            )
            log_joints[:, idx] = log_priors[idx] + np.atleast_1d(log_lik)

        max_log = np.max(log_joints, axis=1, keepdims=True)
        unnorm = np.exp(log_joints - max_log)
        posteriors = unnorm / np.sum(unnorm, axis=1, keepdims=True)
        return posteriors

    def expected_information_gain(self, action_id: str, n_samples: int = 300) -> float:
        """
        Compute Expected Information Gain (EIG) in bits for candidate intervention A_k:
        EIG(A_k) = H(P) - E_{Delta ~ P(Delta | A_k)}[ H(P(. | Delta, A_k)) ].
        """
        current_entropy = self.shannon_entropy(self.posteriors)
        prior_vec = np.array([self.posteriors[h] for h in HYPOTHESIS_IDS], dtype=float)

        rng_eig = np.random.default_rng(101)
        counts = rng_eig.multinomial(n_samples, prior_vec)
        sampled_deltas = []

        for idx, hyp in enumerate(HYPOTHESIS_IDS):
            c = int(counts[idx])
            if c <= 0:
                continue
            params = LIKELIHOOD_MATRIX[action_id][hyp]
            draws = rng_eig.multivariate_normal(mean=params["mu"], cov=params["cov"], size=c)
            sampled_deltas.append(np.atleast_2d(draws))

        deltas_batch = np.vstack(sampled_deltas)
        post_batch = self._compute_posterior_batch(prior_vec, action_id, deltas_batch)

        clipped = np.clip(post_batch, 1e-12, 1.0)
        expected_post_entropy = float(np.mean(-np.sum(clipped * np.log2(clipped), axis=1)))
        return float(max(current_entropy - expected_post_entropy, 0.0))

    def select_next_intervention(
        self,
        blocked_actions: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """
        Select the next optimal micro-intervention combining Thompson Sampling
        (Beta posteriors) and Expected Information Gain (EIG), strictly respecting
        any user-blocked constraints.
        """
        blocked_set = set(blocked_actions or [])
        available = [a for a in INTERVENTION_IDS if a not in blocked_set]

        if not available:
            raise ValueError(
                "All micro-interventions are blocked. Unblock at least one intervention to continue."
            )

        thompson_samples: Dict[str, float] = {}
        eig_by_action: Dict[str, float] = {}
        combined_scores: Dict[str, float] = {}

        for a in available:
            theta = float(self.rng.beta(self.bandit_alpha[a], self.bandit_beta[a]))
            eig = self.expected_information_gain(a)
            thompson_samples[a] = round(theta, 4)
            eig_by_action[a] = round(eig, 4)
            combined_scores[a] = theta * (1.0 + 1.5 * eig)

        selected_action = max(available, key=lambda a: combined_scores[a])

        return {
            "action": selected_action,
            "title": INTERVENTIONS[selected_action]["title"],
            "instructions": INTERVENTIONS[selected_action]["instructions"],
            "thompson_sample": thompson_samples[selected_action],
            "eig_bits": eig_by_action[selected_action],
            "all_thompson_samples": thompson_samples,
            "all_eig_bits": eig_by_action,
            "blocked_actions": sorted(blocked_set),
        }

    def update_beliefs(
        self,
        action: str,
        pre_metrics: Dict[str, float],
        post_metrics: Dict[str, float],
        pre_window_bounds: Optional[Tuple[str, str]] = None,
        post_window_bounds: Optional[Tuple[str, str]] = None,
        eig_bits: Optional[float] = None,
        thompson_sample: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Update discrete posteriors using exact Bayes' theorem over observed deltas
        (delta_IBI, delta_RMSSD, delta_LFHF), update Bandit Beta posteriors, and
        log full telemetry to logs/convergence_log.csv.
        """
        if action not in LIKELIHOOD_MATRIX:
            raise ValueError(f"Unknown intervention action: {action}")

        self.iteration += 1
        prior_snapshot = dict(self.posteriors)
        entropy_pre = self.shannon_entropy(prior_snapshot)

        delta_ibi = float(post_metrics["Mean_IBI"] - pre_metrics["Mean_IBI"])
        delta_rmssd = float(post_metrics["HRV_RMSSD"] - pre_metrics["HRV_RMSSD"])
        delta_lfhf = float(post_metrics["HRV_LFHF"] - pre_metrics["HRV_LFHF"])
        delta_vec = np.array([delta_ibi, delta_rmssd, delta_lfhf], dtype=float)

        prior_vec = np.array([prior_snapshot[h] for h in HYPOTHESIS_IDS], dtype=float)
        post_vec = self._compute_posterior_batch(prior_vec, action, delta_vec.reshape(1, 3))[0]

        new_posteriors = {h: float(post_vec[i]) for i, h in enumerate(HYPOTHESIS_IDS)}
        self.posteriors = self.normalize_probs(new_posteriors, floor=1e-4)
        entropy_post = self.shannon_entropy(self.posteriors)

        # Bandit Beta reward: information gain + physiological vagal recovery
        max_entropy = math.log2(len(HYPOTHESIS_IDS))
        info_gain_norm = max(entropy_pre - entropy_post, 0.0) / max_entropy
        vagal_recovery = 1.0 / (
            1.0 + math.exp(-(delta_ibi / 45.0 + delta_rmssd / 10.0 - delta_lfhf / 0.65))
        )
        reward = float(np.clip(0.55 * min(info_gain_norm * 2.5, 1.0) + 0.45 * vagal_recovery, 0.0, 1.0))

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
            "action": action,
            "deltas": {
                "delta_ibi": round(delta_ibi, 2),
                "delta_rmssd": round(delta_rmssd, 2),
                "delta_lfhf": round(delta_lfhf, 4),
            },
            "priors": prior_snapshot,
            "posteriors": dict(self.posteriors),
            "entropy_pre": round(entropy_pre, 4),
            "entropy_post": round(entropy_post, 4),
            "eig_bits": round(float(eig_bits if eig_bits is not None else 0.0), 4),
            "thompson_sample": round(float(thompson_sample if thompson_sample is not None else 0.0), 4),
            "reward": round(reward, 4),
            "top_hypothesis": top_hyp,
            "top_probability": round(top_prob, 4),
            "converged": converged,
            "pre_window_bounds": pre_bounds,
            "post_window_bounds": post_bounds,
        }

        self._append_convergence_log(pre_metrics, post_metrics, result)
        return result

    def _append_convergence_log(
        self,
        pre_metrics: Dict[str, float],
        post_metrics: Dict[str, float],
        result: Dict[str, Any],
    ) -> None:
        """Append loop timestamps, window bounds, priors, posteriors, deltas, and entropy to CSV."""
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        row = {
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            "iteration": result["iteration"],
            "action": result["action"],
            "pre_window_start": result["pre_window_bounds"][0],
            "pre_window_end": result["pre_window_bounds"][1],
            "post_window_start": result["post_window_bounds"][0],
            "post_window_end": result["post_window_bounds"][1],
            "pre_Mean_IBI": pre_metrics["Mean_IBI"],
            "pre_HRV_RMSSD": pre_metrics["HRV_RMSSD"],
            "pre_HRV_SDNN": pre_metrics["HRV_SDNN"],
            "pre_HRV_LFHF": pre_metrics["HRV_LFHF"],
            "post_Mean_IBI": post_metrics["Mean_IBI"],
            "post_HRV_RMSSD": post_metrics["HRV_RMSSD"],
            "post_HRV_SDNN": post_metrics["HRV_SDNN"],
            "post_HRV_LFHF": post_metrics["HRV_LFHF"],
            "delta_ibi": result["deltas"]["delta_ibi"],
            "delta_rmssd": result["deltas"]["delta_rmssd"],
            "delta_lfhf": result["deltas"]["delta_lfhf"],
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
            "top_hypothesis": result["top_hypothesis"],
            "converged": result["converged"],
        }

        file_exists = os.path.exists(self.log_path) and os.path.getsize(self.log_path) > 0
        with open(self.log_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
"""
bayes_engine.py — 14-Parameter Multivariate Gaussian Bayesian Belief Updater,
Thompson Sampling / UCB1 Multi-Armed Bandit, and Calibration Metrics Tracker.
"""
from __future__ import annotations
import csv, math, os, threading, time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np
from scipy.stats import multivariate_normal
from extractor import PARAMETER_14_KEYS, sanitize_csv_cell

try:
    from sklearn.metrics import brier_score_loss, log_loss  # type: ignore
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

H1_ACUTE_SYMPATHETIC_STRESS = "H1_ACUTE_SYMPATHETIC_STRESS"
H2_AUTONOMIC_FATIGUE_DEPLETION = "H2_AUTONOMIC_FATIGUE_DEPLETION"
H3_REGULATED_BASELINE = "H3_REGULATED_BASELINE"

HYPOTHESIS_IDS: Tuple[str, str, str] = (
    H1_ACUTE_SYMPATHETIC_STRESS,
    H2_AUTONOMIC_FATIGUE_DEPLETION,
    H3_REGULATED_BASELINE,
)

HYPOTHESIS_LABELS: Dict[str, str] = {
    H1_ACUTE_SYMPATHETIC_STRESS: "Acute Sympathetic Stress",
    H2_AUTONOMIC_FATIGUE_DEPLETION: "Autonomic Fatigue / Depletion",
    H3_REGULATED_BASELINE: "Regulated Baseline",
}

MICRO_INTERVENTIONS: Dict[str, Dict[str, str]] = {
    "paced_breathing_478_60s": {
        "id": "paced_breathing_478_60s",
        "title": "Paced Breathing 4-7-8 (60s)",
        "instructions": "Inhale 4s through nose · Hold 7s · Exhale 8s slowly to decelerate sympathetic drive.",
        "target_hypothesis": H1_ACUTE_SYMPATHETIC_STRESS,
    },
    "box_breathing_4444_60s": {
        "id": "box_breathing_4444_60s",
        "title": "Box Breathing 4-4-4-4 (60s)",
        "instructions": "Inhale 4s · Hold 4s · Exhale 4s · Hold 4s to stabilize heart rate volatility.",
        "target_hypothesis": H1_ACUTE_SYMPATHETIC_STRESS,
    },
    "visual_decompression_60s": {
        "id": "visual_decompression_60s",
        "title": "Visual Decompression (60s)",
        "instructions": "Close eyes completely, relax facial and extraocular tension, zero screen stimulus.",
        "target_hypothesis": H2_AUTONOMIC_FATIGUE_DEPLETION,
    },
    "guided_muscular_rest_60s": {
        "id": "guided_muscular_rest_60s",
        "title": "Guided Muscular Rest (60s)",
        "instructions": "Release shoulder/jaw tension and perform slow seated somatic decompression.",
        "target_hypothesis": H2_AUTONOMIC_FATIGUE_DEPLETION,
    },
}

DEFAULT_CONVERGENCE_LOG_PATH = os.path.join("logs", "convergence_log.csv")
CONVERGENCE_THRESHOLD = 0.85
_LOG_LOCK = threading.Lock()

def _build_5d_cov(stds: Tuple[float, float, float, float, float]) -> np.ndarray:
    """
    5D covariance matrix over:
    [hr_deviation_bpm, hr_recovery_trend_bpm_min, response_magnitude_bpm, response_latency_sec, stress_relax_gap]
    """
    corr = np.array([
        [ 1.00,  0.25,  0.30,  0.20,  0.40],
        [ 0.25,  1.00, -0.45,  0.35,  0.25],
        [ 0.30, -0.45,  1.00, -0.40, -0.30],
        [ 0.20,  0.35, -0.40,  1.00,  0.25],
        [ 0.40,  0.25, -0.30,  0.25,  1.00],
    ], dtype=float)
    d = np.diag(stds)
    cov = d @ corr @ d
    return 0.5 * (cov + cov.T) + np.eye(5, dtype=float) * 1e-4

# Multivariate Gaussian Likelihoods conditioned on (arm_id, hypothesis) over the 14 parameters:
# Feature vector x = [hr_deviation_bpm, hr_recovery_trend_bpm_min, response_magnitude_bpm, response_latency_sec, stress_minus_relax]
LIKELIHOOD_MODELS_5D: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
    "paced_breathing_478_60s": {
        H1_ACUTE_SYMPATHETIC_STRESS: {
            "mu": np.array([3.5, -8.5, 8.2, 12.0, -2.5], dtype=float),
            "cov": _build_5d_cov((4.2, 4.0, 3.2, 6.5, 2.2)),
        },
        H2_AUTONOMIC_FATIGUE_DEPLETION: {
            "mu": np.array([5.5, -2.2, 2.8, 32.0, 1.5], dtype=float),
            "cov": _build_5d_cov((4.5, 3.8, 3.0, 9.0, 2.4)),
        },
        H3_REGULATED_BASELINE: {
            "mu": np.array([0.4, -1.5, 1.8, 18.0, -4.5], dtype=float),
            "cov": _build_5d_cov((3.2, 3.0, 2.5, 7.5, 2.0)),
        },
    },
    "box_breathing_4444_60s": {
        H1_ACUTE_SYMPATHETIC_STRESS: {
            "mu": np.array([3.8, -7.8, 7.5, 14.0, -2.2], dtype=float),
            "cov": _build_5d_cov((4.2, 4.0, 3.2, 6.8, 2.2)),
        },
        H2_AUTONOMIC_FATIGUE_DEPLETION: {
            "mu": np.array([5.2, -2.5, 3.1, 30.0, 1.2], dtype=float),
            "cov": _build_5d_cov((4.5, 3.8, 3.0, 9.0, 2.4)),
        },
        H3_REGULATED_BASELINE: {
            "mu": np.array([0.5, -1.4, 1.6, 19.0, -4.2], dtype=float),
            "cov": _build_5d_cov((3.2, 3.0, 2.5, 7.5, 2.0)),
        },
    },
    "visual_decompression_60s": {
        H1_ACUTE_SYMPATHETIC_STRESS: {
            "mu": np.array([6.5, -3.0, 3.2, 26.0, 1.0], dtype=float),
            "cov": _build_5d_cov((4.5, 3.8, 3.0, 8.5, 2.4)),
        },
        H2_AUTONOMIC_FATIGUE_DEPLETION: {
            "mu": np.array([2.8, -6.8, 6.9, 15.0, -2.8], dtype=float),
            "cov": _build_5d_cov((4.2, 3.8, 3.2, 7.0, 2.2)),
        },
        H3_REGULATED_BASELINE: {
            "mu": np.array([0.3, -1.2, 1.5, 20.0, -4.4], dtype=float),
            "cov": _build_5d_cov((3.2, 3.0, 2.5, 7.5, 2.0)),
        },
    },
    "guided_muscular_rest_60s": {
        H1_ACUTE_SYMPATHETIC_STRESS: {
            "mu": np.array([6.2, -2.8, 3.0, 28.0, 1.2], dtype=float),
            "cov": _build_5d_cov((4.5, 3.8, 3.0, 8.5, 2.4)),
        },
        H2_AUTONOMIC_FATIGUE_DEPLETION: {
            "mu": np.array([2.5, -7.2, 7.4, 14.0, -3.0], dtype=float),
            "cov": _build_5d_cov((4.2, 3.8, 3.2, 6.8, 2.2)),
        },
        H3_REGULATED_BASELINE: {
            "mu": np.array([0.2, -1.6, 2.0, 17.0, -4.6], dtype=float),
            "cov": _build_5d_cov((3.2, 3.0, 2.5, 7.5, 2.0)),
        },
    },
}

class BayesianBiometricEngine:
    """
    14-Parameter Discrete Bayesian Belief Engine + Thompson Sampling & UCB1 Bandit.
    """
    def __init__(
        self,
        log_path: str = DEFAULT_CONVERGENCE_LOG_PATH,
        convergence_threshold: float = CONVERGENCE_THRESHOLD,
        seed: int = 42,
    ) -> None:
        self.log_path = log_path
        self.convergence_threshold = float(np.clip(convergence_threshold, 0.50, 0.99))
        self.rng = np.random.default_rng(seed)

        self.beliefs: Dict[str, float] = {h: 1.0 / 3.0 for h in HYPOTHESIS_IDS}
        self.initial_entropy: float = 1.5850
        self.cumulative_entropy_reduction: float = 0.0

        self.bandit_alpha: Dict[str, float] = {arm: 2.0 for arm in MICRO_INTERVENTIONS}
        self.bandit_beta: Dict[str, float] = {arm: 1.4 for arm in MICRO_INTERVENTIONS}
        self.bandit_pulls: Dict[str, int] = {arm: 1 for arm in MICRO_INTERVENTIONS}
        self.bandit_reward_sum: Dict[str, float] = {arm: 0.70 for arm in MICRO_INTERVENTIONS}
        self.total_pulls: int = len(MICRO_INTERVENTIONS)

        self.iteration: int = 0
        self.last_selected_arm: str = "paced_breathing_478_60s"
        self.brier_history: List[float] = []
        self.logloss_history: List[float] = []

    @staticmethod
    def normalize_probs(probs: Dict[str, float], floor: float = 1e-4) -> Dict[str, float]:
        cleaned = {h: max(float(probs.get(h, 1.0 / 3.0)), floor) for h in HYPOTHESIS_IDS}
        tot = sum(cleaned.values())
        return {h: cleaned[h] / tot for h in HYPOTHESIS_IDS}

    @staticmethod
    def shannon_entropy(probs: Dict[str, float]) -> float:
        tot = sum(max(float(probs.get(h, 0.0)), 0.0) for h in HYPOTHESIS_IDS)
        if tot <= 0.0:
            return 1.5850
        ent = 0.0
        for h in HYPOTHESIS_IDS:
            p = max(float(probs.get(h, 0.0)), 0.0) / tot
            if p > 1e-12:
                ent -= p * math.log2(p)
        return round(float(max(ent, 0.0)), 4)

    def set_priors_from_subjective(
        self,
        subjective_stress_rating: float,
        subjective_relaxation_rating: float,
        hr_deviation_bpm: float = 0.0,
        hr_stability_pct: float = 92.0,
    ) -> Dict[str, float]:
        """Map (9) Subjective Stress, (10) Subjective Relaxation, (3) HR Deviation, (5) HR Stability to priors."""
        s = float(np.clip(subjective_stress_rating, 1.0, 10.0))
        r = float(np.clip(subjective_relaxation_rating, 1.0, 10.0))

        w_stress = max(0.15 + 0.12 * (s - 4.0) + 0.04 * max(hr_deviation_bpm, 0.0), 0.05)
        w_fatigue = max(0.15 + 0.08 * (10.0 - r) + 0.03 * max(94.0 - hr_stability_pct, 0.0), 0.05)
        w_base = max(0.15 + 0.11 * (r - s + 3.0) - 0.03 * abs(hr_deviation_bpm), 0.04)

        self.beliefs = self.normalize_probs({
            H1_ACUTE_SYMPATHETIC_STRESS: w_stress,
            H2_AUTONOMIC_FATIGUE_DEPLETION: w_fatigue,
            H3_REGULATED_BASELINE: w_base,
        }, floor=0.03)
        self.initial_entropy = self.shannon_entropy(self.beliefs)
        return dict(self.beliefs)

    @property
    def is_converged(self) -> bool:
        return max(self.beliefs.values()) >= self.convergence_threshold

    @staticmethod
    def _obs_vector_from_14(params_14: Dict[str, Any]) -> np.ndarray:
        dev = float(params_14.get("hr_deviation_bpm", 2.0))
        rec = float(params_14.get("hr_recovery_trend_bpm_min", -5.0))
        mag = float(params_14.get("response_magnitude_bpm", 6.0))
        lat = float(params_14.get("response_latency_sec", 15.0))
        gap = float(params_14.get("subjective_stress_rating", 4.0)) - float(params_14.get("subjective_relaxation_rating", 7.0))
        return np.array([dev, rec, mag, lat, gap], dtype=float)

    def _compute_posterior_batch(
        self,
        prior_vec: np.ndarray,
        arm_id: str,
        x_batch: np.ndarray,
        confidence_weight: float = 1.0,
    ) -> np.ndarray:
        x_2d = np.atleast_2d(np.asarray(x_batch, dtype=float))
        log_priors = np.log(np.clip(prior_vec, 1e-12, 1.0))
        log_joints = np.zeros((len(x_2d), len(HYPOTHESIS_IDS)), dtype=float)
        models = LIKELIHOOD_MODELS_5D[arm_id]
        w = float(np.clip(confidence_weight, 0.15, 1.5))

        for idx, hyp in enumerate(HYPOTHESIS_IDS):
            log_lik = multivariate_normal.logpdf(x_2d, mean=models[hyp]["mu"], cov=models[hyp]["cov"], allow_singular=True)
            log_joints[:, idx] = log_priors[idx] + w * np.atleast_1d(log_lik)

        max_lj = np.max(log_joints, axis=1, keepdims=True)
        unnorm = np.exp(np.clip(log_joints - max_lj, -500.0, 0.0))
        denom = np.sum(unnorm, axis=1, keepdims=True)
        return unnorm / np.where(denom <= 0.0, 1.0, denom)

    def expected_information_gain(self, arm_id: str, n_samples: int = 100) -> float:
        arm = arm_id if arm_id in LIKELIHOOD_MODELS_5D else "paced_breathing_478_60s"
        models = LIKELIHOOD_MODELS_5D[arm]
        current_h = self.shannon_entropy(self.beliefs)
        prior_vec = np.array([self.beliefs[h] for h in HYPOTHESIS_IDS], dtype=float)
        prior_vec = prior_vec / np.sum(prior_vec)

        rng_eig = np.random.default_rng(101)
        counts = rng_eig.multinomial(int(np.clip(n_samples, 30, 400)), prior_vec)
        draws = [
            np.atleast_2d(rng_eig.multivariate_normal(mean=models[hyp]["mu"], cov=models[hyp]["cov"], size=int(counts[idx])))
            for idx, hyp in enumerate(HYPOTHESIS_IDS) if int(counts[idx]) > 0
        ]
        if not draws:
            return 0.18
        post_batch = self._compute_posterior_batch(prior_vec, arm, np.vstack(draws), confidence_weight=0.95)
        clipped = np.clip(post_batch, 1e-12, 1.0)
        exp_post_h = float(np.mean(-np.sum(clipped * np.log2(clipped), axis=1)))
        return round(float(max(current_h - exp_post_h, 0.02)), 4)

    def select_intervention(
        self,
        method: str = "thompson",
        blocked_arms: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Select optimal micro-intervention via Thompson Sampling or UCB1."""
        blocked_set = {a for a in (blocked_arms or []) if a in MICRO_INTERVENTIONS}
        available = [a for a in MICRO_INTERVENTIONS if a not in blocked_set] or list(MICRO_INTERVENTIONS.keys())
        method_clean = (method or "thompson").strip().lower()
        leading_hyp = max(HYPOTHESIS_IDS, key=lambda h: self.beliefs[h])

        rankings: List[Dict[str, Any]] = []
        scores_by_arm: Dict[str, float] = {}

        for arm, meta in MICRO_INTERVENTIONS.items():
            alpha = max(float(self.bandit_alpha[arm]), 1e-3)
            beta = max(float(self.bandit_beta[arm]), 1e-3)
            pulls = max(int(self.bandit_pulls[arm]), 1)
            mean_rew = float(self.bandit_reward_sum[arm]) / pulls

            theta = float(self.rng.beta(alpha, beta))
            ucb1 = mean_rew + math.sqrt((2.0 * math.log(max(self.total_pulls, 2))) / pulls)
            eig = self.expected_information_gain(arm, n_samples=80)

            target_hyp = meta["target_hypothesis"]
            align_bonus = 0.22 * self.beliefs[target_hyp] + (0.12 if target_hyp == leading_hyp else 0.0)
            combined = (ucb1 * (1.0 + eig) + align_bonus) if "ucb" in method_clean else (theta * (1.0 + 1.45 * eig) + align_bonus)
            is_blocked = arm in blocked_set
            scores_by_arm[arm] = -1.0 if is_blocked else round(combined, 4)

            rankings.append({
                "arm_id": arm,
                "title": meta["title"],
                "instructions": meta["instructions"],
                "target_hypothesis": target_hyp,
                "alpha": round(alpha, 3),
                "beta": round(beta, 3),
                "pulls": pulls,
                "thompson_sample": round(theta, 4),
                "ucb1_score": round(ucb1, 4),
                "eig_bits": round(eig, 4),
                "combined_score": round(combined, 4),
                "blocked": is_blocked,
            })

        selected_arm = max(available, key=lambda a: scores_by_arm[a])
        self.last_selected_arm = selected_arm
        rankings.sort(key=lambda r: (not r["blocked"], r["combined_score"]), reverse=True)
        for r in rankings:
            r["selected"] = r["arm_id"] == selected_arm

        top_rank = next(r for r in rankings if r["arm_id"] == selected_arm)
        return {
            "intervention_id": selected_arm,
            "method": "ucb1" if "ucb" in method_clean else "thompson",
            "title": MICRO_INTERVENTIONS[selected_arm]["title"],
            "instructions": MICRO_INTERVENTIONS[selected_arm]["instructions"],
            "thompson_sample": top_rank["thompson_sample"],
            "ucb1_score": top_rank["ucb1_score"],
            "eig_bits": top_rank["eig_bits"],
            "rankings": rankings,
            "blocked_arms": sorted(blocked_set),
        }

    def update_beliefs(
        self,
        params_14: Dict[str, Any],
        intervention_id: str = "paced_breathing_478_60s",
    ) -> Dict[str, Any]:
        """
        Update discrete Bayesian beliefs from the 14 parameters, weighted by:
        (7) Signal Quality / Confidence, (8) Baseline Quality, and (11) Intervention Adherence.
        Updates Bandit arm rewards from (12) Response Magnitude, (13) Response Latency,
        (11) Intervention Adherence, and (14) Perceived Intervention Effectiveness.
        """
        t0 = time.perf_counter()
        arm = intervention_id if intervention_id in LIKELIHOOD_MODELS_5D else "paced_breathing_478_60s"
        self.iteration += 1

        prior_snapshot = dict(self.beliefs)
        entropy_pre = self.shannon_entropy(prior_snapshot)

        # Quality & Adherence precision weight
        sqi_w = float(params_14.get("signal_quality_pct", 95.0)) / 100.0
        base_w = float(params_14.get("baseline_quality_pct", 92.0)) / 100.0
        adh_w = float(params_14.get("intervention_adherence_pct", 96.0)) / 100.0
        confidence_weight = float(np.clip(sqi_w * base_w * adh_w * 1.15, 0.25, 1.35))

        obs_5d = self._obs_vector_from_14(params_14)
        prior_vec = np.array([prior_snapshot[h] for h in HYPOTHESIS_IDS], dtype=float)
        post_vec = self._compute_posterior_batch(prior_vec, arm, obs_5d.reshape(1, 5), confidence_weight=confidence_weight)[0]

        self.beliefs = self.normalize_probs({h: float(post_vec[i]) for i, h in enumerate(HYPOTHESIS_IDS)}, floor=1e-4)
        entropy_post = self.shannon_entropy(self.beliefs)
        entropy_reduction = round(max(entropy_pre - entropy_post, 0.0), 4)
        self.cumulative_entropy_reduction = round(max(self.initial_entropy - entropy_post, 0.0), 4)

        # Multi-Armed Bandit reward from Parameters 11, 12, 13, 14
        mag_norm = float(np.clip(float(params_14.get("response_magnitude_bpm", 6.0)) / 10.0, 0.0, 1.0))
        lat_norm = float(np.clip(1.0 - (float(params_14.get("response_latency_sec", 15.0)) / 60.0), 0.0, 1.0))
        eff_norm = float(np.clip(float(params_14.get("perceived_effectiveness_rating", 8.0)) / 10.0, 0.0, 1.0))
        reward = float(np.clip((0.35 * mag_norm + 0.25 * lat_norm + 0.25 * eff_norm + 0.15 * adh_w), 0.05, 0.98))

        self.bandit_alpha[arm] = round(self.bandit_alpha[arm] + reward, 4)
        self.bandit_beta[arm] = round(self.bandit_beta[arm] + (1.0 - reward), 4)
        self.bandit_pulls[arm] += 1
        self.bandit_reward_sum[arm] += reward
        self.total_pulls += 1

        top_hyp = max(HYPOTHESIS_IDS, key=lambda h: self.beliefs[h])
        top_prob = float(self.beliefs[top_hyp])
        converged = top_prob >= self.convergence_threshold

        # Calibration metrics (Brier score & Log-loss against MAP target)
        y_true = np.array([1.0 if h == top_hyp else 0.0 for h in HYPOTHESIS_IDS], dtype=float)
        y_prob = np.clip(np.array([self.beliefs[h] for h in HYPOTHESIS_IDS], dtype=float), 1e-6, 1.0 - 1e-6)
        brier = float(np.mean((y_prob - y_true) ** 2))
        ll = float(-np.sum(y_true * np.log(y_prob)))
        self.brier_history.append(round(brier, 4))
        self.logloss_history.append(round(ll, 4))

        result = {
            "iteration": self.iteration,
            "intervention_id": arm,
            "priors": prior_snapshot,
            "posteriors": dict(self.beliefs),
            "entropy_pre": entropy_pre,
            "entropy_post": entropy_post,
            "entropy_reduction_bits": entropy_reduction,
            "cumulative_entropy_reduction_bits": self.cumulative_entropy_reduction,
            "confidence_weight": round(confidence_weight, 3),
            "bandit_reward": round(reward, 4),
            "brier_score": round(brier, 4),
            "log_loss": round(ll, 4),
            "top_hypothesis": top_hyp,
            "top_hypothesis_label": HYPOTHESIS_LABELS[top_hyp],
            "top_probability": round(top_prob, 4),
            "converged": converged,
            "parameters_14": {k: params_14[k] for k in PARAMETER_14_KEYS if k in params_14},
            "processing_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        self._append_convergence_log(result)
        return result

    def _append_convergence_log(self, result: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        p14 = result["parameters_14"]
        row = {
            "logged_at_utc": sanitize_csv_cell(datetime.now(timezone.utc).isoformat()),
            "iteration": int(result["iteration"]),
            "intervention_id": sanitize_csv_cell(result["intervention_id"]),
            **{k: p14.get(k, 0.0) for k in PARAMETER_14_KEYS},
            "posterior_H1_STRESS": round(result["posteriors"][H1_ACUTE_SYMPATHETIC_STRESS], 5),
            "posterior_H2_FATIGUE": round(result["posteriors"][H2_AUTONOMIC_FATIGUE_DEPLETION], 5),
            "posterior_H3_BASELINE": round(result["posteriors"][H3_REGULATED_BASELINE], 5),
            "entropy_pre": result["entropy_pre"],
            "entropy_post": result["entropy_post"],
            "brier_score": result["brier_score"],
            "log_loss": result["log_loss"],
            "top_hypothesis": sanitize_csv_cell(result["top_hypothesis"]),
            "converged": bool(result["converged"]),
        }
        with _LOG_LOCK:
            exists = os.path.exists(self.log_path) and os.path.getsize(self.log_path) > 0
            with open(self.log_path, mode="a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not exists:
                    w.writeheader()
                w.writerow(row)

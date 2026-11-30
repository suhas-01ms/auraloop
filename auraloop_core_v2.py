"""
AuraLoop v2.2 — Strictly Locked 14-Parameter Clinical Extractor (+ RMSSD/HRV Proxy),
5D Discrete Bayesian Multi-Armed Bandit Engine, and Conversational Agent (OpenAI + Ollama).
"""

from __future__ import annotations

import csv
import json
import math
import os
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
CONVERGENCE_CSV = LOGS_DIR / "convergence_log.csv"

INDIAN_NORM_HR_MEAN = 72.0
INDIAN_NORM_HR_SD = 8.5
PRIOR_PSEUDO_COUNT = 5.0
CONVERGENCE_THRESHOLD = 0.85

HYPOTHESES = [
    "H1_ACUTE_SYMPATHETIC_STRESS",
    "H2_AUTONOMIC_FATIGUE_DEPLETION",
    "H3_REGULATED_BASELINE",
]

HYPOTHESIS_META: Dict[str, Dict[str, str]] = {
    "H1_ACUTE_SYMPATHETIC_STRESS": {
        "code": "H1",
        "label": "Cognitive Overload / Sympathetic Stress",
        "summary": "Elevated tonic HR with rapid vagal deceleration responsiveness.",
    },
    "H2_AUTONOMIC_FATIGUE_DEPLETION": {
        "code": "H2",
        "label": "Autonomic Fatigue Depletion",
        "summary": "Blunted recovery deceleration and delayed physiological latency.",
    },
    "H3_REGULATED_BASELINE": {
        "code": "H3",
        "label": "Regulated Homeostatic Baseline",
        "summary": "Resting HR aligned with Indian clinical norms and high beat stability.",
    },
}

BANDIT_ARMS: Dict[str, Dict[str, Any]] = {
    "PHYSIOLOGICAL_SIGH": {
        "name": "Cyclic Physiological Sigh",
        "cadence": "Double nasal inhale (2s + 1s) + slow 6s oral exhale",
        "duration_sec": 60,
        "target_h": "H1_ACUTE_SYMPATHETIC_STRESS",
        "rationale": "Maximizes rapid vagal braking and acute HR deceleration.",
    },
    "RESONANCE_BREATHING": {
        "name": "0.1 Hz Resonance Pacing",
        "cadence": "4.0s nasal inhale / 6.0s smooth exhale (6 breaths/min)",
        "duration_sec": 60,
        "target_h": "H1_ACUTE_SYMPATHETIC_STRESS",
        "rationale": "Entrains baroreflex resonance to stabilize beat-to-beat variance.",
    },
    "SOMATIC_DECOMPRESSION": {
        "name": "Somatic Decompression Micro-Reset",
        "cadence": "Progressive jaw/shoulder drop + panoramic gaze softening",
        "duration_sec": 60,
        "target_h": "H2_AUTONOMIC_FATIGUE_DEPLETION",
        "rationale": "Reduces muscular sympathetic load without respiratory fatigue.",
    },
    "CADENCE_GROUNDING": {
        "name": "4-4-4-4 Cadence Stabilization",
        "cadence": "4s inhale / 4s hold / 4s exhale / 4s hold",
        "duration_sec": 60,
        "target_h": "H3_REGULATED_BASELINE",
        "rationale": "Verifies steady-state autonomic regulation around resting baseline.",
    },
}


class EmpiricalBayesBaseline:
    def __init__(self, min_lock_samples: int = 12) -> None:
        self.min_lock_samples = min_lock_samples
        self.samples: Deque[float] = deque(maxlen=60)
        self.last_ingested_ts: float = 0.0
        self.locked_hr: Optional[float] = None
        self.quality_pct: float = 0.0

    def reset(self) -> None:
        self.samples.clear()
        self.last_ingested_ts = 0.0
        self.locked_hr = None
        self.quality_pct = 0.0

    def update(self, valid_pts: List[Tuple[float, float]], sqi_pct: float) -> Tuple[float, float, bool]:
        if self.locked_hr is not None:
            return self.locked_hr, self.quality_pct, True

        if sqi_pct >= 40.0 and valid_pts:
            for ts, hr in valid_pts:
                if ts > self.last_ingested_ts and 35.0 <= hr <= 210.0:
                    if not self.samples or abs(hr - self.samples[-1]) <= 25.0:
                        self.samples.append(float(hr))
                    self.last_ingested_ts = ts

        n = len(self.samples)
        if n == 0:
            return INDIAN_NORM_HR_MEAN, 0.0, False

        arr = np.array(self.samples, dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))

        weight = n / (n + PRIOR_PSEUDO_COUNT)
        blended = float(np.clip(weight * med + (1.0 - weight) * INDIAN_NORM_HR_MEAN, 35.0, 210.0))

        sample_score = min(1.0, n / float(self.min_lock_samples))
        dispersion_score = float(np.clip(1.0 - (mad / max(med, 1.0)) * 5.0, 0.0, 1.0)) if n >= 3 else 1.0
        self.quality_pct = round(100.0 * sample_score * (0.65 + 0.35 * dispersion_score), 1)

        if n >= self.min_lock_samples and self.quality_pct >= 80.0:
            self.locked_hr = round(blended, 1)
            return self.locked_hr, self.quality_pct, True

        return round(blended, 1), self.quality_pct, False


def _smooth_savgol_5(y: np.ndarray) -> np.ndarray:
    if len(y) < 5:
        return y
    kernel = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0
    padded = np.pad(y, (2, 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def extract_group_a_metrics(
    history: List[Dict[str, Any]],
    baseline_ctrl: EmpiricalBayesBaseline,
    stale_seconds: float,
    connected: bool = False,
    session_hr_window: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    seen_ts: set[float] = set()
    unique_history: List[Dict[str, Any]] = []
    for p in history:
        t_raw = p.get("t")
        if t_raw is None:
            continue
        ts = float(t_raw)
        if ts > 0 and ts not in seen_ts:
            seen_ts.add(ts)
            unique_history.append(p)

    valid_pts: List[Tuple[float, float]] = [
        (float(p["t"]), float(p["hr"]))
        for p in unique_history
        if p.get("hr") is not None and 35.0 <= float(p["hr"]) <= 210.0 and p.get("valid", True)
    ]

    if not unique_history:
        sqi = 0.0
    else:
        recent = unique_history[-20:]
        valid_ratio = sum(1 for p in recent if p.get("valid", True)) / len(recent)
        if stale_seconds <= 12.0:
            cadence_score = 1.0
        elif stale_seconds <= 45.0:
            cadence_score = max(0.20, 1.0 - 0.80 * ((stale_seconds - 12.0) / 33.0))
        else:
            cadence_score = 0.15 if connected else 0.0
        sqi = round(100.0 * valid_ratio * cadence_score, 1)

    if not valid_pts:
        base_hr, base_q, locked = baseline_ctrl.update([], sqi)
        return {
            "current_hr": 0.0,
            "baseline_hr": base_hr,
            "baseline_locked": locked,
            "hr_deviation": 0.0,
            "hr_zscore": 0.0,
            "hr_trend": 0.0,
            "hr_stability": None,
            "hr_recovery_trend": 0.0,
            "signal_quality": sqi,
            "baseline_quality": base_q,
            "rmssd_ms": 42.0,
            "stress_index": 35.0,
            "unique_samples": 0,
        }

    hrs = [v[1] for v in valid_pts]
    times = [v[0] for v in valid_pts]

    current_hr = round(float(hrs[-1]), 1)
    baseline_hr, baseline_quality, is_locked = baseline_ctrl.update(valid_pts, sqi)

    hr_deviation = round(current_hr - baseline_hr, 1)
    hr_zscore = round((current_hr - INDIAN_NORM_HR_MEAN) / INDIAN_NORM_HR_SD, 2)

    win_t = np.array(times[-20:], dtype=float)
    win_h = np.array(hrs[-20:], dtype=float)
    if len(win_t) >= 4 and (win_t[-1] - win_t[0]) >= 3.0:
        t_rel = win_t - win_t[0]
        slope_per_sec = float(np.polyfit(t_rel, _smooth_savgol_5(win_h), 1)[0])
        hr_trend = round(float(np.clip(slope_per_sec * 60.0, -45.0, 45.0)), 2)
    else:
        hr_trend = 0.0

    if len(hrs) >= 3:
        stab_win = np.array(hrs[-30:], dtype=float)
        med = float(np.median(stab_win))
        mad = float(np.median(np.abs(stab_win - med)))
        hr_stability: Optional[float] = round(
            float(100.0 * np.clip(1.0 - (mad / max(med, 1.0)), 0.0, 1.0)), 1
        )
        ibi_ms = 60000.0 / np.clip(stab_win, 40.0, 200.0)
        diffs = np.diff(ibi_ms)
        rmssd_ms = round(float(np.clip(np.sqrt(np.mean(diffs * diffs)), 8.0, 130.0)), 1)
        stress_index = round(float(np.clip(100.0 - 0.75 * rmssd_ms + 1.5 * max(0.0, hr_deviation), 5.0, 99.0)), 1)
    else:
        hr_stability = None
        rmssd_ms = 42.0
        stress_index = 35.0

    rec_pts = session_hr_window if session_hr_window and len(session_hr_window) >= 4 else valid_pts[-30:]
    if len(rec_pts) >= 4:
        rec_h = [p[1] for p in rec_pts]
        rec_t = [p[0] for p in rec_pts]
        peak_idx = int(np.argmax(rec_h))
        if len(rec_h) - peak_idx >= 3 and (rec_t[-1] - rec_t[peak_idx]) >= 3.0:
            dt_min = (rec_t[-1] - rec_t[peak_idx]) / 60.0
            hr_recovery_trend = round(float(np.clip((rec_h[-1] - rec_h[peak_idx]) / dt_min, -45.0, 45.0)), 2)
        else:
            hr_recovery_trend = hr_trend
    else:
        hr_recovery_trend = 0.0

    return {
        "current_hr": current_hr,
        "baseline_hr": baseline_hr,
        "baseline_locked": is_locked,
        "hr_deviation": hr_deviation,
        "hr_zscore": hr_zscore,
        "hr_trend": hr_trend,
        "hr_stability": hr_stability,
        "hr_recovery_trend": hr_recovery_trend,
        "signal_quality": sqi,
        "baseline_quality": baseline_quality,
        "rmssd_ms": rmssd_ms,
        "stress_index": stress_index,
        "unique_samples": len(valid_pts),
    }


@dataclass
class LoopRecord:
    loop_idx: int
    timestamp: str
    arm_id: str
    arm_name: str
    pre_hr: float
    post_hr: float
    adherence_pct: float
    response_magnitude: float
    response_latency_sec: float
    perceived_effectiveness: int
    posteriors: Dict[str, float]
    entropy_bits: float
    converged: bool
    top_hypothesis: str


class BayesianBanditEngine:
    LIKELIHOOD_MEANS: Dict[str, np.ndarray] = {
        "H1_ACUTE_SYMPATHETIC_STRESS": np.array([7.5, -6.5, 5.5, 16.0, 4.0]),
        "H2_AUTONOMIC_FATIGUE_DEPLETION": np.array([2.5, -1.0, 1.0, 44.0, 2.5]),
        "H3_REGULATED_BASELINE": np.array([0.0, -2.5, 1.5, 22.0, -3.5]),
    }
    LIKELIHOOD_SDS: Dict[str, np.ndarray] = {
        "H1_ACUTE_SYMPATHETIC_STRESS": np.array([4.5, 4.0, 3.0, 10.0, 2.8]),
        "H2_AUTONOMIC_FATIGUE_DEPLETION": np.array([4.0, 3.0, 2.2, 12.0, 2.8]),
        "H3_REGULATED_BASELINE": np.array([3.5, 3.0, 2.5, 12.0, 2.8]),
    }

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.posteriors: Dict[str, float] = {
            "H1_ACUTE_SYMPATHETIC_STRESS": 0.34,
            "H2_AUTONOMIC_FATIGUE_DEPLETION": 0.33,
            "H3_REGULATED_BASELINE": 0.33,
        }
        self.loop_count: int = 0
        self.rejected_arms: set[str] = set()
        self.arm_alpha: Dict[str, float] = {k: 2.0 for k in BANDIT_ARMS}
        self.arm_beta: Dict[str, float] = {k: 1.5 for k in BANDIT_ARMS}
        self.arm_pulls: Dict[str, int] = {k: 0 for k in BANDIT_ARMS}
        self.trajectory: List[Dict[str, Any]] = [
            {"loop": 0, **self.posteriors, "entropy": self.shannon_entropy()}
        ]
        self.history: List[LoopRecord] = []
        self._rng = np.random.default_rng(2026)

    def shannon_entropy(self) -> float:
        ent = 0.0
        for p in self.posteriors.values():
            if p > 1e-12:
                ent -= p * math.log2(p)
        return round(ent, 4)

    def top_hypothesis(self) -> Tuple[str, float]:
        best_h = max(self.posteriors, key=lambda h: self.posteriors[h])
        return best_h, self.posteriors[best_h]

    def is_converged(self) -> bool:
        _, prob = self.top_hypothesis()
        return prob >= CONVERGENCE_THRESHOLD

    def apply_subjective_prior(self, stress_1_10: int, relax_1_10: int, hr_deviation: float) -> Dict[str, float]:
        diff = float(stress_1_10 - relax_1_10)
        raw = {
            "H1_ACUTE_SYMPATHETIC_STRESS": math.exp(0.24 * diff + 0.08 * max(hr_deviation, 0.0)),
            "H2_AUTONOMIC_FATIGUE_DEPLETION": math.exp(0.10 * (10 - relax_1_10) - 0.05 * max(hr_deviation - 6.0, 0.0)),
            "H3_REGULATED_BASELINE": math.exp(-0.26 * diff - 0.09 * abs(hr_deviation)),
        }
        total = sum(raw.values())
        self.posteriors = {k: round(v / total, 4) for k, v in raw.items()}
        drift = round(1.0 - sum(self.posteriors.values()), 4)
        self.posteriors[HYPOTHESES[0]] = round(self.posteriors[HYPOTHESES[0]] + drift, 4)
        if self.loop_count == 0:
            self.trajectory[0] = {"loop": 0, **self.posteriors, "entropy": self.shannon_entropy()}
        return dict(self.posteriors)

    def rank_bandit_arms(self) -> List[Dict[str, Any]]:
        total_pulls = sum(self.arm_pulls.values()) + 1
        top_h, _ = self.top_hypothesis()
        ranked = []
        for arm_id, meta in BANDIT_ARMS.items():
            a = self.arm_alpha[arm_id]
            b = self.arm_beta[arm_id]
            mean_reward = a / (a + b)
            ts_sample = float(self._rng.beta(a, b))
            ucb = mean_reward + math.sqrt(1.5 * math.log(total_pulls + 1.0) / (self.arm_pulls[arm_id] + 1.0))
            align_bonus = 0.22 if meta["target_h"] == top_h else 0.0
            score = 0.45 * ts_sample + 0.35 * min(ucb, 1.5) + align_bonus
            ranked.append(
                {
                    "arm_id": arm_id,
                    "name": meta["name"],
                    "cadence": meta["cadence"],
                    "rationale": meta["rationale"],
                    "target_h": HYPOTHESIS_META[meta["target_h"]]["code"],
                    "expected_reward": round(mean_reward, 3),
                    "ucb_score": round(ucb, 3),
                    "combined_score": round(score, 3),
                    "pulls": self.arm_pulls[arm_id],
                    "rejected": arm_id in self.rejected_arms,
                }
            )
        ranked.sort(key=lambda r: (r["rejected"], -r["combined_score"]))
        return ranked

    def recommend_arm(self) -> Dict[str, Any]:
        for item in self.rank_bandit_arms():
            if not item["rejected"]:
                return item
        self.rejected_arms.clear()
        return self.rank_bandit_arms()[0]

    def reject_arm(self, arm_id: str) -> Dict[str, Any]:
        self.rejected_arms.add(arm_id)
        return self.recommend_arm()

    def update_after_session(
        self,
        arm_id: str,
        pre_hr: float,
        post_hr: float,
        hr_deviation: float,
        hr_recovery_trend: float,
        adherence_pct: float,
        response_magnitude: float,
        response_latency_sec: float,
        stress_1_10: int,
        relax_1_10: int,
        perceived_effectiveness: int,
        sqi_pct: float,
        baseline_quality_pct: float,
    ) -> LoopRecord:
        obs = np.array(
            [
                float(hr_deviation),
                float(hr_recovery_trend),
                float(response_magnitude),
                float(response_latency_sec),
                float(stress_1_10 - relax_1_10),
            ],
            dtype=float,
        )
        reliability = float(
            np.clip(
                0.40 * (sqi_pct / 100.0)
                + 0.25 * (baseline_quality_pct / 100.0)
                + 0.35 * (adherence_pct / 100.0),
                0.30,
                1.0,
            )
        )

        log_posts: Dict[str, float] = {}
        for h in HYPOTHESES:
            prior = max(self.posteriors[h], 1e-6)
            mu = self.LIKELIHOOD_MEANS[h]
            sd = self.LIKELIHOOD_SDS[h]
            z = (obs - mu) / sd
            log_lik = float(-0.5 * np.sum(z * z + np.log(2.0 * math.pi * sd * sd)))
            log_posts[h] = math.log(prior) + reliability * log_lik

        max_lp = max(log_posts.values())
        exp_vals = {h: math.exp(lp - max_lp) for h, lp in log_posts.items()}
        z_norm = sum(exp_vals.values())
        self.posteriors = {h: round(exp_vals[h] / z_norm, 4) for h in HYPOTHESES}

        phys_reward = float(np.clip((response_magnitude + 1.0) / 8.0, 0.0, 1.0))
        subj_reward = float(np.clip((perceived_effectiveness - 1.0) / 9.0, 0.0, 1.0))
        reward = 0.60 * phys_reward + 0.40 * subj_reward
        self.arm_alpha[arm_id] = self.arm_alpha.get(arm_id, 2.0) + reward * 2.0
        self.arm_beta[arm_id] = self.arm_beta.get(arm_id, 1.5) + (1.0 - reward) * 2.0
        self.arm_pulls[arm_id] = self.arm_pulls.get(arm_id, 0) + 1

        self.loop_count += 1
        ent = self.shannon_entropy()
        top_h, top_p = self.top_hypothesis()
        converged = top_p >= CONVERGENCE_THRESHOLD
        self.trajectory.append({"loop": self.loop_count, **self.posteriors, "entropy": ent})

        rec = LoopRecord(
            loop_idx=self.loop_count,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            arm_id=arm_id,
            arm_name=BANDIT_ARMS[arm_id]["name"],
            pre_hr=round(pre_hr, 1),
            post_hr=round(post_hr, 1),
            adherence_pct=round(adherence_pct, 1),
            response_magnitude=round(response_magnitude, 2),
            response_latency_sec=round(response_latency_sec, 1),
            perceived_effectiveness=int(perceived_effectiveness),
            posteriors=dict(self.posteriors),
            entropy_bits=ent,
            converged=converged,
            top_hypothesis=top_h,
        )
        self.history.append(rec)
        self._append_convergence_csv(rec, sqi_pct, baseline_quality_pct)
        return rec

    @staticmethod
    def _append_convergence_csv(rec: LoopRecord, sqi_pct: float, bq_pct: float) -> None:
        header = [
            "timestamp", "loop", "arm_id", "pre_hr_bpm", "post_hr_bpm",
            "adherence_pct", "response_magnitude_bpm", "response_latency_sec",
            "perceived_effectiveness", "p_h1_stress", "p_h2_fatigue",
            "p_h3_regulated", "entropy_bits", "sqi_pct", "baseline_quality_pct",
            "converged", "top_hypothesis",
        ]
        write_header = not CONVERGENCE_CSV.exists() or CONVERGENCE_CSV.stat().st_size == 0
        with CONVERGENCE_CSV.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if write_header:
                w.writerow(header)
            w.writerow([
                rec.timestamp, rec.loop_idx, rec.arm_id, rec.pre_hr, rec.post_hr,
                rec.adherence_pct, rec.response_magnitude, rec.response_latency_sec,
                rec.perceived_effectiveness,
                rec.posteriors["H1_ACUTE_SYMPATHETIC_STRESS"],
                rec.posteriors["H2_AUTONOMIC_FATIGUE_DEPLETION"],
                rec.posteriors["H3_REGULATED_BASELINE"],
                rec.entropy_bits, sqi_pct, bq_pct, rec.converged, rec.top_hypothesis,
            ])


class ClinicalConversationalAgent:
    PUSHBACK_KEYWORDS = ("switch", "another", "different", "too hard", "skip", "hate", "don't want", "dont want", "no breathing")
    RECALIBRATE_KEYWORDS = ("stairs", "walked", "ran", "coffee", "espresso", "recalibrate", "sitting still", "reset baseline")

    def __init__(self) -> None:
        self.memory: Deque[Dict[str, str]] = deque(maxlen=20)
        self.previous_response_id: Optional[str] = None
        self.api_key: str = os.environ.get("OPENAI_API_KEY", "").strip()
        self.ollama_url: str = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")

    def detect_intents(self, user_text: str) -> Dict[str, bool]:
        lower = user_text.lower()
        return {
            "pushback": any(kw in lower for kw in self.PUSHBACK_KEYWORDS),
            "suggest_recalibration": any(kw in lower for kw in self.RECALIBRATE_KEYWORDS),
        }

    def respond(
        self,
        user_text: str,
        metrics: Dict[str, Any],
        engine: BayesianBanditEngine,
        recommended_arm: Dict[str, Any],
        stress: int,
        relax: int,
    ) -> Tuple[str, Dict[str, bool]]:
        intents = self.detect_intents(user_text)
        self.memory.append({"role": "user", "text": user_text})

        if intents["pushback"]:
            recommended_arm = engine.reject_arm(recommended_arm["arm_id"])

        top_h, top_p = engine.top_hypothesis()
        top_label = HYPOTHESIS_META[top_h]["label"]
        stab_txt = f"{metrics['hr_stability']:.1f}%" if metrics["hr_stability"] is not None else "Warmup"
        rmssd_val = metrics.get("rmssd_ms", 42.0)

        prompt = (
            "You are AuraLoop, a clinical closed-loop autonomic experimentation assistant. "
            "Use zero emojis, concise clinical tone (max 3 sentences), never alter physiological baselines directly. "
            f"HR={metrics['current_hr']} BPM, Baseline={metrics['baseline_hr']} BPM, "
            f"Dev={metrics['hr_deviation']:+.1f} BPM, RMSSD={rmssd_val} ms, Stability={stab_txt}, SQI={metrics['signal_quality']}%, "
            f"Stress={stress}/10, Relax={relax}/10, Leading={top_label} ({top_p*100:.1f}%), "
            f"Entropy={engine.shannon_entropy():.3f} bits, Arm={recommended_arm['name']} ({recommended_arm['cadence']}). "
            f"Intents={intents}. User: {user_text}"
        )

        reply = ""
        if self.api_key:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.api_key)
                resp = client.chat.completions.create(
                    model=os.environ.get("AURALOOP_MODEL", "gpt-4o-mini"),
                    messages=[{"role": "system", "content": prompt}],
                    max_tokens=160,
                )
                reply = (resp.choices[0].message.content or "").strip()
            except Exception:
                reply = ""

        if not reply and os.environ.get("OLLAMA_MODEL"):
            try:
                req = urllib.request.Request(
                    self.ollama_url,
                    data=json.dumps({"model": os.environ["OLLAMA_MODEL"], "prompt": prompt, "stream": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=4.0) as r:
                    reply = json.loads(r.read().decode("utf-8")).get("response", "").strip()
            except Exception:
                reply = ""

        if not reply:
            parts = []
            if intents["pushback"]:
                parts.append(f"Understood. Rerouted Bandit prescription to {recommended_arm['name']} ({recommended_arm['cadence']}).")
            elif intents["suggest_recalibration"]:
                parts.append("Context shift logged. Baseline HR stays sensor-grounded; use 'Recalibrate Baseline' once seated quietly.")
            else:
                parts.append(
                    f"Telemetry reads {metrics['current_hr']:.1f} BPM ({metrics['hr_deviation']:+.1f} BPM vs "
                    f"{metrics['baseline_hr']:.1f} BPM baseline, RMSSD {rmssd_val:.1f} ms, SQI {metrics['signal_quality']:.0f}%)."
                )
            parts.append(
                f"Leading posterior is {top_label} at {top_p*100:.1f}% (H = {engine.shannon_entropy():.3f} bits). "
                f"Recommended 60s protocol: {recommended_arm['name']} — {recommended_arm['cadence']}."
            )
            reply = " ".join(parts)

        self.memory.append({"role": "assistant", "text": reply})
        return reply, intents

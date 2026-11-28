"""
agent.py — Autonomous Closed-Loop Conversational Agent with deque(maxlen=20) memory.
"""
from __future__ import annotations
import os, re
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple
from bayes_engine import (
    H1_ACUTE_SYMPATHETIC_STRESS,
    H2_AUTONOMIC_FATIGUE_DEPLETION,
    H3_REGULATED_BASELINE,
    HYPOTHESIS_IDS,
    HYPOTHESIS_LABELS,
    MICRO_INTERVENTIONS,
    BayesianBiometricEngine,
)

MAX_USER_INPUT_CHARS = 1000

ARM_BLOCK_PATTERNS: Dict[str, List[str]] = {
    "paced_breathing_478_60s": [r"\bno breath", r"\bcan'?t.*breath", r"\bskip.*breath", r"\bno 4-7-8", r"\bhold.*breath"],
    "box_breathing_4444_60s": [r"\bno breath", r"\bcan'?t.*breath", r"\bskip.*breath", r"\bno box"],
    "visual_decompression_60s": [r"\bcan'?t close.*eye", r"\bno eyes", r"\bkeep.*eyes open", r"\bskip.*visual"],
    "guided_muscular_rest_60s": [r"\bno muscular", r"\bskip.*muscular", r"\bno rest"],
}

CLARIFICATION_PATTERNS: List[str] = [r"\bwhy\b", r"\bhow does\b", r"\bexplain\b", r"\breason\b", r"\bwhy this\b"]
GENERIC_PUSHBACK_PATTERNS: List[str] = [r"\bsomething else\b", r"\banother\b", r"\bdifferent\b", r"\bswitch\b"]

def sanitize_text(text: str) -> str:
    raw = str(text or "")[:MAX_USER_INPUT_CHARS]
    return "".join(ch for ch in raw if ch.isprintable() or ch in ("\n", "\t")).strip()

class ConversationalAgent:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, model: Optional[str] = None) -> None:
        self.api_key = (api_key or os.getenv("OPENAI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")).strip()
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "").strip() or None
        self.model = (model or "gpt-4o-mini").strip()
        self.memory: Deque[Dict[str, Any]] = deque(maxlen=20)
        self.blocked_arms: List[str] = []
        self.last_prescribed_arm: str = "paced_breathing_478_60s"

    def get_memory_list(self) -> List[Dict[str, Any]]:
        return list(self.memory)

    @staticmethod
    def infer_subjective_ratings_from_text(
        user_text: str,
        default_stress: float = 7.0,
        default_relax: float = 4.0,
    ) -> Tuple[float, float]:
        text = sanitize_text(user_text).lower()
        stress, relax = default_stress, default_relax
        if any(k in text for k in ("stressed", "anxious", "racing", "panic", "deadline", "overwhelmed", "wired")):
            stress, relax = 8.5, 2.8
        elif any(k in text for k in ("drained", "exhausted", "fatigued", "tired", "burnout", "depleted", "heavy")):
            stress, relax = 6.8, 2.5
        elif any(k in text for k in ("calm", "relaxed", "good", "steady", "rested", "better")):
            stress, relax = 2.5, 8.2
        return stress, relax

    def _detect_pushback_and_clarification(self, user_text: str, current_arm: str) -> Tuple[List[str], bool]:
        text = sanitize_text(user_text).lower()
        newly_blocked: List[str] = []
        for arm_id, patterns in ARM_BLOCK_PATTERNS.items():
            if any(re.search(pat, text) for pat in patterns) and arm_id not in newly_blocked:
                newly_blocked.append(arm_id)
        if any(re.search(pat, text) for pat in GENERIC_PUSHBACK_PATTERNS):
            if current_arm in MICRO_INTERVENTIONS and current_arm not in newly_blocked:
                newly_blocked.append(current_arm)
        is_clarification = any(re.search(pat, text) for pat in CLARIFICATION_PATTERNS)
        return newly_blocked, is_clarification

    def handle_turn(
        self,
        user_text: str,
        engine: BayesianBiometricEngine,
        subjective_stress_rating: Optional[float] = None,
        subjective_relaxation_rating: Optional[float] = None,
        hr_deviation_bpm: float = 6.8,
        hr_stability_pct: float = 89.5,
        bandit_method: str = "thompson",
    ) -> Dict[str, Any]:
        safe_text = sanitize_text(user_text)
        self.memory.append({"role": "user", "text": safe_text, "timestamp": datetime.now(timezone.utc).isoformat()})

        newly_blocked, is_clarification = self._detect_pushback_and_clarification(safe_text, self.last_prescribed_arm)
        for arm in newly_blocked:
            if arm not in self.blocked_arms:
                self.blocked_arms.append(arm)
        if len(self.blocked_arms) >= len(MICRO_INTERVENTIONS):
            self.blocked_arms = self.blocked_arms[-2:]

        inferred_s, inferred_r = self.infer_subjective_ratings_from_text(safe_text)
        s_val = subjective_stress_rating if subjective_stress_rating is not None else inferred_s
        r_val = subjective_relaxation_rating if subjective_relaxation_rating is not None else inferred_r

        if engine.iteration == 0 and not newly_blocked and not is_clarification:
            engine.set_priors_from_subjective(
                subjective_stress_rating=s_val,
                subjective_relaxation_rating=r_val,
                hr_deviation_bpm=hr_deviation_bpm,
                hr_stability_pct=hr_stability_pct,
            )

        selection = engine.select_intervention(method=bandit_method, blocked_arms=self.blocked_arms)
        self.last_prescribed_arm = selection["intervention_id"]
        lead_hyp = max(HYPOTHESIS_IDS, key=lambda h: engine.beliefs[h])
        lead_prob = engine.beliefs[lead_hyp] * 100.0
        entropy_now = engine.shannon_entropy(engine.beliefs)

        if newly_blocked:
            b_names = ", ".join(MICRO_INTERVENTIONS[a]["title"] for a in newly_blocked if a in MICRO_INTERVENTIONS)
            reply = (
                f"Constraint registered — excluded {b_names}. Re-querying the Multi-Armed Bandit ({selection['method'].upper()}), "
                f"pivoting to {selection['title']} (Expected Info Gain: -{selection['eig_bits']:.3f} bits). {selection['instructions']}"
            )
            intent = "pushback_reroute"
        elif is_clarification:
            reply = (
                f"Referencing multi-turn memory: {HYPOTHESIS_LABELS[lead_hyp]} holds {lead_prob:.1f}% posterior probability "
                f"(Shannon Entropy: {entropy_now:.3f} bits). {selection['title']} was selected because it maximizes expected "
                f"entropy reduction (-{selection['eig_bits']:.3f} bits) across HR Deviation, HR Recovery Trend, and Response Latency."
            )
            intent = "clarification"
        else:
            reply = (
                f"Intake mapped (Subjective Stress {s_val:.1f}/10, Relaxation {r_val:.1f}/10, HR Deviation {hr_deviation_bpm:+.1f} BPM): "
                f"{HYPOTHESIS_LABELS[lead_hyp]} leads at {lead_prob:.1f}% (Entropy: {entropy_now:.3f} bits). "
                f"Prescribing {selection['title']} (EIG: -{selection['eig_bits']:.3f} bits). {selection['instructions']}"
            )
            intent = "intake_prescription"

        self.memory.append({"role": "agent", "text": reply, "timestamp": datetime.now(timezone.utc).isoformat(), "intent": intent})
        return {
            "reply": reply,
            "intent": intent,
            "subjective_stress_rating": s_val,
            "subjective_relaxation_rating": r_val,
            "priors": dict(engine.beliefs),
            "prescribed_intervention": selection,
            "blocked_arms": list(self.blocked_arms),
            "memory_turns": len(self.memory),
        }

    def summarize_loop_update(
        self,
        update_result: Dict[str, Any],
        engine: BayesianBiometricEngine,
        bandit_method: str = "thompson",
    ) -> Dict[str, Any]:
        p14 = update_result["parameters_14"]
        top_hyp = update_result["top_hypothesis"]
        top_label = update_result["top_hypothesis_label"]
        top_prob = update_result["top_probability"] * 100.0
        converged = update_result["converged"]
        arm_title = MICRO_INTERVENTIONS.get(update_result["intervention_id"], MICRO_INTERVENTIONS["paced_breathing_478_60s"])["title"]

        if converged:
            reply = (
                f"Loop {update_result['iteration']} complete ({arm_title}, Adherence {p14['intervention_adherence_pct']:.0f}%). "
                f"Response Magnitude: {p14['response_magnitude_bpm']:+.1f} BPM, Response Latency: {p14['response_latency_sec']:.1f}s, "
                f"HR Recovery Trend: {p14['hr_recovery_trend_bpm_min']:+.1f} BPM/min, HR Deviation: {p14['hr_deviation_bpm']:+.1f} BPM. "
                f"Shannon Entropy dropped to {update_result['entropy_post']:.3f} bits. "
                f"Root-cause converged on {top_label} at {top_prob:.1f}% (>= 85.0%)."
            )
            next_rx = None
        else:
            next_rx = engine.select_intervention(method=bandit_method, blocked_arms=self.blocked_arms)
            self.last_prescribed_arm = next_rx["intervention_id"]
            reply = (
                f"Loop {update_result['iteration']} complete ({arm_title}). Response Magnitude: {p14['response_magnitude_bpm']:+.1f} BPM, "
                f"Latency: {p14['response_latency_sec']:.1f}s. {top_label} shifted to {top_prob:.1f}% "
                f"(Entropy: {update_result['entropy_post']:.3f} bits). Prescribing Loop {update_result['iteration'] + 1}: "
                f"{next_rx['title']} (EIG: -{next_rx['eig_bits']:.3f} bits)."
            )

        self.memory.append({"role": "agent", "text": reply, "timestamp": datetime.now(timezone.utc).isoformat()})
        return {"reply": reply, "converged": converged, "top_hypothesis": top_hyp, "top_probability": update_result["top_probability"], "next_prescription": next_rx}

from __future__ import annotations

"""
agent.py
Autonomous Closed-Loop Conversational Agent using the official OpenAI Responses API:
- Model: gpt-6-luna (async/sync fallback)
- Stateful thread memory via previous_response_id and local deque(maxlen=20)
- Maps Subjective Stress Rating (1-10) and Relaxation Rating (1-10) to initial priors
- Proactively prescribes Bandit micro-interventions and routes user pushback seamlessly.
"""

import json
import math
import os
import re
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from bayes_engine import (
    H1_ACUTE_SYMPATHETIC_STRESS,
    H2_AUTONOMIC_FATIGUE_DEPLETION,
    H3_REGULATED_BASELINE,
    HYPOTHESIS_IDS,
    HYPOTHESIS_LABELS,
    MICRO_INTERVENTIONS,
    BayesianBiometricEngine,
)

try:
    from openai import OpenAI  # type: ignore
    HAS_OPENAI = True
except Exception:
    OpenAI = None
    HAS_OPENAI = False

MAX_USER_INPUT_CHARS = 1000

ARM_BLOCK_PATTERNS: Dict[str, List[str]] = {
    "paced_breathing_478_60s": [r"\bno breath", r"\bcan'?t.*breath", r"\bskip.*breath", r"\bno 4-7-8"],
    "box_breathing_4444_60s": [r"\bno breath", r"\bcan'?t.*breath", r"\bskip.*breath", r"\bno box"],
    "visual_decompression_60s": [r"\bcan'?t close.*eye", r"\bno eyes", r"\bkeep.*eyes open", r"\bskip.*visual"],
    "guided_muscular_rest_60s": [r"\bno muscular", r"\bskip.*muscular", r"\bno rest", r"\bcan'?t stand"],
}

CLARIFICATION_PATTERNS: List[str] = [r"\bwhy\b", r"\bhow does\b", r"\bexplain\b", r"\breason\b", r"\bwhy this\b"]
GENERIC_PUSHBACK_PATTERNS: List[str] = [r"\bsomething else\b", r"\banother\b", r"\bdifferent\b", r"\bswitch\b"]


class SubjectiveIntakeSchema(BaseModel):
    subjective_stress_rating: float = Field(..., ge=1.0, le=10.0, description="User reported stress score on 1-10 scale.")
    subjective_relaxation_rating: float = Field(..., ge=1.0, le=10.0, description="User reported relaxation score on 1-10 scale.")
    detected_constraint_or_pushback: Optional[str] = Field(None, description="Any activity or posture constraint reported by the user.")


def sanitize_text(text: str) -> str:
    raw = str(text or "")[:MAX_USER_INPUT_CHARS]
    return "".join(ch for ch in raw if ch.isprintable() or ch in ("\n", "\t")).strip()


class ConversationalAgent:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-6-luna",
    ) -> None:
        self.api_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        self.model = model.strip()
        self.memory: Deque[Dict[str, Any]] = deque(maxlen=20)
        self.blocked_arms: List[str] = []
        self.last_prescribed_arm: str = "paced_breathing_478_60s"
        self.previous_response_id: Optional[str] = None
        self.client: Any = None
        if HAS_OPENAI and self.api_key and OpenAI is not None:
            try:
                self.client = OpenAI(api_key=self.api_key)
            except Exception:
                self.client = None

    @property
    def is_llm_active(self) -> bool:
        return self.client is not None

    def get_memory_list(self) -> List[Dict[str, Any]]:
        return list(self.memory)

    def _rule_based_infer_ratings(self, text: str) -> Tuple[float, float]:
        low = text.lower()
        if any(k in low for k in ("stressed", "anxious", "racing", "panic", "deadline", "overwhelmed", "wired")):
            return 8.5, 2.5
        elif any(k in low for k in ("drained", "exhausted", "fatigued", "tired", "burnout", "depleted", "heavy")):
            return 7.0, 2.5
        elif any(k in low for k in ("calm", "relaxed", "good", "steady", "rested", "fine")):
            return 2.5, 8.5
        return 6.0, 4.5

    def _detect_pushback_and_clarification(self, user_text: str, current_arm: str) -> Tuple[List[str], bool]:
        text = user_text.lower()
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

        s_val = subjective_stress_rating
        r_val = subjective_relaxation_rating

        # Structured intake mapping via OpenAI Responses API (responses.parse) if online
        if (s_val is None or r_val is None) and self.is_llm_active and engine.iteration == 0:
            try:
                parse_call = self.client.responses.parse(
                    model=self.model,
                    input=f"Analyze user biometric check-in: '{safe_text}'",
                    instructions="Extract clinical subjective stress (1-10) and relaxation rating (1-10).",
                    text_format=SubjectiveIntakeSchema,
                )
                parsed_data = parse_call.output_text
                if parsed_data:
                    data_obj = json.loads(parsed_data)
                    s_val = float(data_obj.get("subjective_stress_rating", 7.0))
                    r_val = float(data_obj.get("subjective_relaxation_rating", 4.0))
            except Exception:
                s_val, r_val = self._rule_based_infer_ratings(safe_text)
        elif s_val is None or r_val is None:
            s_val, r_val = self._rule_based_infer_ratings(safe_text)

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

        # Generate conversational narrative using gpt-6-luna Responses API with stateful memory
        reply = ""
        if self.is_llm_active:
            system_instructions = (
                "You are AuraLoop's clinical neurophysiology experimentation agent. "
                "You treat biometric optimization as an active Bayesian bandit problem. "
                "Keep responses concise (2-3 sentences), highly empathetic, and clinically authoritative. "
                "Never cite fabricated parameters; refer strictly to the 14 locked metrics."
            )
            prompt_context = {
                "user_message": safe_text,
                "intent": "pushback" if newly_blocked else ("clarification" if is_clarification else "intake"),
                "leading_hypothesis": HYPOTHESIS_LABELS[lead_hyp],
                "confidence_pct": round(lead_prob, 1),
                "entropy_bits": entropy_now,
                "prescribed_intervention": selection["title"],
                "eig_bits": selection["eig_bits"],
                "instructions": selection["instructions"],
                "blocked_arms": self.blocked_arms,
            }
            try:
                response = self.client.responses.create(
                    model=self.model,
                    input=json.dumps(prompt_context),
                    instructions=system_instructions,
                    previous_response_id=self.previous_response_id,
                )
                self.previous_response_id = response.id
                reply = response.output_text.strip()
            except Exception:
                reply = ""

        # Deterministic clinical fallback if LLM is offline or unset
        if not reply:
            if newly_blocked:
                b_names = ", ".join(MICRO_INTERVENTIONS[a]["title"] for a in newly_blocked if a in MICRO_INTERVENTIONS)
                reply = (
                    f"Constraint registered — excluded {b_names}. Re-querying the Multi-Armed Bandit ({selection['method'].upper()}), "
                    f"pivoting to {selection['title']} (Expected Info Gain: -{selection['eig_bits']:.3f} bits). {selection['instructions']}"
                )
            elif is_clarification:
                reply = (
                    f"Referencing multi-turn memory: {HYPOTHESIS_LABELS[lead_hyp]} currently holds {lead_prob:.1f}% posterior probability "
                    f"(Shannon Entropy: {entropy_now:.3f} bits). {selection['title']} was selected because it maximizes expected "
                    f"entropy reduction (-{selection['eig_bits']:.3f} bits) across HR Deviation, HR Recovery Trend, and Response Latency."
                )
            else:
                reply = (
                    f"Intake mapped (Subjective Stress {s_val:.1f}/10, Relaxation {r_val:.1f}/10, HR Deviation {hr_deviation_bpm:+.1f} BPM): "
                    f"{HYPOTHESIS_LABELS[lead_hyp]} leads at {lead_prob:.1f}% (Entropy: {entropy_now:.3f} bits). "
                    f"Prescribing {selection['title']} (EIG: -{selection['eig_bits']:.3f} bits). {selection['instructions']}"
                )

        self.memory.append({"role": "agent", "text": reply, "timestamp": datetime.now(timezone.utc).isoformat()})
        return {
            "reply": reply,
            "subjective_stress_rating": s_val,
            "subjective_relaxation_rating": r_val,
            "priors": dict(engine.beliefs),
            "prescribed_intervention": selection,
            "blocked_arms": list(self.blocked_arms),
            "memory_turns": len(self.memory),
            "engine": "openai_gpt6_luna" if self.is_llm_active else "deterministic_clinical_fallback",
        }

    def summarize_loop_update(
        self,
        update_result: Dict[str, Any],
        engine: BayesianBiometricEngine,
        bandit_method: str = "thompson",
    ) -> Dict[str, Any]:
        p14 = update_result["parameters_14"]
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
        return {
            "reply": reply,
            "converged": converged,
            "top_hypothesis": update_result["top_hypothesis"],
            "top_probability": update_result["top_probability"],
            "next_prescription": next_rx,
        }
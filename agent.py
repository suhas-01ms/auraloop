"""
agent.py
Autonomous Closed-Loop Conversational Agent with deque(maxlen=20) multi-turn memory,
subjective-to-prior mapping, pushback/clarification routing, and clinical delta interpretation.
"""

from __future__ import annotations

import os
import re
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

from bayes_engine import (
    CANDIDATE_ARMS,
    CANONICAL_HYPOTHESES,
    H1_COGNITIVE_OVERLOAD,
    H2_AUTONOMIC_FATIGUE,
    H3_OPTIMAL_BASELINE,
    HYPOTHESES,
    INTERVENTION_ALIAS_MAP,
    BayesianBiometricEngine,
)

MAX_USER_INPUT_CHARS = 1000

INTAKE_KEYWORDS: Dict[str, List[str]] = {
    H1_COGNITIVE_OVERLOAD: [
        "overload", "wired", "stressed", "stress", "anxious", "anxiety", "racing",
        "debugging", "coding", "deadline", "overwhelmed", "tense", "focus", "screen",
        "eyes ache", "eye strain", "headache", "meeting", "frustrated",
    ],
    H2_AUTONOMIC_FATIGUE: [
        "drained", "exhausted", "fatigue", "fatigued", "tired", "burnout", "sleepy",
        "drowsy", "depleted", "sluggish", "heavy", "no energy", "poor sleep", "worn out",
    ],
    H3_OPTIMAL_BASELINE: [
        "good", "calm", "relaxed", "rested", "steady", "fine", "normal", "balanced",
    ],
}

ARM_BLOCK_PATTERNS: Dict[str, List[str]] = {
    "box_breathing_60s": [r"\bno breath", r"\bcan'?t.*breath", r"\bdon'?t.*breath", r"\bskip.*breath", r"\bno box"],
    "breathing_478_60s": [r"\bno breath", r"\bcan'?t.*breath", r"\bdon'?t.*breath", r"\bskip.*breath", r"\bno 4-7-8"],
    "visual_decompression_60s": [r"\bcan'?t close.*eye", r"\bno eyes", r"\bkeep.*eyes open", r"\bskip.*visual"],
    "active_rest_60s": [r"\bcan'?t stand", r"\bcannot stand", r"\bno standing", r"\bstay seated", r"\bno stretch"],
}

CLARIFICATION_PATTERNS: List[str] = [
    r"\bwhy\b", r"\bhow does\b", r"\bexplain\b", r"\breason\b", r"\bwhy did you pick\b",
]
GENERIC_PUSHBACK_PATTERNS: List[str] = [
    r"\bgive me something else\b", r"\banother one\b", r"\bdifferent\b", r"\bswitch\b",
]


def sanitize_user_message(text: str) -> str:
    raw = str(text or "")[:MAX_USER_INPUT_CHARS]
    return "".join(ch for ch in raw if ch.isprintable() or ch in ("\n", "\t")).strip()


class ConversationalAgent:
    """Closed-Loop Conversational Agent with multi-turn memory (`deque(maxlen=20)`)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = (
            api_key or os.getenv("OPENAI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "").strip() or None
        self.model = (model or "gpt-4o-mini").strip()
        self.memory: Deque[Dict[str, Any]] = deque(maxlen=20)
        self.blocked_arms: List[str] = []
        self.last_prescribed_arm: Optional[str] = None

    @property
    def is_llm_active(self) -> bool:
        return bool(self.api_key)

    def get_memory_list(self) -> List[Dict[str, Any]]:
        return list(self.memory)

    @staticmethod
    def _normalize_priors(raw: Dict[str, Any]) -> Dict[str, float]:
        scores = {h: max(float(raw.get(h, 1.0 / 3.0)), 0.04) for h in CANONICAL_HYPOTHESES}
        tot = sum(scores.values())
        norm = {h: round(scores[h] / tot, 4) for h in CANONICAL_HYPOTHESES}
        res = round(1.0 - sum(norm.values()), 4)
        top_k = max(CANONICAL_HYPOTHESES, key=lambda k: norm[k])
        norm[top_k] = round(norm[top_k] + res, 4)
        return {
            **norm,
            "H1_stress": norm[H1_COGNITIVE_OVERLOAD],
            "H2_fatigue": norm[H2_AUTONOMIC_FATIGUE],
            "H3_somatic": norm[H3_OPTIMAL_BASELINE],
        }

    def map_subjective_to_priors(self, user_text: str) -> Tuple[Dict[str, float], bool]:
        text = sanitize_user_message(user_text).lower()
        scores = {
            H1_COGNITIVE_OVERLOAD: 0.20,
            H2_AUTONOMIC_FATIGUE: 0.20,
            H3_OPTIMAL_BASELINE: 0.12,
        }
        matched = False
        for hyp, kw_list in INTAKE_KEYWORDS.items():
            for kw in kw_list:
                if kw in text:
                    scores[hyp] += 0.45
                    matched = True
        return self._normalize_priors(scores), matched

    def _detect_pushback_and_clarification(
        self,
        user_text: str,
        current_arm: Optional[str],
    ) -> Tuple[List[str], bool]:
        text = sanitize_user_message(user_text).lower()
        newly_blocked: List[str] = []
        for arm_id, patterns in ARM_BLOCK_PATTERNS.items():
            if any(re.search(pat, text) for pat in patterns) and arm_id not in newly_blocked:
                newly_blocked.append(arm_id)
        if any(re.search(pat, text) for pat in GENERIC_PUSHBACK_PATTERNS):
            target = INTERVENTION_ALIAS_MAP.get(current_arm or "", current_arm or "breathing_478_60s")
            if target in CANDIDATE_ARMS and target not in newly_blocked:
                newly_blocked.append(target)
        is_clarification = any(re.search(pat, text) for pat in CLARIFICATION_PATTERNS)
        return newly_blocked, is_clarification

    def handle_turn(
        self,
        user_text: str,
        engine: BayesianBiometricEngine,
        bandit_method: str = "thompson",
    ) -> Dict[str, Any]:
        safe_text = sanitize_user_message(user_text)
        self.memory.append(
            {
                "role": "user",
                "text": safe_text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        newly_blocked, is_clarification = self._detect_pushback_and_clarification(
            safe_text,
            current_arm=self.last_prescribed_arm or engine.last_selected_arm,
        )
        for arm in newly_blocked:
            if arm not in self.blocked_arms:
                self.blocked_arms.append(arm)
        if len(self.blocked_arms) >= len(CANDIDATE_ARMS):
            self.blocked_arms = self.blocked_arms[-2:]

        priors_updated = False
        if engine.iteration == 0 and not newly_blocked and not is_clarification:
            mapped_priors, matched = self.map_subjective_to_priors(safe_text)
            if matched or len(self.memory) <= 2:
                engine.set_priors(mapped_priors)
                priors_updated = True

        selection = engine.select_intervention(method=bandit_method, blocked_arms=self.blocked_arms)
        self.last_prescribed_arm = selection["intervention_id"]
        lead_hyp = max(CANONICAL_HYPOTHESES, key=lambda h: engine.beliefs[h])
        lead_prob = engine.beliefs[lead_hyp] * 100.0
        entropy_now = engine.shannon_entropy(engine.beliefs)

        if newly_blocked:
            b_names = ", ".join(CANDIDATE_ARMS[a]["title"] for a in newly_blocked if a in CANDIDATE_ARMS)
            reply = (
                f"Constraint registered — excluded {b_names}. Re-querying the Multi-Armed Bandit "
                f"({selection['method'].upper()}), the next optimal protocol is {selection['title']} "
                f"(Expected Info Gain: {selection['eig_bits']:.3f} bits). {selection['instructions']}"
            )
            intent = "pushback_reroute"
        elif is_clarification:
            reply = (
                f"Referencing multi-turn memory: {HYPOTHESES[lead_hyp]} currently holds {lead_prob:.1f}% "
                f"posterior probability (Shannon Entropy: {entropy_now:.3f} bits). {selection['title']} "
                f"maximizes expected entropy reduction ({selection['eig_bits']:.3f} bits) across RMSSD, "
                f"Baevsky SI, and Poincaré SD1/SD2."
            )
            intent = "clarification"
        else:
            reply = (
                f"Mapped subjective intake to non-uniform Bayesian priors: {HYPOTHESES[lead_hyp]} leads at "
                f"{lead_prob:.1f}% (Entropy: {entropy_now:.3f} bits). Prescribing {selection['title']} "
                f"(EIG: {selection['eig_bits']:.3f} bits). {selection['instructions']}"
            )
            intent = "intake_prescription"

        self.memory.append(
            {
                "role": "agent",
                "text": reply,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "intent": intent,
                "prescribed_arm": selection["intervention_id"],
            }
        )
        return {
            "reply": reply,
            "intent": intent,
            "priors": engine.posteriors,
            "priors_updated": priors_updated,
            "prescribed_intervention": selection,
            "newly_blocked": newly_blocked,
            "blocked_arms": list(self.blocked_arms),
            "memory_turns": len(self.memory),
            "mode": "llm_configured" if self.is_llm_active else "deterministic_clinical",
        }

    def summarize_loop_update(
        self,
        update_result: Dict[str, Any],
        engine: BayesianBiometricEngine,
        bandit_method: str = "thompson",
    ) -> Dict[str, Any]:
        d = update_result["deltas"]
        top_hyp = update_result["top_hypothesis"]
        top_prob = update_result["top_probability"] * 100.0
        converged = update_result["converged"]
        arm_title = CANDIDATE_ARMS.get(update_result["intervention_id"], CANDIDATE_ARMS["breathing_478_60s"])["title"]

        if converged:
            reply = (
                f"Loop {update_result['iteration']} complete ({arm_title}). Non-linear deltas: "
                f"RMSSD {d['delta_rmssd']:+.1f} ms, Baevsky SI {d['delta_si']:+.1f}, "
                f"SD1/SD2 {d['delta_sd1_sd2']:+.3f}, Breath Reactivity {d['delta_hr_db']:+.1f} BPM. "
                f"Shannon Entropy dropped to {update_result['entropy_post']:.3f} bits. "
                f"Diagnosis converged on {HYPOTHESES[top_hyp]} at {top_prob:.1f}% (>= 85.0%)."
            )
            next_rx = None
        else:
            next_rx = engine.select_intervention(method=bandit_method, blocked_arms=self.blocked_arms)
            self.last_prescribed_arm = next_rx["intervention_id"]
            reply = (
                f"Loop {update_result['iteration']} complete ({arm_title}). Deltas: "
                f"RMSSD {d['delta_rmssd']:+.1f} ms, Baevsky SI {d['delta_si']:+.1f}, "
                f"SD1/SD2 {d['delta_sd1_sd2']:+.3f}. {HYPOTHESES[top_hyp]} shifted to {top_prob:.1f}% "
                f"(Entropy: {update_result['entropy_post']:.3f} bits). Prescribing Loop {update_result['iteration'] + 1}: "
                f"{next_rx['title']} (EIG: {next_rx['eig_bits']:.3f} bits)."
            )

        self.memory.append(
            {
                "role": "agent",
                "text": reply,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "intent": "convergence" if converged else "revision",
            }
        )
        return {
            "reply": reply,
            "converged": converged,
            "top_hypothesis": top_hyp,
            "top_probability": update_result["top_probability"],
            "next_prescription": next_rx,
        }

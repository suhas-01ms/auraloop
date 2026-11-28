from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from bayes_engine import HYPOTHESES, HYPOTHESIS_IDS, INTERVENTIONS, INTERVENTION_IDS

try:
    from openai import OpenAI  # type: ignore

    HAS_OPENAI = True
except Exception:
    OpenAI = None
    HAS_OPENAI = False


SYMPTOM_KEYWORDS: Dict[str, List[str]] = {
    "H1_stress": [
        "stress", "stressed", "anxious", "anxiety", "panic", "heart racing",
        "racing", "palpitation", "deadline", "overwhelmed", "tense", "nervous",
        "adrenaline", "tight chest", "chest tight", "jittery", "pitch", "meeting",
    ],
    "H2_fatigue": [
        "tired", "fatigue", "fatigued", "exhausted", "brain fog", "foggy",
        "sleepy", "drowsy", "screen", "burnout", "unfocused", "drained",
        "eyes hurt", "eye strain", "heavy eyes", "sluggish", "mentally fried",
    ],
    "H3_somatic": [
        "dehydrated", "thirsty", "water", "headache", "dizzy", "lightheaded",
        "stiff", "neck", "back pain", "posture", "slouching", "cramps",
        "sore", "dry mouth", "sitting all day", "tension headache",
    ],
}

BLOCK_PATTERNS: Dict[str, List[str]] = {
    "A1_breathing": [
        r"\bno breath", r"\bcan'?t breath", r"\bdon'?t.*breath", r"\bskip.*breath",
        r"\bhate.*breath", r"\bbreath.*dizzy", r"\bno resonance", r"\bno paced breathing",
    ],
    "A2_sensory_rest": [
        r"\bcan'?t close.*eye", r"\bno eyes[- ]?closed", r"\bdon'?t.*close.*eye",
        r"\bkeep.*eyes open", r"\bdriving\b", r"\bpresenting\b", r"\bskip.*sensory",
        r"\bno sensory", r"\bwatching\b",
    ],
    "A3_hydration_stretch": [
        r"\bcan'?t stand", r"\bcannot stand", r"\bno standing", r"\bstay seated",
        r"\bno water", r"\bjust drank", r"\bdon'?t.*water", r"\bskip.*stretch",
        r"\bno stretch", r"\bcan'?t stretch", r"\bno posture", r"\bin a meeting\b",
    ],
}

UNBLOCK_PATTERNS: Dict[str, List[str]] = {
    "A1_breathing": [r"\bbreathing is fine", r"\bcan do breathing", r"\bunblock breathing"],
    "A2_sensory_rest": [r"\bcan close.*eye", r"\bsensory rest is fine", r"\bunblock sensory"],
    "A3_hydration_stretch": [r"\bcan stand", r"\bhave water", r"\bcan stretch", r"\bunblock stretch"],
}


class ConversationalAgent:
    """OpenAI-compatible intake & constraint handler with offline fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o-mini",
    ) -> None:
        self.api_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or None
        self.model = model
        self.client = self._build_client()

    def _build_client(self) -> Any:
        if not (HAS_OPENAI and self.api_key and OpenAI is not None):
            return None
        kwargs: Dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return OpenAI(**kwargs)

    def update_credentials(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        """Dynamically configure OpenAI-compatible credentials from the UI."""
        self.api_key = (api_key or "").strip()
        if base_url is not None:
            self.base_url = base_url.strip() or None
        if model:
            self.model = model.strip()
        self.client = self._build_client()

    @property
    def is_llm_active(self) -> bool:
        return self.client is not None

    @staticmethod
    def _normalize_priors(raw_priors: Dict[str, Any]) -> Dict[str, float]:
        """Validate and normalize initial priors to sum cleanly to 1.0."""
        cleaned: Dict[str, float] = {}
        for h in HYPOTHESIS_IDS:
            try:
                val = float(raw_priors.get(h, 1.0 / len(HYPOTHESIS_IDS)))
            except (TypeError, ValueError):
                val = 1.0 / len(HYPOTHESIS_IDS)
            cleaned[h] = max(val, 0.05)

        total = sum(cleaned.values())
        normalized = {h: round(cleaned[h] / total, 4) for h in HYPOTHESIS_IDS}
        # Adjust rounding residual on largest key so sum is exact 1.0
        residual = round(1.0 - sum(normalized.values()), 4)
        max_k = max(HYPOTHESIS_IDS, key=lambda h: normalized[h])
        normalized[max_k] = round(normalized[max_k] + residual, 4)
        return normalized

    def _deterministic_analyze(
        self,
        user_text: str,
        current_priors: Dict[str, float],
        blocked_actions: List[str],
        has_started_loop: bool,
    ) -> Dict[str, Any]:
        """Deterministic offline keyword & regex fallback."""
        text = user_text.lower().strip()

        newly_blocked: List[str] = []
        unblocked: List[str] = []

        for action_id, patterns in BLOCK_PATTERNS.items():
            if any(re.search(pat, text) for pat in patterns):
                if action_id not in blocked_actions:
                    newly_blocked.append(action_id)

        for action_id, patterns in UNBLOCK_PATTERNS.items():
            if any(re.search(pat, text) for pat in patterns):
                if action_id in blocked_actions and action_id not in newly_blocked:
                    unblocked.append(action_id)

        priors = dict(current_priors)
        matched_symptoms = False

        if not has_started_loop:
            scores = {h: 0.25 for h in HYPOTHESIS_IDS}
            for hyp_id, keywords in SYMPTOM_KEYWORDS.items():
                for kw in keywords:
                    if kw in text:
                        scores[hyp_id] += 1.0
                        matched_symptoms = True
            if matched_symptoms:
                priors = self._normalize_priors(scores)

        reply_parts: List[str] = []
        if newly_blocked:
            names = ", ".join(INTERVENTIONS[a]["title"] for a in newly_blocked)
            reply_parts.append(
                f"Constraint registered — I've excluded **{names}** from the Thompson Sampling action space."
            )
        if unblocked:
            names = ", ".join(INTERVENTIONS[a]["title"] for a in unblocked)
            reply_parts.append(f"Re-enabled **{names}** as an eligible micro-intervention.")

        if not has_started_loop and matched_symptoms:
            top_h = max(HYPOTHESIS_IDS, key=lambda h: priors[h])
            reply_parts.append(
                f"Initial Bayesian prior set with highest weight on **{HYPOTHESES[top_h]}** "
                f"({priors[top_h] * 100:.0f}%). Capture your sliding-window baseline or start the "
                "autonomous closed loop when ready."
            )
        elif not reply_parts:
            if has_started_loop:
                reply_parts.append(
                    "Constraints updated. The Bayesian controller will automatically factor this into "
                    "the next intervention selection."
                )
            else:
                reply_parts.append(
                    "Tell me how you feel physically or mentally (e.g., racing heart, screen fatigue, "
                    "dehydration) and any constraints (e.g., can't stand up), then capture your baseline."
                )

        return {
            "reply": " ".join(reply_parts),
            "priors": priors,
            "newly_blocked": newly_blocked,
            "unblocked": unblocked,
            "mode": "deterministic_fallback",
        }

    def analyze_message(
        self,
        user_text: str,
        current_priors: Dict[str, float],
        blocked_actions: List[str],
        has_started_loop: bool = False,
    ) -> Dict[str, Any]:
        """
        Parse user intake and constraints via OpenAI-compatible JSON output,
        falling back cleanly to deterministic parsing if offline.
        """
        if not self.client:
            return self._deterministic_analyze(
                user_text, current_priors, blocked_actions, has_started_loop
            )

        system_prompt = (
            "You are AuraLoop's biometric intake & constraint parser. "
            "Your ONLY responsibilities are:\n"
            "1) Map user symptom descriptions into initial prior probabilities over:\n"
            "   - H1_stress: Acute Sympathetic Overdrive\n"
            "   - H2_fatigue: Cognitive / Mental Fatigue\n"
            "   - H3_somatic: Somatic Load / Dehydration\n"
            "   Return valid floats >= 0.05 summing to 1.0. If has_started_loop is true, "
            "   keep current_priors unchanged because biometric Bayes updates are active.\n"
            "2) Detect user pushback or constraints that block/unblock:\n"
            "   - A1_breathing (60s Paced Resonance Breathing)\n"
            "   - A2_sensory_rest (60s Eyes-Closed Sensory Offload)\n"
            "   - A3_hydration_stretch (60s Hydration + Posture Reset)\n"
            "3) Return a concise, empathetic 1-2 sentence response.\n"
            "NEVER compute or guess post-intervention posteriors.\n"
            "Output valid JSON strictly matching:\n"
            '{"priors": {"H1_stress": float, "H2_fatigue": float, "H3_somatic": float}, '
            '"newly_blocked": [str], "unblocked": [str], "reply": str}'
        )

        user_payload = json.dumps(
            {
                "message": user_text,
                "current_priors": current_priors,
                "currently_blocked": blocked_actions,
                "has_started_loop": has_started_loop,
            }
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                timeout=10.0,
            )
            content = resp.choices[0].message.content or "{}"
            parsed = json.loads(content)

            priors = (
                dict(current_priors)
                if has_started_loop
                else self._normalize_priors(parsed.get("priors", current_priors))
            )
            newly_blocked = [
                a
                for a in parsed.get("newly_blocked", [])
                if a in INTERVENTION_IDS and a not in blocked_actions
            ]
            unblocked = [
                a
                for a in parsed.get("unblocked", [])
                if a in INTERVENTION_IDS and a in blocked_actions and a not in newly_blocked
            ]
            reply = str(parsed.get("reply", "Intake updated.")).strip()

            return {
                "reply": reply,
                "priors": priors,
                "newly_blocked": newly_blocked,
                "unblocked": unblocked,
                "mode": "openai",
            }
        except Exception:
            return self._deterministic_analyze(
                user_text, current_priors, blocked_actions, has_started_loop
            )
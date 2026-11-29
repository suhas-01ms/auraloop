"""
AuraLoop Pro — Self-Contained Medical Monitoring & Closed-Loop Bayesian Workstation
Run with: streamlit run auraloop_pro.py
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Clinical Constants (Strict 14-Parameter Lock)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

BLE_ENGINE_SCRIPT = BASE_DIR / "ble_engine_pro.py"
STATE_PATH = DATA_DIR / "pro_live_state.json"
SESSION_CTRL_PATH = DATA_DIR / "pro_session_ctrl.json"
CONVERGENCE_CSV = LOGS_DIR / "convergence_log.csv"

MAC_RE = re.compile(r"^([0-9A-F]{2}:){5}[0-9A-F]{2}$")
INDIAN_NORM_HR_MEAN = 72.0
INDIAN_NORM_HR_SD = 8.5
PRIOR_PSEUDO_COUNT = 5.0
CONVERGENCE_THRESHOLD = 0.85
SESSION_DURATION_SEC = 60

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
        "summary": "Blunted recovery slope and delayed physiological response latency.",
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
        "target_h": "H1_ACUTE_SYMPATHETIC_STRESS",
        "rationale": "Maximizes rapid vagal braking and acute HR deceleration.",
    },
    "RESONANCE_BREATHING": {
        "name": "0.1 Hz Resonance Pacing",
        "cadence": "4.0s nasal inhale / 6.0s smooth exhale (6 breaths/min)",
        "target_h": "H1_ACUTE_SYMPATHETIC_STRESS",
        "rationale": "Entrains baroreflex resonance to stabilize autonomic variance.",
    },
    "SOMATIC_DECOMPRESSION": {
        "name": "Somatic Decompression Micro-Reset",
        "cadence": "Jaw and shoulder release + panoramic visual softening",
        "target_h": "H2_AUTONOMIC_FATIGUE_DEPLETION",
        "rationale": "Lowers muscular sympathetic tone without respiratory exertion.",
    },
    "CADENCE_GROUNDING": {
        "name": "4-4-4-4 Cadence Stabilization",
        "cadence": "4s inhale / 4s hold / 4s exhale / 4s hold",
        "target_h": "H3_REGULATED_BASELINE",
        "rationale": "Confirms steady-state homeostatic regulation around resting baseline.",
    },
}

# Inline 1.5px monochrome clinical SVGs (strictly zero emojis)
SVG_PULSE = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="2 12 6 12 9 4 14 20 17 12 22 12"/></svg>'
SVG_BLE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="6.5 6.5 17.5 17.5 12 23 12 1 17.5 6.5 6.5 17.5"/></svg>'
SVG_BRIDGE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="2" width="12" height="20" rx="2"/><line x1="12" y1="18" x2="12.01" y2="18"/></svg>'
SVG_SIM = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="18" x2="12" y2="21"/></svg>'

st.set_page_config(
    page_title="AuraLoop | Clinical Autonomic Telemetry Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Clinical Signal Processor & 5D Bayesian Multi-Armed Bandit Engine
# ---------------------------------------------------------------------------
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
        disp_score = float(np.clip(1.0 - (mad / max(med, 1.0)) * 5.0, 0.0, 1.0)) if n >= 3 else 1.0
        self.quality_pct = round(100.0 * sample_score * (0.65 + 0.35 * disp_score), 1)

        if n >= self.min_lock_samples and self.quality_pct >= 80.0:
            self.locked_hr = round(blended, 1)
            return self.locked_hr, self.quality_pct, True

        return round(blended, 1), self.quality_pct, False


def _savgol5(y: np.ndarray) -> np.ndarray:
    if len(y) < 5:
        return y
    k = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0
    return np.convolve(np.pad(y, (2, 2), mode="edge"), k, mode="valid")


def extract_group_a(
    history: List[Dict[str, Any]],
    baseline_ctrl: EmpiricalBayesBaseline,
    stale_sec: float,
    connected: bool,
    session_window: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    seen_ts: set[float] = set()
    uniq: List[Dict[str, Any]] = []
    for p in history:
        t_raw = p.get("t")
        if t_raw is None:
            continue
        ts = float(t_raw)
        if ts > 0 and ts not in seen_ts:
            seen_ts.add(ts)
            uniq.append(p)

    valid_pts = [
        (float(p["t"]), float(p["hr"]))
        for p in uniq
        if p.get("hr") is not None and 35.0 <= float(p["hr"]) <= 210.0 and p.get("valid", True)
    ]

    if not uniq:
        sqi = 0.0
    else:
        recent = uniq[-20:]
        valid_ratio = sum(1 for p in recent if p.get("valid", True)) / len(recent)
        if stale_sec <= 12.0:
            cadence = 1.0
        elif stale_sec <= 45.0:
            cadence = max(0.20, 1.0 - 0.80 * ((stale_sec - 12.0) / 33.0))
        else:
            cadence = 0.15 if connected else 0.0
        sqi = round(100.0 * valid_ratio * cadence, 1)

    if not valid_pts:
        b_hr, b_q, b_lock = baseline_ctrl.update([], sqi)
        return {
            "current_hr": 0.0,
            "baseline_hr": b_hr,
            "baseline_locked": b_lock,
            "hr_deviation": 0.0,
            "hr_zscore": 0.0,
            "hr_trend": 0.0,
            "hr_stability": None,
            "hr_recovery_trend": 0.0,
            "signal_quality": sqi,
            "baseline_quality": b_q,
            "unique_samples": 0,
        }

    hrs = [v[1] for v in valid_pts]
    times = [v[0] for v in valid_pts]
    current_hr = round(float(hrs[-1]), 1)
    baseline_hr, baseline_q, locked = baseline_ctrl.update(valid_pts, sqi)
    hr_dev = round(current_hr - baseline_hr, 1)
    hr_z = round((current_hr - INDIAN_NORM_HR_MEAN) / INDIAN_NORM_HR_SD, 2)

    wt = np.array(times[-20:], dtype=float)
    wh = np.array(hrs[-20:], dtype=float)
    if len(wt) >= 4 and (wt[-1] - wt[0]) >= 3.0:
        slope_s = float(np.polyfit(wt - wt[0], _savgol5(wh), 1)[0])
        hr_trend = round(float(np.clip(slope_s * 60.0, -45.0, 45.0)), 2)
    else:
        hr_trend = 0.0

    if len(hrs) >= 3:
        sw = np.array(hrs[-30:], dtype=float)
        med = float(np.median(sw))
        mad = float(np.median(np.abs(sw - med)))
        hr_stab: Optional[float] = round(float(100.0 * np.clip(1.0 - (mad / max(med, 1.0)), 0.0, 1.0)), 1)
    else:
        hr_stab = None

    rec_pts = session_window if session_window and len(session_window) >= 4 else valid_pts[-30:]
    if len(rec_pts) >= 4:
        rh = [p[1] for p in rec_pts]
        rt = [p[0] for p in rec_pts]
        pk = int(np.argmax(rh))
        if len(rh) - pk >= 3 and (rt[-1] - rt[pk]) >= 3.0:
            hr_rec = round(float(np.clip((rh[-1] - rh[pk]) / ((rt[-1] - rt[pk]) / 60.0), -45.0, 45.0)), 2)
        else:
            hr_rec = hr_trend
    else:
        hr_rec = 0.0

    return {
        "current_hr": current_hr,
        "baseline_hr": baseline_hr,
        "baseline_locked": locked,
        "hr_deviation": hr_dev,
        "hr_zscore": hr_z,
        "hr_trend": hr_trend,
        "hr_stability": hr_stab,
        "hr_recovery_trend": hr_rec,
        "signal_quality": sqi,
        "baseline_quality": baseline_q,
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
    MEANS = {
        "H1_ACUTE_SYMPATHETIC_STRESS": np.array([7.5, -6.5, 5.5, 16.0, 4.0]),
        "H2_AUTONOMIC_FATIGUE_DEPLETION": np.array([2.5, -1.0, 1.0, 44.0, 2.5]),
        "H3_REGULATED_BASELINE": np.array([0.0, -2.5, 1.5, 22.0, -3.5]),
    }
    SDS = {
        "H1_ACUTE_SYMPATHETIC_STRESS": np.array([4.5, 4.0, 3.0, 10.0, 2.8]),
        "H2_AUTONOMIC_FATIGUE_DEPLETION": np.array([4.0, 3.0, 2.2, 12.0, 2.8]),
        "H3_REGULATED_BASELINE": np.array([3.5, 3.0, 2.5, 12.0, 2.8]),
    }

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.posteriors = {
            "H1_ACUTE_SYMPATHETIC_STRESS": 0.34,
            "H2_AUTONOMIC_FATIGUE_DEPLETION": 0.33,
            "H3_REGULATED_BASELINE": 0.33,
        }
        self.loop_count = 0
        self.rejected_arms: set[str] = set()
        self.alpha = {k: 2.0 for k in BANDIT_ARMS}
        self.beta = {k: 1.5 for k in BANDIT_ARMS}
        self.pulls = {k: 0 for k in BANDIT_ARMS}
        self.trajectory = [{"loop": 0, **self.posteriors, "entropy": self.entropy()}]
        self.history: List[LoopRecord] = []
        self._rng = np.random.default_rng(2026)

    def entropy(self) -> float:
        return round(-sum(p * math.log2(p) for p in self.posteriors.values() if p > 1e-12), 4)

    def top(self) -> Tuple[str, float]:
        h = max(self.posteriors, key=lambda k: self.posteriors[k])
        return h, self.posteriors[h]

    def converged(self) -> bool:
        return self.top()[1] >= CONVERGENCE_THRESHOLD

    def apply_prior(self, stress: int, relax: int, hr_dev: float) -> None:
        diff = float(stress - relax)
        raw = {
            "H1_ACUTE_SYMPATHETIC_STRESS": math.exp(0.24 * diff + 0.08 * max(hr_dev, 0.0)),
            "H2_AUTONOMIC_FATIGUE_DEPLETION": math.exp(0.10 * (10 - relax) - 0.05 * max(hr_dev - 6.0, 0.0)),
            "H3_REGULATED_BASELINE": math.exp(-0.26 * diff - 0.09 * abs(hr_dev)),
        }
        tot = sum(raw.values())
        self.posteriors = {k: round(v / tot, 4) for k, v in raw.items()}
        drift = round(1.0 - sum(self.posteriors.values()), 4)
        self.posteriors[HYPOTHESES[0]] = round(self.posteriors[HYPOTHESES[0]] + drift, 4)
        if self.loop_count == 0:
            self.trajectory[0] = {"loop": 0, **self.posteriors, "entropy": self.entropy()}

    def rank_arms(self) -> List[Dict[str, Any]]:
        tot_pulls = sum(self.pulls.values()) + 1
        top_h, _ = self.top()
        ranked = []
        for aid, meta in BANDIT_ARMS.items():
            a, b = self.alpha[aid], self.beta[aid]
            mean_r = a / (a + b)
            ts = float(self._rng.beta(a, b))
            ucb = mean_r + math.sqrt(1.5 * math.log(tot_pulls + 1.0) / (self.pulls[aid] + 1.0))
            bonus = 0.22 if meta["target_h"] == top_h else 0.0
            ranked.append(
                {
                    "arm_id": aid,
                    "name": meta["name"],
                    "cadence": meta["cadence"],
                    "rationale": meta["rationale"],
                    "target_h": HYPOTHESIS_META[meta["target_h"]]["code"],
                    "expected_reward": round(mean_r, 3),
                    "ucb_score": round(ucb, 3),
                    "score": round(0.45 * ts + 0.35 * min(ucb, 1.5) + bonus, 3),
                    "rejected": aid in self.rejected_arms,
                }
            )
        ranked.sort(key=lambda r: (r["rejected"], -r["score"]))
        return ranked

    def recommend(self) -> Dict[str, Any]:
        for r in self.rank_arms():
            if not r["rejected"]:
                return r
        self.rejected_arms.clear()
        return self.rank_arms()[0]

    def reject(self, arm_id: str) -> Dict[str, Any]:
        self.rejected_arms.add(arm_id)
        return self.recommend()

    def update(
        self,
        arm_id: str,
        pre_hr: float,
        post_hr: float,
        hr_dev: float,
        hr_rec: float,
        adherence: float,
        magnitude: float,
        latency: float,
        stress: int,
        relax: int,
        eff: int,
        sqi: float,
        bq: float,
    ) -> LoopRecord:
        obs = np.array([hr_dev, hr_rec, magnitude, latency, float(stress - relax)], dtype=float)
        rel = float(np.clip(0.40 * (sqi / 100.0) + 0.25 * (bq / 100.0) + 0.35 * (adherence / 100.0), 0.35, 1.0))

        logp = {}
        for h in HYPOTHESES:
            prior = max(self.posteriors[h], 1e-6)
            z = (obs - self.MEANS[h]) / self.SDS[h]
            ll = float(-0.5 * np.sum(z * z + np.log(2.0 * math.pi * self.SDS[h] ** 2)))
            logp[h] = math.log(prior) + rel * ll

        m = max(logp.values())
        ex = {h: math.exp(lp - m) for h, lp in logp.items()}
        zn = sum(ex.values())
        self.posteriors = {h: round(ex[h] / zn, 4) for h in HYPOTHESES}

        r_phys = float(np.clip((magnitude + 1.0) / 8.0, 0.0, 1.0))
        r_subj = float(np.clip((eff - 1.0) / 9.0, 0.0, 1.0))
        rew = 0.60 * r_phys + 0.40 * r_subj
        self.alpha[arm_id] += rew * 2.0
        self.beta[arm_id] += (1.0 - rew) * 2.0
        self.pulls[arm_id] += 1

        self.loop_count += 1
        ent = self.entropy()
        top_h, top_p = self.top()
        conv = top_p >= CONVERGENCE_THRESHOLD
        self.trajectory.append({"loop": self.loop_count, **self.posteriors, "entropy": ent})

        rec = LoopRecord(
            loop_idx=self.loop_count,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            arm_id=arm_id,
            arm_name=BANDIT_ARMS[arm_id]["name"],
            pre_hr=round(pre_hr, 1),
            post_hr=round(post_hr, 1),
            adherence_pct=round(adherence, 1),
            response_magnitude=round(magnitude, 2),
            response_latency_sec=round(latency, 1),
            perceived_effectiveness=int(eff),
            posteriors=dict(self.posteriors),
            entropy_bits=ent,
            converged=conv,
            top_hypothesis=top_h,
        )
        self.history.append(rec)
        self._write_csv(rec, sqi, bq)
        return rec

    @staticmethod
    def _write_csv(rec: LoopRecord, sqi: float, bq: float) -> None:
        hdr = [
            "timestamp", "loop", "arm_id", "pre_hr_bpm", "post_hr_bpm",
            "adherence_pct", "response_magnitude_bpm", "response_latency_sec",
            "perceived_effectiveness", "p_h1_stress", "p_h2_fatigue",
            "p_h3_regulated", "entropy_bits", "sqi_pct", "baseline_quality_pct",
            "converged", "top_hypothesis",
        ]
        new_file = not CONVERGENCE_CSV.exists() or CONVERGENCE_CSV.stat().st_size == 0
        with CONVERGENCE_CSV.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(hdr)
            w.writerow([
                rec.timestamp, rec.loop_idx, rec.arm_id, rec.pre_hr, rec.post_hr,
                rec.adherence_pct, rec.response_magnitude, rec.response_latency_sec,
                rec.perceived_effectiveness,
                rec.posteriors["H1_ACUTE_SYMPATHETIC_STRESS"],
                rec.posteriors["H2_AUTONOMIC_FATIGUE_DEPLETION"],
                rec.posteriors["H3_REGULATED_BASELINE"],
                rec.entropy_bits, sqi, bq, rec.converged, rec.top_hypothesis,
            ])


class ClinicalAgent:
    PUSHBACK = ("switch", "another", "different", "too hard", "skip", "hate", "don't want", "dont want")
    RECAL = ("stairs", "walked", "ran", "coffee", "espresso", "recalibrate", "sitting still", "reset baseline")

    def __init__(self) -> None:
        self.memory: Deque[Dict[str, str]] = deque(maxlen=20)
        self.prev_id: Optional[str] = None
        self.api_key = os.environ.get("OPENAI_API_KEY", "").strip()

    def reply(
        self,
        text: str,
        metrics: Dict[str, Any],
        engine: BayesianBanditEngine,
        arm: Dict[str, Any],
        stress: int,
        relax: int,
    ) -> Tuple[str, Dict[str, bool]]:
        lo = text.lower()
        intents = {
            "pushback": any(k in lo for k in self.PUSHBACK),
            "recalibrate": any(k in lo for k in self.RECAL),
        }
        self.memory.append({"role": "user", "text": text})
        if intents["pushback"]:
            arm = engine.reject(arm["arm_id"])

        top_h, top_p = engine.top()
        top_lbl = HYPOTHESIS_META[top_h]["label"]
        out = ""

        if self.api_key:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=self.api_key)
                prompt = (
                    "You are AuraLoop, a clinical closed-loop autonomic assistant. Zero emojis, concise tone, never alter sensor baselines. "
                    f"HR={metrics['current_hr']} BPM, Base={metrics['baseline_hr']} BPM, Dev={metrics['hr_deviation']:+.1f}, "
                    f"SQI={metrics['signal_quality']}%, Stress={stress}/10, Relax={relax}/10, "
                    f"Top={top_lbl} ({top_p*100:.1f}%), H={engine.entropy():.3f} bits, Arm={arm['name']} ({arm['cadence']}). "
                    f"Intents={intents}. User: {text}"
                )
                kw: Dict[str, Any] = {"model": os.environ.get("AURALOOP_MODEL", "gpt-6-luna"), "input": prompt}
                if self.prev_id:
                    kw["previous_response_id"] = self.prev_id
                resp = client.responses.create(**kw)
                self.prev_id = getattr(resp, "id", None)
                out = (getattr(resp, "output_text", "") or "").strip()
            except Exception:
                out = ""

        if not out:
            parts = []
            if intents["pushback"]:
                parts.append(f"Rerouted protocol to {arm['name']} ({arm['cadence']}).")
            elif intents["recalibrate"]:
                parts.append("Context shift noted. Baseline stays sensor-grounded; click Recalibrate Baseline once seated quietly.")
            else:
                parts.append(
                    f"Live telemetry is {metrics['current_hr']:.1f} BPM ({metrics['hr_deviation']:+.1f} BPM vs "
                    f"{metrics['baseline_hr']:.1f} BPM baseline, SQI {metrics['signal_quality']:.0f}%)."
                )
            parts.append(
                f"Leading belief: {top_lbl} at {top_p*100:.1f}% (H = {engine.entropy():.3f} bits). "
                f"Prescribed 60s protocol: {arm['name']} — {arm['cadence']}."
            )
            out = " ".join(parts)

        self.memory.append({"role": "assistant", "text": out})
        return out, intents


# ---------------------------------------------------------------------------
# UI Styling & Hardware Helpers
# ---------------------------------------------------------------------------
def render_html(markup: str) -> None:
    st.markdown("\n".join(line.lstrip() for line in markup.splitlines()), unsafe_allow_html=True)


def inject_css() -> None:
    render_html(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;500;600;700;800&display=swap');
:root {
  --canvas: #F5F5F2;
  --surface: #FFFFFF;
  --recessed: #EBEBE6;
  --ink: #111111;
  --muted: #3F3F3C;
  --rule: #DCDCD6;
  --red: #D71921;
  --sage: #0F766E;
}
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Bricolage Grotesque', sans-serif !important;
  font-variant-numeric: tabular-nums !important;
  color: var(--ink);
}
.stApp { background-color: var(--canvas) !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 1.0rem !important; padding-bottom: 2.5rem !important; max-width: 1460px !important; }

div[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: #FFFFFF !important;
  border: 1px solid #DCDCD6 !important;
  border-radius: 16px !important;
  padding: 15px 17px !important;
}

div.stButton > button,
div.stDownloadButton > button,
div.stFormSubmitButton > button {
  background: #FFFFFF !important;
  color: #111111 !important;
  border: 1.5px solid #111111 !important;
  border-radius: 11px !important;
  font-weight: 600 !important;
  font-size: 0.84rem !important;
  padding: 0.46rem 0.85rem !important;
  box-shadow: none !important;
}
div.stButton > button:hover,
div.stDownloadButton > button:hover,
div.stFormSubmitButton > button:hover {
  background: #111111 !important;
  color: #FFFFFF !important;
}
div.stButton > button[kind="primary"],
div.stFormSubmitButton > button[kind="primary"] {
  background: #111111 !important;
  color: #FFFFFF !important;
  border: 1.5px solid #111111 !important;
}
div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button[kind="primary"]:hover {
  background: #D71921 !important;
  border-color: #D71921 !important;
  color: #FFFFFF !important;
}

div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {
  background-color: #EBEBE6 !important;
  border: 1px solid #DCDCD6 !important;
  border-radius: 10px !important;
  color: #111111 !important;
}

button[data-baseweb="tab"] {
  font-weight: 700 !important;
  font-size: 0.79rem !important;
  letter-spacing: 0.04em !important;
  text-transform: uppercase !important;
  color: #3F3F3C !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: #111111 !important;
  border-bottom-color: #111111 !important;
}

.al-topbar {
  background: #FFFFFF;
  border: 1px solid #DCDCD6;
  border-radius: 16px;
  padding: 12px 18px;
  margin-bottom: 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.al-brand { display: flex; align-items: center; gap: 10px; }
.al-mark {
  width: 36px; height: 36px; border: 1.5px solid #111111; border-radius: 10px;
  display: flex; align-items: center; justify-content: center; background: #F5F5F2;
}
.al-wordmark { font-size: 1.28rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.05; }
.al-sub { font-size: 0.69rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: #3F3F3C; }

.al-pill-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
.al-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px;
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em; border: 1px solid #111111;
  background: #FFFFFF; color: #111111; white-space: nowrap;
}
.al-pill-live { background: #111111; color: #FFFFFF; border-color: #111111; }
.al-pill-sage { background: #0F766E; color: #FFFFFF; border-color: #0F766E; }
.al-pill-alert { background: #D71921; color: #FFFFFF; border-color: #D71921; }
.al-pill-muted { background: #EBEBE6; color: #111111; border-color: #DCDCD6; }
.al-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

.al-vital-hero { border-bottom: 1px solid #EBEBE6; padding-bottom: 12px; margin-bottom: 12px; }
.al-vital-kicker { display: flex; justify-content: space-between; font-size: 0.71rem; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase; color: #3F3F3C; }
.al-vital-num { font-size: 3.4rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1.02; margin: 6px 0 4px 0; }
.al-vital-unit { font-size: 1.0rem; font-weight: 700; color: #3F3F3C; margin-left: 4px; }
.al-vital-meta { font-size: 0.75rem; font-weight: 600; color: #3F3F3C; display: flex; justify-content: space-between; }

.al-subgrid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.al-subcell { background: #F5F5F2; border: 1px solid #EBEBE6; border-radius: 12px; padding: 10px 11px; }
.al-sub-label { font-size: 0.65rem; font-weight: 800; letter-spacing: 0.07em; text-transform: uppercase; color: #3F3F3C; }
.al-sub-val { font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em; margin: 3px 0 2px 0; line-height: 1.1; }
.al-sub-foot { font-size: 0.69rem; font-weight: 600; color: #3F3F3C; display: flex; justify-content: space-between; }

.al-scope-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; padding-bottom: 8px; margin-bottom: 4px; border-bottom: 1px solid #EBEBE6; }
.al-section { font-size: 0.73rem; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase; color: #3F3F3C; margin-bottom: 8px; }
.al-rx { background: #F5F5F2; border: 1.5px solid #111111; border-radius: 14px; padding: 14px 16px; margin: 10px 0 12px 0; }
.al-diag { background: #F5F5F2; border: 1px solid #DCDCD6; border-left: 4px solid #111111; border-radius: 12px; padding: 11px 14px; margin-bottom: 12px; }
.al-diag-sage { background: #F0FAF9; border: 1px solid #0F766E; border-left: 4px solid #0F766E; border-radius: 12px; padding: 11px 14px; margin-bottom: 12px; }
.al-bar-track { width: 100%; height: 9px; background: #EBEBE6; border-radius: 999px; overflow: hidden; margin-top: 4px; margin-bottom: 11px; }
.al-bar-fill { height: 100%; border-radius: 999px; }
.al-chat { max-height: 240px; overflow-y: auto; background: #F5F5F2; border-radius: 12px; padding: 10px 12px; margin-bottom: 10px; border: 1px solid #DCDCD6; }
.al-msg-u { background: #111111; color: #FFFFFF; border-radius: 10px; padding: 8px 11px; font-size: 0.83rem; margin-bottom: 8px; }
.al-msg-a { background: #FFFFFF; color: #111111; border: 1px solid #DCDCD6; border-radius: 10px; padding: 8px 11px; font-size: 0.83rem; margin-bottom: 8px; }
.al-log { background: #F5F5F2; border: 1px solid #DCDCD6; border-radius: 10px; padding: 10px 12px; font-family: ui-monospace, Consolas, monospace !important; font-size: 0.74rem; max-height: 165px; overflow-y: auto; line-height: 1.48; }
.al-strip { background: #FFFFFF; border: 1.5px solid #D71921; border-radius: 14px; padding: 12px 16px; margin-bottom: 12px; }
.al-dev { background: #F5F5F2; border: 1px solid #DCDCD6; border-radius: 11px; padding: 9px 14px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; font-size: 0.85rem; }
</style>
        """
    )


def init_state() -> None:
    defaults: Dict[str, Any] = {
        "stage": "PAIRING",
        "mode": None,
        "selected_mac": "BA:03:9C:36:65:5B",
        "selected_name": "MSFP1045",
        "daemon_proc": None,
        "scanned": [],
        "ble_filter": "",
        "pair_log": [f"[{time.strftime('%H:%M:%S')}] Hardware pairing gate initialized."],
        "baseline_ctrl": EmpiricalBayesBaseline(min_lock_samples=12),
        "bayes": BayesianBanditEngine(),
        "agent": ClinicalAgent(),
        "chat": [
            {
                "role": "assistant",
                "text": "AuraLoop online. Adjust Stress (09) & Relaxation (10) or message the agent to initialize the Bayesian prior.",
            }
        ],
        "stress": 8,
        "relax": 3,
        "eff": 8,
        "active_arm": "PHYSIOLOGICAL_SIGH",
        "session_active": False,
        "session_start": None,
        "session_pre_hr": None,
        "session_samples": [],
        "last_delta": None,
        "notice": None,
        "recal_hint": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def write_session_ctrl() -> None:
    payload = {
        "session_active": bool(st.session_state.get("session_active", False)),
        "session_start_ts": float(st.session_state.get("session_start") or 0.0),
        "stress": int(st.session_state.get("stress", 7)),
    }
    try:
        SESSION_CTRL_PATH.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def log_pair(msg: str) -> None:
    st.session_state["pair_log"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
    st.session_state["pair_log"] = st.session_state["pair_log"][-14:]


def stop_daemon() -> None:
    proc = st.session_state.get("daemon_proc")
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        st.session_state["daemon_proc"] = None


def start_daemon(virtual: bool = False, mac: Optional[str] = None, name: Optional[str] = None) -> Tuple[bool, str]:
    stop_daemon()
    use_mac = (mac or st.session_state["selected_mac"]).strip().upper()
    use_name = (name or st.session_state["selected_name"]).strip() or "BLE Watch"
    if not virtual and not MAC_RE.match(use_mac):
        return False, f"Invalid MAC format: {use_mac} (expected AA:BB:CC:DD:EE:FF)"

    st.session_state["selected_mac"] = use_mac
    st.session_state["selected_name"] = use_name
    st.session_state["baseline_ctrl"].reset()
    st.session_state["session_active"] = False
    st.session_state["session_samples"] = []
    write_session_ctrl()

    # Clear previous device state cleanly so zero stale packets carry over
    STATE_PATH.write_text(
        json.dumps(
            {
                "device_name": "MSFP1045-VIRTUAL" if virtual else use_name,
                "mac_address": use_mac,
                "mode": "VIRTUAL_MCUBE" if virtual else "REAL_BLE",
                "connected": False,
                "reconnecting": True,
                "reconnect_count": 0,
                "heartbeat_ts": time.time(),
                "packet_count": 0,
                "rejected_count": 0,
                "timestamp": 0.0,
                "history": [],
                "status_log": [f"[{time.strftime('%H:%M:%S')}] Initialized clean buffer for {use_name} [{use_mac}]"],
            }
        ),
        encoding="utf-8",
    )

    cmd = [sys.executable, str(BLE_ENGINE_SCRIPT)]
    cmd.append("--virtual") if virtual else cmd.extend(["--mac", use_mac, "--name", use_name])
    try:
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        st.session_state["daemon_proc"] = proc
        return True, f"Started telemetry daemon PID {proc.pid} ({'Virtual 0x20' if virtual else f'{use_name} [{use_mac}]'})."
    except Exception as exc:
        return False, f"Failed to start daemon: {exc}"


def scan_ble() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        res = subprocess.run(
            [sys.executable, str(BLE_ENGINE_SCRIPT), "--scan"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if res.returncode != 0:
            return [], (res.stderr or res.stdout or "Scanner failed").strip()[-300:]
        return json.loads(res.stdout.strip() or "[]"), None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def probe_bridge() -> Tuple[bool, str]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/state", timeout=1.5) as r:
            if r.status == 200:
                return True, "Connected to FastAPI Android SDK Bridge (:8000)."
    except Exception:
        pass
    try:
        with socket.create_connection(("127.0.0.1", 8001), timeout=1.2):
            return True, "Connected to local TCP Telemetry Bridge (:8001)."
    except Exception:
        pass
    return False, "No active Android SDK Bridge detected on :8000 or :8001."


def read_state() -> Dict[str, Any]:
    now = time.time()
    empty = {
        "connected": False,
        "reconnecting": False,
        "reconnect_count": 0,
        "fresh": False,
        "alive": False,
        "stale": 999.0,
        "device_name": st.session_state.get("selected_name", "MSFP1045"),
        "mac_address": st.session_state.get("selected_mac", "BA:03:9C:36:65:5B"),
        "mode": "DISCONNECTED",
        "packet_count": 0,
        "rejected_count": 0,
        "source_char": "NONE",
        "history": [],
        "status_log": [],
        "raw": {},
    }
    if not STATE_PATH.exists():
        return empty
    data = None
    for _ in range(3):
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            break
        except Exception:
            time.sleep(0.02)
    if not isinstance(data, dict):
        return empty

    pkt_ts = float(data.get("timestamp") or 0.0)
    hb_ts = float(data.get("heartbeat_ts") or pkt_ts or 0.0)
    stale_pkt = max(0.0, now - pkt_ts) if pkt_ts > 0 else 999.0
    stale_hb = max(0.0, now - hb_ts) if hb_ts > 0 else 999.0
    return {
        "connected": bool(data.get("connected", False)),
        "reconnecting": bool(data.get("reconnecting", False)),
        "reconnect_count": int(data.get("reconnect_count", 0)),
        "fresh": stale_pkt <= 15.0,
        "alive": stale_hb <= 6.0,
        "stale": round(stale_pkt, 1),
        "device_name": str(data.get("device_name") or "MSFP1045"),
        "mac_address": str(data.get("mac_address") or ""),
        "mode": str(data.get("mode") or "BLE"),
        "packet_count": int(data.get("packet_count") or 0),
        "rejected_count": int(data.get("rejected_count") or 0),
        "source_char": str(data.get("source_char") or "NONE"),
        "history": data.get("history") if isinstance(data.get("history"), list) else [],
        "status_log": data.get("status_log") if isinstance(data.get("status_log"), list) else [],
        "raw": data,
    }


def session_deltas(samples: List[Tuple[float, float]], pre_hr: float, t0: float, t1: float) -> Tuple[float, float, float, float]:
    elapsed = max(1.0, t1 - t0)
    adherence = round(min(100.0, 100.0 * elapsed / float(SESSION_DURATION_SEC)), 1)
    if not samples:
        return adherence, pre_hr, 0.0, float(SESSION_DURATION_SEC)
    tail = [h for _, h in samples[-6:]]
    post_hr = round(sum(tail) / len(tail), 1)
    mag = round(pre_hr - post_hr, 2)
    target = pre_hr - 2.0
    lat = round(min(elapsed, float(SESSION_DURATION_SEC)), 1)
    streak: Optional[float] = None
    for ts, hr in samples:
        if hr <= target:
            if streak is None:
                streak = ts
            elif ts - streak >= 5.0:
                lat = round(max(1.0, streak - t0), 1)
                break
        else:
            streak = None
    return adherence, post_hr, mag, lat


# ---------------------------------------------------------------------------
# STAGE 1: HARDWARE PAIRING GATE
# ---------------------------------------------------------------------------
def render_pairing() -> None:
    live = read_state()
    _, center, _ = st.columns([0.07, 0.86, 0.07])
    with center:
        render_html(
            f"""
<div class="al-topbar">
  <div class="al-brand">
    <div class="al-mark">{SVG_PULSE}</div>
    <div>
      <div class="al-wordmark">AURALOOP</div>
      <div class="al-sub">STAGE 01 // CLINICAL SENSOR PAIRING GATE</div>
    </div>
  </div>
  <span class="al-pill"><span class="al-dot" style="background:#D71921;"></span>AWAITING SENSOR</span>
</div>
            """
        )

        if live["alive"] and (live["connected"] or live["packet_count"] > 0):
            with st.container(border=True):
                c1, c2 = st.columns([3.2, 1.3])
                with c1:
                    render_html(
                        f'<div class="al-section" style="color:#0F766E; margin-bottom:2px;">ACTIVE STREAM DETECTED</div>'
                        f'<div style="font-size:0.98rem; font-weight:700;">{html.escape(live["device_name"])} '
                        f'[{html.escape(live["mac_address"])}] — {live["packet_count"]} packets</div>'
                    )
                with c2:
                    if st.button("Open Clinical Console", type="primary", key="open_live_now", width="stretch"):
                        st.session_state["mode"] = live["mode"]
                        st.session_state["stage"] = "CONSOLE"
                        st.rerun()

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            with st.container(border=True):
                render_html(
                    f'<div style="display:flex; justify-content:space-between; margin-bottom:8px;">'
                    f'<span class="al-section" style="margin:0;">01 / DIRECT BLE</span>{SVG_BLE}</div>'
                    f'<div style="font-size:1.06rem; font-weight:800; margin-bottom:6px;">Scan Laptop Bluetooth</div>'
                    f'<div style="font-size:0.82rem; color:#3F3F3C; min-height:60px; margin-bottom:8px;">'
                    f'Discovers <b>all</b> live BLE watches (Fire-Boltt, MSFP1045, Polar) plus Windows-paired devices. Turn phone Bluetooth off first.</div>'
                )
                if st.button("Scan Laptop Bluetooth (BLE)", type="primary", key="btn_scan", width="stretch"):
                    stop_daemon()
                    log_pair("Running 8s full Bluetooth scan + Windows paired merge...")
                    with st.spinner("Scanning all nearby Bluetooth devices (8s)..."):
                        devs, err = scan_ble()
                    if err:
                        log_pair(f"Scan error: {err}")
                        st.error(err)
                    else:
                        st.session_state["scanned"] = devs
                        log_pair(f"Scan finished: {len(devs)} device(s) discovered.")
                        st.rerun()

        with c2:
            with st.container(border=True):
                render_html(
                    f'<div style="display:flex; justify-content:space-between; margin-bottom:8px;">'
                    f'<span class="al-section" style="margin:0;">02 / ANDROID BRIDGE</span>{SVG_BRIDGE}</div>'
                    f'<div style="font-size:1.06rem; font-weight:800; margin-bottom:6px;">Android SDK Bridge</div>'
                    f'<div style="font-size:0.82rem; color:#3F3F3C; min-height:60px; margin-bottom:8px;">'
                    f'Connects to FastAPI telemetry gateway (<code>:8000</code>) or TCP stream (<code>:8001</code>).</div>'
                )
                if st.button("Connect Android SDK Bridge", key="btn_bridge", width="stretch"):
                    ok, msg = probe_bridge()
                    log_pair(msg)
                    if ok:
                        st.session_state["mode"] = "ANDROID_BRIDGE"
                        st.session_state["stage"] = "CONSOLE"
                        st.rerun()
                    else:
                        st.warning(msg)

        with c3:
            with st.container(border=True):
                render_html(
                    f'<div style="display:flex; justify-content:space-between; margin-bottom:8px;">'
                    f'<span class="al-section" style="margin:0;">03 / EVALUATION FALLBACK</span>{SVG_SIM}</div>'
                    f'<div style="font-size:1.06rem; font-weight:800; margin-bottom:6px;">Pair Virtual mCube Band</div>'
                    f'<div style="font-size:0.82rem; color:#3F3F3C; min-height:60px; margin-bottom:8px;">'
                    f'Streams responsive <code>0x20</code> byte[10] physiological packets at 1 Hz with vagal deceleration during 60s protocols.</div>'
                )
                if st.button("Pair Virtual mCube Band", key="btn_virt", width="stretch"):
                    ok, msg = start_daemon(virtual=True)
                    log_pair(msg)
                    if ok:
                        time.sleep(0.5)
                        st.session_state["mode"] = "VIRTUAL_MCUBE"
                        st.session_state["stage"] = "CONSOLE"
                        st.rerun()
                    else:
                        st.error(msg)

        with st.container(border=True):
            render_html('<div class="al-section">DIRECT MANUAL MAC CONNECT</div>')
            with st.form("mac_form"):
                f1, f2, f3 = st.columns([1.6, 1.8, 1.1])
                with f1:
                    m_name = st.text_input("Watch / Band Name", value=st.session_state["selected_name"])
                with f2:
                    m_mac = st.text_input("Bluetooth MAC", value=st.session_state["selected_mac"], placeholder="AA:BB:CC:DD:EE:FF")
                with f3:
                    st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
                    go_mac = st.form_submit_button("Connect MAC", type="primary", width="stretch")
                if go_mac:
                    ok, msg = start_daemon(virtual=False, mac=m_mac, name=m_name)
                    log_pair(msg)
                    if ok:
                        st.session_state["mode"] = "REAL_BLE"
                        st.session_state["stage"] = "CONSOLE"
                        st.rerun()
                    else:
                        st.error(msg)

        devs = st.session_state.get("scanned", [])
        if devs:
            with st.container(border=True):
                render_html(f'<div class="al-section">ALL DISCOVERED BLUETOOTH DEVICES ({len(devs)} FOUND)</div>')
                q = st.text_input(
                    "Filter",
                    value=st.session_state["ble_filter"],
                    placeholder="Type Fire-Boltt, MSFP, Polar, or MAC...",
                    label_visibility="collapsed",
                    key="ble_q",
                ).strip().lower()
                st.session_state["ble_filter"] = q
                shown = [d for d in devs if not q or q in d["name"].lower() or q in d["mac"].lower()]
                for i, d in enumerate(shown):
                    dn, dm = html.escape(d["name"]), html.escape(d["mac"])
                    is_w = any(k in d["name"].upper() for k in ("FIRE", "BOLTT", "FB", "BSW", "MSFP", "POLAR", "GARMIN", "WATCH", "BAND"))
                    tag = "PAIRED" if d.get("source") == "PAIRED" else f"{d.get('rssi', -99)} dBm"
                    badge = f'<span class="al-pill al-pill-sage">WATCH · {tag}</span>' if is_w else f'<span class="al-pill al-pill-muted">{tag}</span>'
                    a, b = st.columns([4.4, 1.2])
                    with a:
                        render_html(f'<div class="al-dev"><span><b>{dn}</b> <span style="color:#3F3F3C;">[{dm}]</span></span>{badge}</div>')
                    with b:
                        if st.button("Connect", key=f"conn_{i}_{d['mac']}", type="primary" if is_w else "secondary", width="stretch"):
                            ok, msg = start_daemon(virtual=False, mac=d["mac"], name=d["name"])
                            log_pair(msg)
                            if ok:
                                st.session_state["mode"] = "REAL_BLE"
                                st.session_state["stage"] = "CONSOLE"
                                st.rerun()
                            else:
                                st.error(msg)

        with st.container(border=True):
            render_html('<div class="al-section">GATT HANDSHAKE LOG</div>')
            merged = st.session_state["pair_log"] + live["status_log"][-6:]
            render_html(f'<div class="al-log">{"<br/>".join(html.escape(x) for x in merged[-10:])}</div>')


# ---------------------------------------------------------------------------
# STAGE 2: READ-ONLY 1 HZ CLINICAL MONITOR FRAGMENT (ZERO BUTTONS INSIDE)
# ---------------------------------------------------------------------------
@st.fragment(run_every="1s")
def render_live_monitor() -> None:
    live = read_state()
    b_ctrl: EmpiricalBayesBaseline = st.session_state["baseline_ctrl"]
    bayes: BayesianBanditEngine = st.session_state["bayes"]

    if st.session_state["session_active"] and live["fresh"] and live["history"]:
        last = live["history"][-1]
        if last.get("valid", True) and last.get("hr"):
            pt = (float(last["t"]), float(last["hr"]))
            buf = st.session_state["session_samples"]
            if not buf or buf[-1][0] != pt[0]:
                buf.append(pt)

    m = extract_group_a(
        history=live["history"],
        baseline_ctrl=b_ctrl,
        stale_sec=live["stale"],
        connected=live["connected"],
        session_window=st.session_state["session_samples"] if st.session_state["session_active"] else None,
    )
    st.session_state["latest_m"] = m
    st.session_state["latest_live"] = live

    dev_lbl = html.escape(f"{live['device_name']} [{live['mac_address']}]")
    l_status = "CONVERGED" if bayes.converged() else ("PROTOCOL ACTIVE" if st.session_state["session_active"] else "MONITORING")
    if live["connected"] and live["alive"]:
        c_pill = f'<span class="al-pill al-pill-live"><span class="al-dot" style="background:#D71921;"></span>CONNECTED · {dev_lbl}</span>'
        l_tag = '<span style="color:#D71921; font-weight:800;">LIVE</span>'
    elif live["alive"] and live["reconnecting"]:
        c_pill = f'<span class="al-pill al-pill-alert">LINKING / RECONNECTING ({live["reconnect_count"]})</span>'
        l_tag = '<span style="color:#D71921; font-weight:800;">LINKING</span>'
    else:
        c_pill = '<span class="al-pill al-pill-alert">STREAM OFFLINE · RESTART IN HARDWARE TAB</span>'
        l_tag = '<span style="color:#D71921; font-weight:800;">OFFLINE</span>'

    loop_cls = "al-pill al-pill-sage" if bayes.converged() else "al-pill"
    sqi_cls = "al-pill al-pill-sage" if m["signal_quality"] >= 80.0 else ("al-pill al-pill-alert" if m["signal_quality"] < 50.0 else "al-pill")
    render_html(
        f"""
<div class="al-pill-row">
  {c_pill}
  <span class="{loop_cls}">LOOP {bayes.loop_count:02d}/02 · {l_status}</span>
  <span class="{sqi_cls}">07 · SQI {m['signal_quality']:.0f}%</span>
  <span class="al-pill al-pill-muted">BASELINE {'LOCKED' if m['baseline_locked'] else 'CALIBRATING'}</span>
  <span class="al-pill al-pill-muted">{html.escape(live['source_char'])} · {live['packet_count']} PKTS</span>
</div>
        """
    )

    if st.session_state["session_active"] and st.session_state["session_start"]:
        el = min(SESSION_DURATION_SEC, int(time.time() - st.session_state["session_start"]))
        rem = max(0, SESSION_DURATION_SEC - el)
        pct = min(100, int(100 * el / SESSION_DURATION_SEC))
        arm = BANDIT_ARMS[st.session_state["active_arm"]]
        render_html(
            f"""
<div class="al-strip">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
    <span style="font-size:0.88rem;"><b>ACTIVE 60s PROTOCOL:</b> {html.escape(arm['name'])} &nbsp;·&nbsp; <span style="color:#3F3F3C;">{html.escape(arm['cadence'])}</span></span>
    <span class="al-pill al-pill-alert">00:{el:02d} / 01:00 &nbsp;·&nbsp; -{rem:02d}s ({pct}%)</span>
  </div>
  <div class="al-bar-track" style="margin:0;"><div class="al-bar-fill" style="width:{pct}%; background:#D71921;"></div></div>
</div>
            """
        )

    cv, cs = st.columns([1.28, 2.32], gap="medium")
    hr_txt = f"{m['current_hr']:.1f}" if m["current_hr"] > 0 else "--.-"
    dsign = "+" if m["hr_deviation"] >= 0 else ""
    dcol = "#D71921" if m["hr_deviation"] >= 5.0 else ("#0F766E" if m["hr_deviation"] <= -2.0 else "#111111")
    scol = "#0F766E" if m["signal_quality"] >= 75.0 else "#D71921"
    st_txt = f"{m['hr_stability']:.1f}%" if m["hr_stability"] is not None else "--.-"
    st_ft = f"Warmup {m['unique_samples']}/3" if m["hr_stability"] is None else "Inverse MAD"

    with cv:
        with st.container(border=True):
            render_html(
                f"""
<div class="al-vital-hero">
  <div class="al-vital-kicker"><span>01 · CURRENT HEART RATE</span>{l_tag}</div>
  <div class="al-vital-num">{hr_txt}<span class="al-vital-unit">BPM</span></div>
  <div class="al-vital-meta"><span>{html.escape(live['device_name'])}</span><span>{live['packet_count']} Samples</span></div>
</div>
<div class="al-subgrid">
  <div class="al-subcell">
    <div class="al-sub-label">02 · BASELINE HR</div>
    <div class="al-sub-val">{m['baseline_hr']:.1f} <span style="font-size:0.72rem; color:#3F3F3C;">BPM</span></div>
    <div class="al-sub-foot"><span>08 · BQ {m['baseline_quality']:.0f}%</span><span style="color:#0F766E;">{'LOCK' if m['baseline_locked'] else 'CAL'}</span></div>
  </div>
  <div class="al-subcell">
    <div class="al-sub-label">03 · HR DEVIATION</div>
    <div class="al-sub-val" style="color:{dcol};">{dsign}{m['hr_deviation']:.1f} <span style="font-size:0.72rem;">BPM</span></div>
    <div class="al-sub-foot"><span>Indian Norm</span><span>Z {m['hr_zscore']:+.2f}</span></div>
  </div>
  <div class="al-subcell">
    <div class="al-sub-label">05 · HR STABILITY</div>
    <div class="al-sub-val">{st_txt}</div>
    <div class="al-sub-foot"><span>{st_ft}</span><span>04 · {m['hr_trend']:+.1f}/m</span></div>
  </div>
  <div class="al-subcell">
    <div class="al-sub-label">07 · SIGNAL QUALITY</div>
    <div class="al-sub-val" style="color:{scol};">{m['signal_quality']:.0f}%</div>
    <div class="al-sub-foot"><span>Malik 5-Beat</span><span>{live['rejected_count']} Rej</span></div>
  </div>
</div>
                """
            )

    with cs:
        with st.container(border=True):
            render_html(
                f"""
<div class="al-scope-head">
  <span class="al-section" style="margin:0;">REAL-TIME BEAT-TO-BEAT HR OSCILLOSCOPE (60s)</span>
  <div style="display:flex; gap:12px; font-size:0.75rem; font-weight:700; color:#3F3F3C;">
    <span>04 · SLOPE: <b style="color:#111111;">{m['hr_trend']:+.1f} BPM/m</b></span>
    <span>06 · RECOVERY: <b style="color:#0F766E;">{m['hr_recovery_trend']:+.1f} BPM/m</b></span>
  </div>
</div>
                """
            )
            pts = [p for p in live["history"][-60:] if p.get("hr") is not None and p.get("valid", True)]
            if pts:
                t0 = float(pts[0]["t"])
                xs = [round(float(p["t"]) - t0, 1) for p in pts]
                ys = [float(p["hr"]) for p in pts]
            else:
                xs, ys = [0.0], [m["baseline_hr"]]

            base = m["baseline_hr"]
            xmax = max(60.0, xs[-1] if xs else 60.0)
            ymin = max(40.0, min(min(ys), base - 6.0) - 6.0)
            ymax = min(180.0, max(max(ys), base + 6.0) + 8.0)

            fig = go.Figure()
            fig.add_hrect(y0=base - 2.5, y1=base + 2.5, fillcolor="rgba(15, 118, 110, 0.11)", line_width=0)
            fig.add_hline(
                y=base,
                line_dash="dash",
                line_color="#0F766E",
                line_width=1.5,
                annotation_text=f"Baseline {base:.1f} BPM",
                annotation_position="top right",
                annotation_font=dict(color="#0F766E", size=11),
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    line=dict(color="#111111", width=2.4, shape="linear"),
                    marker=dict(size=4.5, color="#111111"),
                    fill="tozeroy",
                    fillcolor="rgba(17,17,17,0.04)",
                    hovertemplate="t=%{x:.1f}s<br>HR=%{y:.1f} BPM<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[xs[-1]],
                    y=[ys[-1]],
                    mode="markers",
                    marker=dict(size=9, color="#D71921", line=dict(color="#FFFFFF", width=2)),
                    hoverinfo="skip",
                )
            )
            fig.update_layout(
                height=265,
                margin=dict(l=42, r=14, t=10, b=34),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F9F9F7",
                xaxis=dict(title="Elapsed Window (s)", range=[0, xmax], gridcolor="#E4E4DE", griddash="dot", zeroline=False),
                yaxis=dict(title="Heart Rate (BPM)", range=[ymin, ymax], gridcolor="#E4E4DE", griddash="dot", zeroline=False),
                showlegend=False,
                font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#111111"),
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# STAGE 2: INTERACTIVE WORKSTATION (OUTSIDE 1s FRAGMENT -> 100% RELIABLE)
# ---------------------------------------------------------------------------
def render_console() -> None:
    bayes: BayesianBanditEngine = st.session_state["bayes"]
    agent: ClinicalAgent = st.session_state["agent"]
    b_ctrl: EmpiricalBayesBaseline = st.session_state["baseline_ctrl"]

    hb, hhw, hexp = st.columns([3.7, 1.15, 1.35])
    with hb:
        render_html(
            f'<div class="al-brand" style="padding:2px 0 6px 0;"><div class="al-mark">{SVG_PULSE}</div>'
            f'<div><div class="al-wordmark">AURALOOP</div><div class="al-sub">AUTONOMOUS CLOSED-LOOP BAYESIAN BIOMETRIC MONITOR</div></div></div>'
        )
    with hhw:
        if st.button("Hardware Gate", key="btn_hw_gate", width="stretch"):
            st.session_state["stage"] = "PAIRING"
            st.rerun()
    with hexp:
        csv_bytes = CONVERGENCE_CSV.read_bytes() if CONVERGENCE_CSV.exists() else b"timestamp,loop,arm_id,pre_hr_bpm,post_hr_bpm\n"
        st.download_button("Export Convergence CSV", data=csv_bytes, file_name="convergence_log.csv", mime="text/csv", key="btn_csv", width="stretch")

    if st.session_state.get("notice"):
        st.info(st.session_state["notice"])
        st.session_state["notice"] = None

    render_live_monitor()

    m = st.session_state.get("latest_m") or extract_group_a([], b_ctrl, 999.0, False)
    live = st.session_state.get("latest_live") or read_state()
    rec_arm = bayes.recommend()
    if not st.session_state["session_active"]:
        st.session_state["active_arm"] = rec_arm["arm_id"]
    arm = BANDIT_ARMS[st.session_state["active_arm"]]

    left_c, right_c = st.columns([1.18, 1.12], gap="medium")

    with left_c:
        with st.container(border=True):
            render_html('<div class="al-section">SUBJECTIVE INTAKE & MICRO-INTERVENTION CONTROL</div>')
            s1, s2, s3 = st.columns([1.2, 1.2, 0.9])
            with s1:
                st.session_state["stress"] = st.slider("09 · Stress (1-10)", 1, 10, int(st.session_state["stress"]), key="sl_stress")
            with s2:
                st.session_state["relax"] = st.slider("10 · Relaxation (1-10)", 1, 10, int(st.session_state["relax"]), key="sl_relax")
            with s3:
                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                if st.button("Sync Prior", key="btn_sync_prior", width="stretch"):
                    write_session_ctrl()
                    bayes.apply_prior(st.session_state["stress"], st.session_state["relax"], m["hr_deviation"])
                    th, tp = bayes.top()
                    st.session_state["chat"].append(
                        {"role": "assistant", "text": f"Prior synced (Stress {st.session_state['stress']}/10, Relax {st.session_state['relax']}/10). Leading: {HYPOTHESIS_META[th]['label']} ({tp*100:.1f}%)."}
                    )
                    st.rerun()
            write_session_ctrl()

            render_html(
                f"""
<div class="al-rx">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
    <span class="al-section" style="margin:0;">PRESCRIBED BANDIT PROTOCOL</span>
    <span class="al-pill al-pill-live">60s MICRO-RCT</span>
  </div>
  <div style="font-size:1.10rem; font-weight:800; margin-bottom:4px;">{html.escape(arm['name'])}</div>
  <div style="font-size:0.84rem; font-weight:700; margin-bottom:4px;">Cadence: {html.escape(arm['cadence'])}</div>
  <div style="font-size:0.80rem; color:#3F3F3C;">{html.escape(arm['rationale'])}</div>
</div>
                """
            )

            if not st.session_state["session_active"]:
                b1, b2 = st.columns([1.45, 1.0])
                with b1:
                    if st.button("Start 60s Session", type="primary", key="btn_start", width="stretch"):
                        pre = m["current_hr"] if m["current_hr"] > 0 else m["baseline_hr"]
                        st.session_state["session_active"] = True
                        st.session_state["session_start"] = time.time()
                        st.session_state["session_pre_hr"] = pre
                        st.session_state["session_samples"] = [(time.time(), pre)]
                        write_session_ctrl()
                        st.session_state["notice"] = f"Started 60s protocol: {arm['name']} (Pre-HR {pre:.1f} BPM)."
                        st.rerun()
                with b2:
                    if st.button("Pushback / Reroute", key="btn_reroute", width="stretch"):
                        nxt = bayes.reject(st.session_state["active_arm"])
                        st.session_state["active_arm"] = nxt["arm_id"]
                        st.session_state["chat"].append({"role": "assistant", "text": f"Bandit arm rerouted to {nxt['name']} ({nxt['cadence']})."})
                        st.rerun()
            else:
                st.session_state["eff"] = st.slider("14 · Perceived Effectiveness (1-10)", 1, 10, int(st.session_state["eff"]), key="sl_eff")
                d1, d2 = st.columns([1.5, 1.0])
                with d1:
                    if st.button("Complete & Update Bayes", type="primary", key="btn_done", width="stretch"):
                        t1 = time.time()
                        pre = float(st.session_state["session_pre_hr"] or m["baseline_hr"])
                        adh, post, mag, lat = session_deltas(
                            st.session_state["session_samples"],
                            pre,
                            float(st.session_state["session_start"] or t1),
                            t1,
                        )
                        rec = bayes.update(
                            arm_id=st.session_state["active_arm"],
                            pre_hr=pre,
                            post_hr=post,
                            hr_dev=m["hr_deviation"],
                            hr_rec=m["hr_recovery_trend"],
                            adherence=adh,
                            magnitude=mag,
                            latency=lat,
                            stress=st.session_state["stress"],
                            relax=st.session_state["relax"],
                            eff=st.session_state["eff"],
                            sqi=m["signal_quality"],
                            bq=m["baseline_quality"],
                        )
                        st.session_state["last_delta"] = rec
                        st.session_state["session_active"] = False
                        st.session_state["session_start"] = None
                        write_session_ctrl()
                        th, tp = bayes.top()
                        st.session_state["chat"].append(
                            {
                                "role": "assistant",
                                "text": (
                                    f"Loop {rec.loop_idx:02d} logged ({rec.arm_name}). Pre {rec.pre_hr} -> Post {rec.post_hr} BPM "
                                    f"(Mag {rec.response_magnitude:+.2f} BPM, Lat {rec.response_latency_sec:.1f}s, Adh {rec.adherence_pct:.0f}%). "
                                    f"Posterior: {HYPOTHESIS_META[th]['label']} = {tp*100:.1f}%."
                                ),
                            }
                        )
                        st.rerun()
                with d2:
                    if st.button("Abort", key="btn_abort", width="stretch"):
                        st.session_state["session_active"] = False
                        st.session_state["session_start"] = None
                        st.session_state["session_samples"] = []
                        write_session_ctrl()
                        st.rerun()

        with st.container(border=True):
            render_html('<div class="al-section">CONVERSATIONAL CLINICAL AGENT</div>')
            if st.session_state.get("recal_hint"):
                st.warning("Context shift logged. Sit quietly and click Recalibrate Baseline in Hardware & GATT.")
            rows_h = []
            for msg in st.session_state["chat"][-8:]:
                cls = "al-msg-u" if msg["role"] == "user" else "al-msg-a"
                who = "SUBJECT" if msg["role"] == "user" else "AURALOOP"
                rows_h.append(f'<div class="{cls}"><b>{who}:</b> {html.escape(msg["text"])}</div>')
            render_html(f'<div class="al-chat">{"".join(rows_h)}</div>')

            with st.form("agent_chat", clear_on_submit=True):
                ci, csb = st.columns([3.4, 1.0])
                with ci:
                    umsg = st.text_input("Chat", placeholder="Describe how you feel or type 'switch protocol'...", label_visibility="collapsed")
                with csb:
                    sent = st.form_submit_button("Send", type="primary", width="stretch")
                if sent and umsg.strip():
                    bayes.apply_prior(st.session_state["stress"], st.session_state["relax"], m["hr_deviation"])
                    rep, ints = agent.reply(umsg.strip(), m, bayes, rec_arm, st.session_state["stress"], st.session_state["relax"])
                    st.session_state["chat"].append({"role": "user", "text": umsg.strip()})
                    st.session_state["chat"].append({"role": "assistant", "text": rep})
                    if ints["recalibrate"]:
                        st.session_state["recal_hint"] = True
                    st.rerun()

    with right_c:
        with st.container(border=True):
            th, tp = bayes.top()
            ent = bayes.entropy()
            conv = bayes.converged()
            tm = HYPOTHESIS_META[th]
            bcls = "al-diag-sage" if conv else "al-diag"
            bdg = '<span class="al-pill al-pill-sage">CONVERGED >= 85%</span>' if conv else f'<span class="al-pill">H = {ent:.3f} BITS</span>'
            render_html(
                f"""
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
  <span class="al-section" style="margin:0;">BAYESIAN ROOT-CAUSE DIAGNOSTICS</span>{bdg}
</div>
<div class="{bcls}">
  <div style="font-size:0.67rem; font-weight:800; letter-spacing:0.08em; color:#3F3F3C;">LEADING HYPOTHESIS</div>
  <div style="font-size:1.05rem; font-weight:800; margin:2px 0;">{tm['code']} · {html.escape(tm['label'])} ({tp*100:.1f}%)</div>
  <div style="font-size:0.78rem; color:#3F3F3C;">{html.escape(tm['summary'])}</div>
</div>
                """
            )
            bh = []
            for h in HYPOTHESES:
                p = bayes.posteriors[h]
                pct = round(p * 100.0, 1)
                hm = HYPOTHESIS_META[h]
                col = "#0F766E" if (h == th and p >= CONVERGENCE_THRESHOLD) else ("#D71921" if h == "H1_ACUTE_SYMPATHETIC_STRESS" and h == th else "#111111")
                bh.append(
                    f'<div style="display:flex; justify-content:space-between; font-size:0.81rem; font-weight:700;">'
                    f'<span>{hm["code"]} · {html.escape(hm["label"])}</span><span>{pct:.1f}%</span></div>'
                    f'<div class="al-bar-track"><div class="al-bar-fill" style="width:{min(100.0, pct):.1f}%; background:{col};"></div></div>'
                )
            render_html("".join(bh))

            render_html('<div class="al-section" style="margin-top:4px;">MULTI-LOOP CONVERGENCE TRAJECTORY</div>')
            traj = bayes.trajectory
            figc = go.Figure()
            cmap = {
                "H1_ACUTE_SYMPATHETIC_STRESS": "#D71921",
                "H2_AUTONOMIC_FATIGUE_DEPLETION": "#3F3F3C",
                "H3_REGULATED_BASELINE": "#0F766E",
            }
            for h in HYPOTHESES:
                figc.add_trace(
                    go.Scatter(
                        x=[r["loop"] for r in traj],
                        y=[round(r[h] * 100.0, 1) for r in traj],
                        mode="lines+markers",
                        name=HYPOTHESIS_META[h]["code"],
                        line=dict(color=cmap[h], width=2.3, shape="linear"),
                        marker=dict(size=6),
                    )
                )
            figc.add_hline(y=85.0, line_dash="dot", line_color="#0F766E", annotation_text="85% Target", annotation_position="top left", annotation_font=dict(size=10, color="#0F766E"))
            figc.update_layout(
                height=190,
                margin=dict(l=38, r=12, t=8, b=30),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F9F9F7",
                xaxis=dict(title="Loop", dtick=1, gridcolor="#E4E4DE"),
                yaxis=dict(title="Posterior (%)", range=[0, 105], gridcolor="#E4E4DE"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                font=dict(family="Bricolage Grotesque, sans-serif", size=11, color="#111111"),
            )
            st.plotly_chart(figc, width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            t1, t2, t3 = st.tabs(["Session Delta & Bandit", "14-Parameter Ledger", "Hardware & GATT"])

            with t1:
                lr = st.session_state.get("last_delta")
                if lr is not None:
                    render_html(
                        f"""
<div class="al-subgrid" style="margin-bottom:10px;">
  <div class="al-subcell">
    <div class="al-sub-label">PRE -> POST HR</div>
    <div class="al-sub-val">{lr.pre_hr:.1f} -> {lr.post_hr:.1f}</div>
    <div class="al-sub-foot"><span>{html.escape(lr.arm_name[:18])}</span><span>BPM</span></div>
  </div>
  <div class="al-subcell">
    <div class="al-sub-label">12 · RESPONSE MAGNITUDE</div>
    <div class="al-sub-val" style="color:#0F766E;">{lr.response_magnitude:+.2f} <span style="font-size:0.72rem;">BPM</span></div>
    <div class="al-sub-foot"><span>11 · Adh {lr.adherence_pct:.0f}%</span><span>13 · {lr.response_latency_sec:.1f}s</span></div>
  </div>
</div>
                        """
                    )
                else:
                    render_html('<div style="font-size:0.82rem; color:#3F3F3C; margin-bottom:10px;">Run a 60s protocol on the left to populate Params 11–14.</div>')

                rows_arm = [
                    {
                        "Protocol Arm": r["name"],
                        "Target": r["target_h"],
                        "Reward": f"{r['expected_reward']:.2f}",
                        "UCB1": f"{r['ucb_score']:.2f}",
                        "State": "SKIPPED" if r["rejected"] else ("ACTIVE" if r["arm_id"] == st.session_state["active_arm"] else "READY"),
                    }
                    for r in bayes.rank_arms()
                ]
                st.dataframe(pd.DataFrame(rows_arm), hide_index=True, width="stretch")

            with t2:
                lr = st.session_state.get("last_delta")
                st_l = f"{m['hr_stability']:.1f}%" if m["hr_stability"] is not None else "Warmup (>=3 beats)"
                led = [
                    ("01", "A", "Current Heart Rate", f"{m['current_hr']:.1f} BPM"),
                    ("02", "A", "Baseline Heart Rate", f"{m['baseline_hr']:.1f} BPM"),
                    ("03", "A", "HR Deviation", f"{m['hr_deviation']:+.1f} BPM (Z={m['hr_zscore']:+.2f})"),
                    ("04", "A", "HR Trend / Slope", f"{m['hr_trend']:+.2f} BPM/min"),
                    ("05", "A", "HR Stability", st_l),
                    ("06", "A", "HR Recovery Trend", f"{m['hr_recovery_trend']:+.2f} BPM/min"),
                    ("07", "A", "Signal Quality / Confidence", f"{m['signal_quality']:.1f}%"),
                    ("08", "A", "Baseline Quality", f"{m['baseline_quality']:.1f}%"),
                    ("09", "B", "Subjective Stress Rating", f"{st.session_state['stress']} / 10"),
                    ("10", "B", "Subjective Relaxation Rating", f"{st.session_state['relax']} / 10"),
                    ("11", "B", "Intervention Adherence", f"{lr.adherence_pct:.1f}%" if lr else "Pending"),
                    ("12", "B", "Response Magnitude", f"{lr.response_magnitude:+.2f} BPM" if lr else "Pending"),
                    ("13", "B", "Response Latency", f"{lr.response_latency_sec:.1f} s" if lr else "Pending"),
                    ("14", "B", "Perceived Effectiveness", f"{st.session_state['eff']} / 10"),
                ]
                st.dataframe(pd.DataFrame(led, columns=["ID", "Grp", "Clinical Parameter", "Live Value"]), hide_index=True, width="stretch")

            with t3:
                x1, x2, x3 = st.columns(3)
                with x1:
                    if st.button("Recalibrate Baseline", key="btn_recal", width="stretch"):
                        b_ctrl.reset()
                        st.session_state["recal_hint"] = False
                        st.session_state["notice"] = "Baseline unlocked. Collecting fresh resting window."
                        st.rerun()
                with x2:
                    if st.button("Restart Stream", key="btn_restart", width="stretch"):
                        ok, msg = start_daemon(virtual=(st.session_state.get("mode") == "VIRTUAL_MCUBE"))
                        st.session_state["notice"] = msg
                        st.rerun()
                with x3:
                    if st.button("Reset Loops", key="btn_reset_l", width="stretch"):
                        bayes.reset()
                        st.session_state["last_delta"] = None
                        st.session_state["session_active"] = False
                        write_session_ctrl()
                        st.session_state["notice"] = "Bayesian posteriors reset to Loop 00."
                        st.rerun()

                if live["status_log"]:
                    render_html('<div class="al-section" style="margin-top:10px;">GATT DAEMON LOG</div>')
                    render_html(f'<div class="al-log">{"<br/>".join(html.escape(x) for x in live["status_log"][-12:])}</div>')

                insp = dict(live["raw"])
                if isinstance(insp.get("history"), list):
                    insp["history"] = f"<{len(insp['history'])} buffered samples>"
                st.json(insp)


def main() -> None:
    inject_css()
    init_state()
    if st.session_state["stage"] == "PAIRING":
        render_pairing()
    else:
        render_console()


if __name__ == "__main__":
    main()

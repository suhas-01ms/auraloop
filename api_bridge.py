"""
api_bridge.py — Ultra-Low-Latency FastAPI Server with O(1) Deque Ring Buffers & Optional pylsl.
"""
from __future__ import annotations
import asyncio, math, os, threading, time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator
from agent import ConversationalAgent
from bayes_engine import DEFAULT_COHORT_ID, DEFAULT_CONVERGENCE_LOG_PATH, INTERVENTION_ALIAS_MAP, BayesianBiometricEngine
from extractor import extract_streaming_features, load_indian_normative_cohorts

try:
    import pylsl  # type: ignore
    HAS_PYLSL = True
except Exception:
    pylsl = None
    HAS_PYLSL = False

class RingBufferTelemetryManager:
    def __init__(self, cohort_id: str = DEFAULT_COHORT_ID) -> None:
        self.cohort_id = cohort_id
        self.cohorts = load_indian_normative_cohorts()
        self.packet_ring: Deque[Dict[str, Any]] = deque(maxlen=300)
        self.rr_ring: Deque[float] = deque(maxlen=300)
        self.hr_ring: Deque[float] = deque(maxlen=300)
        self.spo2_ring: Deque[int] = deque(maxlen=300)
        self._lock = threading.RLock()
        self._seed_baseline_rings()

    def _seed_baseline_rings(self) -> None:
        rng = np.random.default_rng(42)
        t_sec = np.arange(0, 60, 1, dtype=float)
        rr_init = 769.2 + 19.5 * np.sin(2.0 * np.pi * 0.23 * t_sec) + 10.2 * np.sin(2.0 * np.pi * 0.095 * t_sec) + rng.normal(0.0, 4.2, size=60)
        with self._lock:
            for r in rr_init:
                self.rr_ring.append(round(float(r), 1))
            self.hr_ring.append(78.0)
            self.spo2_ring.append(98)

    def ingest_packet(self, device_name: str, sampling_rate_hz: int, ppg_raw: List[float], rr_ms: List[float], hr_bpm: float, spo2: int) -> Dict[str, Any]:
        clean_hr = float(min(max(hr_bpm, 30.0), 220.0))
        clean_spo2 = int(min(max(spo2, 50), 100))
        valid_rr = [round(float(r), 2) for r in rr_ms if math.isfinite(float(r)) and 270.0 <= float(r) <= 2000.0] or [round(60000.0 / clean_hr, 2)]
        pkt = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "device_name": str(device_name).strip()[:64] or "mCube-Band-01A",
            "sampling_rate_hz": int(min(max(sampling_rate_hz, 1), 2000)),
            "ppg_raw": [round(float(p), 4) for p in ppg_raw[:256] if math.isfinite(float(p))],
            "rr_ms": valid_rr, "hr_bpm": round(clean_hr, 2), "spo2": clean_spo2,
        }
        with self._lock:
            self.packet_ring.append(pkt)
            self.rr_ring.extend(valid_rr)
            self.hr_ring.append(clean_hr)
            self.spo2_ring.append(clean_spo2)
            rr_window = list(self.rr_ring)[-60:]
        return extract_streaming_features(rr_ms=rr_window, hr_bpm=clean_hr, spo2=clean_spo2, cohort_id=self.cohort_id, cohorts=self.cohorts)

    def simulate_intervention_shift(self, arm_id: str) -> None:
        canon = INTERVENTION_ALIAS_MAP.get(arm_id, "breathing_478_60s")
        rng = np.random.default_rng(int(time.time() * 100) % 100000)
        t_sec = np.arange(0, 60, 1, dtype=float)
        base_ibi, amp_rsa = (795.0, 29.5) if canon == "breathing_478_60s" else ((788.0, 27.0) if canon == "box_breathing_60s" else (782.0, 25.0))
        new_rr = base_ibi + amp_rsa * np.sin(2.0 * np.pi * 0.12 * t_sec) + rng.normal(0.0, 4.5, size=60)
        with self._lock:
            for r in new_rr:
                self.rr_ring.append(round(float(r), 1))
            self.hr_ring.append(round(60000.0 / float(np.mean(new_rr)), 2))

    def get_live_features(self) -> Dict[str, Any]:
        with self._lock:
            rr_window = list(self.rr_ring)[-60:]
            hr_val = self.hr_ring[-1] if self.hr_ring else 78.0
            spo2_val = self.spo2_ring[-1] if self.spo2_ring else 98
        return extract_streaming_features(rr_ms=rr_window, hr_bpm=hr_val, spo2=spo2_val, cohort_id=self.cohort_id, cohorts=self.cohorts)

    def get_latest_packet(self) -> Dict[str, Any]:
        with self._lock:
            if self.packet_ring:
                return dict(self.packet_ring[-1])
            rr_tail = [round(float(x), 1) for x in list(self.rr_ring)[-8:]]
            hr_val = float(self.hr_ring[-1]) if self.hr_ring else 78.0
            spo2_val = int(self.spo2_ring[-1]) if self.spo2_ring else 98
        return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "device_name": "mCube-Band-01A", "sampling_rate_hz": 1, "rr_ms": rr_tail, "hr_bpm": round(hr_val, 2), "spo2": spo2_val}

app = FastAPI(title="AuraLoop Clinical Biometric & Bayesian Engine API", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "http://localhost:3000"], allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Authorization"])

RING_MANAGER = RingBufferTelemetryManager()
ENGINE = BayesianBiometricEngine()
AGENT = ConversationalAgent()
SESSION_STATE: Dict[str, Any] = {"pre_metrics": None, "intervention_id": "breathing_478_60s", "started_at": None}

class IngestPacketRequest(BaseModel):
    device_name: str = Field(default="mCube-Band-01A", min_length=1, max_length=64)
    sampling_rate_hz: int = Field(default=1, ge=1, le=2000)
    ppg_raw: List[float] = Field(default_factory=list)
    rr_ms: List[float] = Field(default_factory=list)
    hr_bpm: float = Field(default=78.0)
    spo2: int = Field(default=98)

    @field_validator("hr_bpm")
    @classmethod
    def clamp_finite_hr(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("hr_bpm must be finite")
        return float(min(max(v, 30.0), 220.0))

    @field_validator("spo2")
    @classmethod
    def clamp_spo2(cls, v: int) -> int:
        return int(min(max(int(v), 50), 100))

    @field_validator("rr_ms", "ppg_raw")
    @classmethod
    def validate_finite_arrays(cls, arr: List[float]) -> List[float]:
        for x in arr:
            if not math.isfinite(float(x)):
                raise ValueError("Array values must be finite numbers")
        return arr[:300]

class ChatTurnRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    bandit_method: str = Field(default="thompson")

class SessionStartRequest(BaseModel):
    intervention_id: Optional[str] = Field(default=None)
    bandit_method: str = Field(default="thompson")

class SessionCompleteRequest(BaseModel):
    intervention_id: Optional[str] = Field(default=None)
    simulate_shift: bool = Field(default=True)

@app.post("/ingest")
async def ingest_packet(req: IngestPacketRequest) -> Dict[str, Any]:
    features = RING_MANAGER.ingest_packet(req.device_name, req.sampling_rate_hz, req.ppg_raw, req.rr_ms, req.hr_bpm, req.spo2)
    return {"status": "200 OK", "features": features, "posteriors": ENGINE.posteriors}

@app.post("/chat")
async def chat_endpoint(req: ChatTurnRequest) -> Dict[str, Any]:
    return AGENT.handle_turn(user_text=req.message, engine=ENGINE, bandit_method=req.bandit_method)

@app.post("/session/start")
async def session_start(req: SessionStartRequest) -> Dict[str, Any]:
    pre_m = RING_MANAGER.get_live_features()
    sel = ENGINE.select_intervention(method=req.bandit_method, blocked_arms=AGENT.blocked_arms)
    chosen = req.intervention_id or sel["intervention_id"]
    SESSION_STATE.update({"pre_metrics": pre_m, "intervention_id": chosen, "started_at": datetime.now(timezone.utc).isoformat()})
    return {"status": "session_started", "intervention_id": chosen, "pre_metrics": pre_m, "bandit": sel}

@app.post("/session/complete")
async def session_complete(req: SessionCompleteRequest) -> Dict[str, Any]:
    arm = req.intervention_id or SESSION_STATE.get("intervention_id") or "breathing_478_60s"
    pre_m = SESSION_STATE.get("pre_metrics") or RING_MANAGER.get_live_features()
    if req.simulate_shift:
        RING_MANAGER.simulate_intervention_shift(arm)
    post_m = RING_MANAGER.get_live_features()
    upd = ENGINE.update_beliefs(pre_metrics=pre_m, post_metrics=post_m, intervention_id=arm)
    summary = AGENT.summarize_loop_update(upd, ENGINE)
    return {"status": "session_completed", "update": upd, "agent_summary": summary}

@app.get("/state")
async def get_state() -> Dict[str, Any]:
    live_feats = RING_MANAGER.get_live_features()
    bandit = ENGINE.select_intervention(method="thompson", blocked_arms=AGENT.blocked_arms)
    return {
        "loop_iteration": ENGINE.iteration, "converged": ENGINE.is_converged,
        "convergence_threshold": ENGINE.convergence_threshold, "shannon_entropy_bits": ENGINE.shannon_entropy(ENGINE.beliefs),
        "posteriors": ENGINE.posteriors, "bandit": bandit, "live_metrics": live_feats,
        "latest_packet": RING_MANAGER.get_latest_packet(), "conversation_memory": AGENT.get_memory_list(),
    }

@app.get("/export/convergence")
async def export_convergence() -> Any:
    if os.path.isfile(DEFAULT_CONVERGENCE_LOG_PATH):
        return FileResponse(DEFAULT_CONVERGENCE_LOG_PATH, media_type="text/csv", filename="convergence_log.csv")
    return PlainTextResponse("logged_at_utc,iteration,cohort_id,action,converged\n", media_type="text/csv")

@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(await get_state())
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return

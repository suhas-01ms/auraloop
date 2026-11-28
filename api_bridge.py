"""
api_bridge.py — High-performance FastAPI server exposing REST + WebSocket endpoints.
Run with: uvicorn api_bridge:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations
import asyncio, math, os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator
from agent import ConversationalAgent
from bayes_engine import DEFAULT_CONVERGENCE_LOG_PATH, BayesianBiometricEngine
from stream_ingest import BiometricStreamIngestor

app = FastAPI(title="AuraLoop Biometric & Bayesian Engine API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

INGESTOR = BiometricStreamIngestor(auto_start=True)
ENGINE = BayesianBiometricEngine()
AGENT = ConversationalAgent()
ACTIVE_SESSION: Dict[str, Any] = {"pre_metrics": None, "intervention_id": "breathing_478_60s", "started_at": None}

class IngestPacketRequest(BaseModel):
    device_name: str = Field(default="mCube-Band", min_length=1, max_length=64)
    sampling_rate_hz: int = Field(default=1, ge=1, le=2000)
    ppg_raw: List[float] = Field(default_factory=list)
    rr_ms: List[float] = Field(default_factory=list)
    hr_bpm: float = Field(..., ge=30.0, le=220.0)
    spo2: int = Field(default=98, ge=50, le=100)

    @field_validator("hr_bpm")
    @classmethod
    def check_finite_hr(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("hr_bpm must be finite")
        return v

    @field_validator("rr_ms", "ppg_raw")
    @classmethod
    def check_finite_lists(cls, arr: List[float]) -> List[float]:
        for x in arr:
            if not math.isfinite(float(x)):
                raise ValueError("Array elements must be finite floats")
        return arr[:300]

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    bandit_method: str = Field(default="thompson")

class SessionStartRequest(BaseModel):
    intervention_id: Optional[str] = Field(default=None)
    bandit_method: str = Field(default="thompson")

class SessionCompleteRequest(BaseModel):
    intervention_id: Optional[str] = Field(default=None)
    simulate_physiological_shift: bool = Field(default=True)

@app.post("/ingest")
async def ingest_telemetry(payload: IngestPacketRequest) -> Dict[str, Any]:
    features = INGESTOR.ingest_packet(
        device_name=payload.device_name,
        sampling_rate_hz=payload.sampling_rate_hz,
        ppg_raw=payload.ppg_raw,
        rr_ms=payload.rr_ms,
        hr_bpm=payload.hr_bpm,
        spo2=payload.spo2,
    )
    return {"status": "200 OK", "features": features, "posteriors": ENGINE.posteriors}

@app.post("/chat")
async def chat_turn(req: ChatRequest) -> Dict[str, Any]:
    return AGENT.handle_turn(user_text=req.message, engine=ENGINE, bandit_method=req.bandit_method)

@app.post("/session/start")
async def start_session(req: SessionStartRequest) -> Dict[str, Any]:
    pre_snapshot = INGESTOR.get_latest_features()
    sel = ENGINE.select_intervention(method=req.bandit_method, blocked_arms=AGENT.blocked_arms)
    chosen_arm = req.intervention_id or sel["intervention_id"]
    ACTIVE_SESSION["pre_metrics"] = pre_snapshot
    ACTIVE_SESSION["intervention_id"] = chosen_arm
    ACTIVE_SESSION["started_at"] = datetime.now(timezone.utc).isoformat()
    return {"status": "session_started", "intervention_id": chosen_arm, "pre_metrics": pre_snapshot, "bandit": sel}

@app.post("/session/complete")
async def complete_session(req: SessionCompleteRequest) -> Dict[str, Any]:
    arm_id = req.intervention_id or ACTIVE_SESSION.get("intervention_id") or "breathing_478_60s"
    pre_m = ACTIVE_SESSION.get("pre_metrics") or INGESTOR.get_latest_features()
    if req.simulate_physiological_shift:
        INGESTOR.apply_intervention(arm_id)
        INGESTOR.advance_simulated_time(60.0)
    post_m = INGESTOR.get_latest_features()
    update_res = ENGINE.update_beliefs(pre_metrics=pre_m, post_metrics=post_m, intervention_id=arm_id)
    agent_summary = AGENT.summarize_loop_update(update_res, ENGINE)
    return {"status": "session_completed", "update": update_res, "agent_summary": agent_summary}

@app.get("/state")
async def get_unified_state() -> Dict[str, Any]:
    live_features = INGESTOR.get_latest_features()
    bandit_state = ENGINE.select_intervention(method="thompson", blocked_arms=AGENT.blocked_arms)
    return {
        "loop_iteration": ENGINE.iteration,
        "converged": ENGINE.is_converged,
        "convergence_threshold": ENGINE.convergence_threshold,
        "shannon_entropy_bits": ENGINE.shannon_entropy(ENGINE.beliefs),
        "posteriors": ENGINE.posteriors,
        "bandit": bandit_state,
        "live_metrics": live_features,
        "latest_packet": INGESTOR.get_latest_packet(),
        "conversation_memory": AGENT.get_memory_list(),
    }

@app.get("/export/convergence")
async def export_convergence_csv() -> Any:
    if os.path.isfile(DEFAULT_CONVERGENCE_LOG_PATH):
        return FileResponse(DEFAULT_CONVERGENCE_LOG_PATH, media_type="text/csv", filename="convergence_log.csv")
    return PlainTextResponse("logged_at_utc,iteration,cohort_id,action,converged\n", media_type="text/csv")

@app.websocket("/ws/telemetry")
async def websocket_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            state = await get_unified_state()
            await ws.send_json(state)
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return

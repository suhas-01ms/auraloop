from __future__ import annotations
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass
"""
api_bridge.py
FastAPI Server connecting mCube BLE/Android Bridge to Extractor, Bayes Engine, and LLM Agent.
"""

import asyncio
import math
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from agent import ConversationalAgent
from bayes_engine import DEFAULT_CONVERGENCE_LOG_PATH, BayesianBiometricEngine
from extractor import LOCKED_14_PARAMETER_KEYS
from stream_ingest import MultiProtocolStreamHub

app = FastAPI(title="AuraLoop 14-Parameter Closed-Loop API", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

STREAM_HUB = MultiProtocolStreamHub(tcp_port=8001, auto_start_daemons=True)
ENGINE = BayesianBiometricEngine()
AGENT = ConversationalAgent()


class Ingest14Request(BaseModel):
    device_name: str = Field(default="mCube-Band-01A", min_length=1, max_length=64)
    current_hr_bpm: float = Field(default=76.0)
    subjective_stress_rating: Optional[float] = Field(default=None, ge=1.0, le=10.0)
    subjective_relaxation_rating: Optional[float] = Field(default=None, ge=1.0, le=10.0)
    completed_duration_sec: Optional[float] = Field(default=None, ge=0.0, le=120.0)
    perceived_effectiveness_rating: Optional[float] = Field(default=None, ge=1.0, le=10.0)

    @field_validator("current_hr_bpm")
    @classmethod
    def validate_hr(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("current_hr_bpm must be finite")
        return float(min(max(v, 35.0), 210.0))


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    subjective_stress_rating: Optional[float] = Field(default=None, ge=1.0, le=10.0)
    subjective_relaxation_rating: Optional[float] = Field(default=None, ge=1.0, le=10.0)
    bandit_method: str = Field(default="thompson")


class SessionCompleteRequest(BaseModel):
    intervention_id: str = Field(default="paced_breathing_478_60s")
    subjective_stress_rating: float = Field(default=3.2, ge=1.0, le=10.0)
    subjective_relaxation_rating: float = Field(default=8.2, ge=1.0, le=10.0)
    adherence_pct: float = Field(default=98.0, ge=0.0, le=100.0)
    perceived_effectiveness_rating: float = Field(default=8.8, ge=1.0, le=10.0)


@app.post("/ingest")
async def ingest_endpoint(req: Ingest14Request) -> Dict[str, Any]:
    p14 = STREAM_HUB.ingest_packet(
        device_name=req.device_name,
        current_hr_bpm=req.current_hr_bpm,
        protocol="REST /ingest",
        subjective_stress_rating=req.subjective_stress_rating,
        subjective_relaxation_rating=req.subjective_relaxation_rating,
        completed_duration_sec=req.completed_duration_sec,
        perceived_effectiveness_rating=req.perceived_effectiveness_rating,
    )
    return {"status": "200 OK", "parameters_14": {k: p14[k] for k in LOCKED_14_PARAMETER_KEYS}, "posteriors": ENGINE.beliefs}


@app.post("/chat")
async def chat_endpoint(req: ChatRequest) -> Dict[str, Any]:
    p14 = STREAM_HUB.get_14_parameters()
    return AGENT.handle_turn(
        user_text=req.message,
        engine=ENGINE,
        subjective_stress_rating=req.subjective_stress_rating,
        subjective_relaxation_rating=req.subjective_relaxation_rating,
        hr_deviation_bpm=p14["hr_deviation_bpm"],
        hr_stability_pct=p14["hr_stability_pct"],
        bandit_method=req.bandit_method,
    )


@app.post("/session/start")
async def session_start() -> Dict[str, Any]:
    p14 = STREAM_HUB.get_14_parameters()
    STREAM_HUB.pre_session_hr = p14["current_hr_bpm"]
    sel = ENGINE.select_intervention(method="thompson", blocked_arms=AGENT.blocked_arms)
    return {"status": "session_started", "pre_session_hr": STREAM_HUB.pre_session_hr, "prescribed": sel}


@app.post("/session/complete")
async def session_complete(req: SessionCompleteRequest) -> Dict[str, Any]:
    p14 = STREAM_HUB.simulate_state_window(
        state="recovery",
        subjective_stress=req.subjective_stress_rating,
        subjective_relax=req.subjective_relaxation_rating,
        adherence_pct=req.adherence_pct,
        perceived_eff=req.perceived_effectiveness_rating,
    )
    upd = ENGINE.update_beliefs(params_14=p14, intervention_id=req.intervention_id)
    summary = AGENT.summarize_loop_update(upd, ENGINE)
    return {"status": "session_completed", "update": upd, "agent_summary": summary}


@app.get("/state")
async def get_state() -> Dict[str, Any]:
    p14 = STREAM_HUB.get_14_parameters()
    bandit = ENGINE.select_intervention(method="thompson", blocked_arms=AGENT.blocked_arms)
    return {
        "loop_iteration": ENGINE.iteration,
        "converged": ENGINE.is_converged,
        "shannon_entropy_bits": ENGINE.shannon_entropy(ENGINE.beliefs),
        "posteriors": ENGINE.beliefs,
        "bandit": bandit,
        "parameters_14": {k: p14[k] for k in LOCKED_14_PARAMETER_KEYS},
        "conversation_memory": AGENT.get_memory_list(),
    }


@app.get("/export/convergence")
async def export_convergence() -> Any:
    if os.path.isfile(DEFAULT_CONVERGENCE_LOG_PATH):
        return FileResponse(DEFAULT_CONVERGENCE_LOG_PATH, media_type="text/csv", filename="convergence_log.csv")
    return PlainTextResponse("logged_at_utc,iteration,intervention_id,converged\n", media_type="text/csv")


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            state = await get_state()
            await ws.send_json(state)
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
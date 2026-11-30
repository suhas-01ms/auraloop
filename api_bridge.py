"""
AuraLoop v2.2 — FastAPI REST + WebSocket Telemetry & Closed-Loop Bridge
Run with: uvicorn api_bridge:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from auraloop_core_v2 import (
    CONVERGENCE_CSV,
    BayesianBanditEngine,
    ClinicalConversationalAgent,
    EmpiricalBayesBaseline,
    extract_group_a_metrics,
)

BASE_DIR = Path(__file__).resolve().parent
LIVE_STATE_PATH = BASE_DIR / "data" / "live_band_state.json"
LIVE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AuraLoop v2.2 Closed-Loop Biometric API", version="2.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

BASELINE_CTRL = EmpiricalBayesBaseline(min_lock_samples=12)
ENGINE = BayesianBanditEngine()
AGENT = ClinicalConversationalAgent()
STATE_CACHE: Dict[str, Any] = {"stress": 7, "relax": 4, "pre_hr": 74.0}


class IngestRequest(BaseModel):
    device_name: str = Field(default="FireBoltt 039")
    mac_address: str = Field(default="F7:83:34:70:01:32")
    current_hr_bpm: float = Field(default=76.0, ge=35.0, le=210.0)


class ChatRequest(BaseModel):
    message: str
    subjective_stress_rating: int = Field(default=7, ge=1, le=10)
    subjective_relaxation_rating: int = Field(default=4, ge=1, le=10)


class SessionCompleteRequest(BaseModel):
    arm_id: str = Field(default="PHYSIOLOGICAL_SIGH")
    post_hr_bpm: Optional[float] = None
    adherence_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    perceived_effectiveness: int = Field(default=8, ge=1, le=10)


def _read_state() -> Dict[str, Any]:
    if LIVE_STATE_PATH.exists():
        try:
            return json.loads(LIVE_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"history": [], "connected": False, "timestamp": 0.0}


@app.post("/ingest")
async def ingest_packet(req: IngestRequest) -> Dict[str, Any]:
    now = time.time()
    cur = _read_state()
    hist = cur.get("history") if isinstance(cur.get("history"), list) else []
    hist.append({"t": round(now, 3), "hr": float(req.current_hr_bpm), "raw_hr": int(round(req.current_hr_bpm)), "valid": True})
    hist = hist[-240:]
    payload = {
        "device_name": req.device_name,
        "mac_address": req.mac_address,
        "mode": "ANDROID_BRIDGE",
        "connected": True,
        "reconnecting": False,
        "heartbeat_ts": now,
        "current_hr_bpm": float(req.current_hr_bpm),
        "raw_hr_bpm": int(round(req.current_hr_bpm)),
        "sqi_pct": 100.0,
        "source_char": "REST_INGEST",
        "packet_count": len(hist),
        "rejected_count": 0,
        "timestamp": now,
        "history": hist,
        "status_log": [f"[{time.strftime('%H:%M:%S')}] REST /ingest packet: {req.current_hr_bpm} BPM"],
    }
    LIVE_STATE_PATH.write_text(json.dumps(payload), encoding="utf-8")
    return {"status": "ok", "packet_count": len(hist), "posteriors": ENGINE.posteriors}


@app.get("/state")
async def get_state() -> Dict[str, Any]:
    raw = _read_state()
    stale = max(0.0, time.time() - float(raw.get("timestamp") or 0.0))
    metrics = extract_group_a_metrics(raw.get("history", []), BASELINE_CTRL, stale, bool(raw.get("connected")))
    return {
        "loop_iteration": ENGINE.loop_count,
        "converged": ENGINE.is_converged(),
        "shannon_entropy_bits": ENGINE.shannon_entropy(),
        "posteriors": ENGINE.posteriors,
        "recommended_arm": ENGINE.recommend_arm(),
        "metrics": metrics,
    }


@app.post("/chat")
async def chat_turn(req: ChatRequest) -> Dict[str, Any]:
    STATE_CACHE["stress"] = req.subjective_stress_rating
    STATE_CACHE["relax"] = req.subjective_relaxation_rating
    st_data = await get_state()
    metrics = st_data["metrics"]
    ENGINE.apply_subjective_prior(req.subjective_stress_rating, req.subjective_relaxation_rating, metrics["hr_deviation"])
    reply, intents = AGENT.respond(
        user_text=req.message,
        metrics=metrics,
        engine=ENGINE,
        recommended_arm=ENGINE.recommend_arm(),
        stress=req.subjective_stress_rating,
        relax=req.subjective_relaxation_rating,
    )
    return {"reply": reply, "intents": intents, "posteriors": ENGINE.posteriors, "recommended_arm": ENGINE.recommend_arm()}


@app.post("/session/complete")
async def complete_session(req: SessionCompleteRequest) -> Dict[str, Any]:
    st_data = await get_state()
    metrics = st_data["metrics"]
    pre_hr = float(STATE_CACHE.get("pre_hr") or metrics["baseline_hr"])
    post_hr = float(req.post_hr_bpm or metrics["current_hr"] or (pre_hr - 4.2))
    rec = ENGINE.update_after_session(
        arm_id=req.arm_id,
        pre_hr=pre_hr,
        post_hr=post_hr,
        hr_deviation=metrics["hr_deviation"],
        hr_recovery_trend=metrics["hr_recovery_trend"],
        adherence_pct=req.adherence_pct,
        response_magnitude=round(pre_hr - post_hr, 2),
        response_latency_sec=18.0,
        stress_1_10=int(STATE_CACHE["stress"]),
        relax_1_10=int(STATE_CACHE["relax"]),
        perceived_effectiveness=req.perceived_effectiveness,
        sqi_pct=metrics["signal_quality"],
        baseline_quality_pct=metrics["baseline_quality"],
    )
    return {"status": "completed", "loop": rec.loop_idx, "posteriors": rec.posteriors, "converged": rec.converged}


@app.get("/export/convergence")
async def export_convergence() -> Any:
    if CONVERGENCE_CSV.exists():
        return FileResponse(CONVERGENCE_CSV, media_type="text/csv", filename="convergence_log.csv")
    return PlainTextResponse("timestamp,loop,arm_id,pre_hr_bpm,post_hr_bpm\n", media_type="text/csv")


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(await get_state())
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return

"""HTTP API over the event store, the safety agent and the pipeline (integration entry point).

    uvicorn factory_safety.app.api:app --port 8000

``create_app(cfg, store, agent)`` builds the app; anything not injected is built from
Settings on first use, so importing this module touches no database, network or model.

Endpoints (all JSON unless noted):

    GET  /health
    GET  /alerts?start&end&type&limit     newest first; default the newest 100
    GET  /alerts/{id}
    GET  /alerts/{id}/snapshot            image file; 404 if the alert or file is missing
    GET  /attendance?day=YYYY-MM-DD       default today
    GET  /sensors/latest
    POST /agent/ask      {question, history?}   -> AgentAnswer
    POST /pipeline/run   {source?, max_frames?} -> RunSummary

``/pipeline/run`` is synchronous: the request blocks until the video run finishes (one
worker thread busy for the whole run). Fine for a demo; keep ``max_frames`` small.
"""

from __future__ import annotations

import threading
from datetime import date, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from factory_safety.core import registry
from factory_safety.core.config import Settings, get_settings
from factory_safety.core.interfaces import EventStore
from factory_safety.core.schemas import AlertType, AttendanceRecord, SafetyAlert, SensorReading
from factory_safety.llm.agent import AgentAnswer, SafetyAgent
from factory_safety.pipeline import runner
from factory_safety.pipeline.runner import RunSummary


class AskRequest(BaseModel):
    question: str
    history: list[dict] | None = None


class RunRequest(BaseModel):
    source: str | None = None
    max_frames: int | None = None


def create_app(
    cfg: Settings | None = None,
    store: EventStore | None = None,
    agent: SafetyAgent | None = None,
) -> FastAPI:
    app = FastAPI(title="Factory Safety Agent API")
    lock = threading.Lock()
    parts: dict = {"cfg": cfg, "store": store, "agent": agent}

    def get_cfg() -> Settings:
        with lock:
            if parts["cfg"] is None:
                parts["cfg"] = get_settings()
            return parts["cfg"]

    def get_store() -> EventStore:
        c = get_cfg()
        with lock:
            if parts["store"] is None:
                parts["store"] = registry.build_store(c)
            return parts["store"]

    def get_agent() -> SafetyAgent:
        c, s = get_cfg(), get_store()
        with lock:
            if parts["agent"] is None:
                parts["agent"] = registry.build_agent(c, store=s)
            return parts["agent"]

    def find_alert(alert_id: str) -> SafetyAlert:
        alert = get_store().get_alert(alert_id)
        if alert is None:
            raise HTTPException(404, f"alert {alert_id} not found")
        return alert

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/alerts", response_model=list[SafetyAlert])
    def alerts(
        start: datetime | None = None,
        end: datetime | None = None,
        type: AlertType | None = None,
        limit: int = 100,
    ):
        if start is None and end is None and type is None:
            return get_store().list_alerts(limit=limit)
        found = get_store().query_alerts(start or datetime.min, end or datetime.max, type)
        return found[::-1][:limit]  # newest first, like list_alerts

    @app.get("/alerts/{alert_id}", response_model=SafetyAlert)
    def alert(alert_id: str):
        return find_alert(alert_id)

    @app.get("/alerts/{alert_id}/snapshot")
    def snapshot(alert_id: str):
        path = find_alert(alert_id).snapshot_path
        if not path or not Path(path).is_file():
            raise HTTPException(404, f"alert {alert_id} has no snapshot file")
        return FileResponse(path)

    @app.get("/attendance", response_model=list[AttendanceRecord])
    def attendance(day: date | None = None):
        return get_store().query_attendance(day or date.today())

    @app.get("/sensors/latest", response_model=list[SensorReading])
    def sensors_latest():
        return get_store().latest_readings()

    @app.post("/agent/ask", response_model=AgentAnswer)
    def agent_ask(req: AskRequest):
        return get_agent().ask(req.question, history=req.history)

    @app.post("/pipeline/run", response_model=RunSummary)
    def pipeline_run(req: RunRequest):
        # Blocking by design (see module docstring). runner.run opens its own store.
        return runner.run(get_cfg(), req.source, max_frames=req.max_frames)

    return app


app = create_app()

__all__ = ["AskRequest", "RunRequest", "app", "create_app"]

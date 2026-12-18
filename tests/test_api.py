from datetime import date, datetime

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from factory_safety.app.api import create_app
from factory_safety.core.config import Settings
from factory_safety.core.schemas import (
    AlertType,
    AttendanceRecord,
    ReviewStatus,
    SafetyAlert,
    SensorReading,
)
from factory_safety.llm.agent import SafetyAgent
from factory_safety.llm.client import FakeLLMClient
from factory_safety.llm.rag import BM25RuleRetriever
from factory_safety.pipeline import runner
from factory_safety.pipeline.runner import RunSummary
from factory_safety.store.sqlite_store import SqliteEventStore

NOW = datetime(2026, 12, 18, 16, 30)


def _alert(id, type, ts, snapshot=None):
    return SafetyAlert(id=id, type=type, camera_id="cam0", ts=ts, track_id=1, bbox=None,
                       snapshot_path=snapshot, review_status=ReviewStatus.CONFIRMED, review_note="ok")


@pytest.fixture
def store(tmp_path):
    s = SqliteEventStore(":memory:")
    snap = tmp_path / "a1.jpg"
    cv2.imwrite(str(snap), np.zeros((8, 8, 3), np.uint8))
    s.add_alert(_alert("a1", AlertType.NO_HELMET, datetime(2026, 12, 18, 9), str(snap)))
    s.add_alert(_alert("a2", AlertType.ZONE_INTRUSION, datetime(2026, 12, 18, 14), str(tmp_path / "gone.jpg")))
    s.add_alert(_alert("a3", AlertType.NO_HELMET, datetime(2026, 12, 17, 15)))
    s.add_attendance(AttendanceRecord(id="r1", employee_id="E1", name="张三", ts=datetime(2026, 12, 18, 9, 5),
                                      camera_id="gate", similarity=0.8, is_late=True))
    s.add_reading(SensorReading(sensor_id="gas1", metric="co", value=12, unit="ppm", ts=datetime(2026, 12, 18, 16)))
    return s


@pytest.fixture
def fake():
    return FakeLLMClient([
        FakeLLMClient.tool_call("count_alerts", {"start": "2026-12-18", "end": "2026-12-19"}),
        FakeLLMClient.text("今天有 2 次报警。"),
    ])


@pytest.fixture
def client(store, fake):
    agent = SafetyAgent(fake, store, BM25RuleRetriever(), now=lambda: NOW)
    cfg = Settings(_env_file=None, vlm_enabled=False)
    return TestClient(create_app(cfg, store=store, agent=agent))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_alerts_default_newest_first(client):
    assert [a["id"] for a in client.get("/alerts").json()] == ["a2", "a1", "a3"]
    assert [a["id"] for a in client.get("/alerts", params={"limit": 1}).json()] == ["a2"]


def test_alerts_range_and_type(client):
    day = {"start": "2026-12-18T00:00:00", "end": "2026-12-19T00:00:00"}
    assert [a["id"] for a in client.get("/alerts", params=day).json()] == ["a2", "a1"]
    got = client.get("/alerts", params={**day, "type": "no_helmet"}).json()
    assert [a["id"] for a in got] == ["a1"]
    assert [a["id"] for a in client.get("/alerts", params={"type": "no_helmet"}).json()] == ["a1", "a3"]
    assert client.get("/alerts", params={"type": "bogus"}).status_code == 422


def test_alert_by_id(client):
    assert client.get("/alerts/a1").json()["type"] == "no_helmet"
    assert client.get("/alerts/nope").status_code == 404


def test_snapshot(client):
    r = client.get("/alerts/a1/snapshot")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert client.get("/alerts/a2/snapshot").status_code == 404  # file missing
    assert client.get("/alerts/a3/snapshot").status_code == 404  # no snapshot path
    assert client.get("/alerts/nope/snapshot").status_code == 404


def test_attendance(client):
    assert [r["name"] for r in client.get("/attendance", params={"day": "2026-12-18"}).json()] == ["张三"]
    assert client.get("/attendance", params={"day": "2026-12-17"}).json() == []


def test_attendance_defaults_to_today(client, store):
    today = datetime.combine(date.today(), datetime.min.time()).replace(hour=8)
    store.add_attendance(AttendanceRecord(id="r2", employee_id="E2", name="李四", ts=today,
                                          camera_id="gate", similarity=0.9, is_late=False))
    assert "李四" in [r["name"] for r in client.get("/attendance").json()]


def test_sensors_latest(client):
    assert client.get("/sensors/latest").json()[0]["value"] == 12


def test_agent_ask(client, fake):
    r = client.post("/agent/ask", json={"question": "今天有几次报警"}).json()
    assert r["answer"] == "今天有 2 次报警。"
    assert r["tool_calls"][0]["name"] == "count_alerts"
    assert '"count": 2' in r["tool_calls"][0]["result"]
    assert r["messages"][0] == {"role": "user", "content": "今天有几次报警"}


def test_agent_ask_with_history(client, fake):
    history = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]
    client.post("/agent/ask", json={"question": "今天有几次报警", "history": history})
    sent = fake.calls[0][0]
    assert [m["content"] for m in sent[1:]] == ["你好", "你好！", "今天有几次报警"]


def test_pipeline_run(client, monkeypatch):
    seen = {}

    def fake_run(cfg, source=None, *, max_frames=None, output_video=None):
        seen.update(source=source, max_frames=max_frames)
        return RunSummary(frames=3, duration_s=0.1, fps=30.0, alerts={"no_helmet": 1}, reviews={"skipped": 1},
                          attendance=0, readings=0, output_video=None, detector_fallback=False)

    monkeypatch.setattr(runner, "run", fake_run)
    r = client.post("/pipeline/run", json={"source": "x.mp4", "max_frames": 3})
    assert r.status_code == 200 and r.json()["frames"] == 3
    assert seen == {"source": "x.mp4", "max_frames": 3}


def test_import_builds_nothing():
    import factory_safety.app.api as api

    assert api.app is not None  # module-level app exists; parts are built lazily on first request

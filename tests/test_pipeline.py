import json
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from factory_safety.core import registry
from factory_safety.core.config import Settings
from factory_safety.core.schemas import AlertType, BBox, Detection, FramePacket, ReviewStatus, SensorReading
from factory_safety.llm.client import FakeLLMClient
from factory_safety.llm.vlm_reviewer import LlmVlmReviewer, NoopReviewer
from factory_safety.pipeline.runner import ENV_REVIEW_NOTE, Pipeline, RunSummary, run
from factory_safety.rules.safety_rules import SafetyRuleEngine
from factory_safety.store.sqlite_store import SqliteEventStore

ZONE = [(0, 100), (100, 100), (100, 200), (0, 200)]
T0 = datetime(2026, 12, 18, 10, 0, 0)
FPS = 5


def det(cls, x1, y1, x2, y2, conf=0.9):
    return Detection(bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2), cls=cls, conf=conf)


class ScriptedDetector:
    """Every frame: a Person standing in the zone, and a second Person with a no_helmet head box."""

    def detect(self, image):
        return [
            det("Person", 20, 60, 80, 150),  # foot (50,150) inside ZONE
            det("Person", 200, 20, 260, 150),  # outside zone
            det("no_helmet", 215, 20, 245, 45),
        ]


class IndexTracker:
    """Track id = position in the detection list (stable for the scripted detector)."""

    def update(self, dets):
        return [d.model_copy(update={"track_id": i + 1}) for i, d in enumerate(dets)]


class FixedSensors:
    def read(self):
        return [
            SensorReading(sensor_id="env-01", metric="co", value=40.0, unit="ppm", ts=T0),
            SensorReading(sensor_id="env-01", metric="dust", value=2.0, unit="mg/m3", ts=T0),
        ]


class BrokenFace:
    def identify(self, image):
        raise RuntimeError("model download failed")


def frames(n):
    for i in range(n):
        yield FramePacket(camera_id="cam0", frame_idx=i, ts=T0 + timedelta(seconds=i / FPS)), np.zeros(
            (240, 320, 3), np.uint8
        )


def make_pipeline(tmp_path, reviewer, **kw):
    store = SqliteEventStore(":memory:")
    pipe = Pipeline(
        ScriptedDetector(),
        IndexTracker(),
        SafetyRuleEngine(ZONE, min_seconds=1.0, cooldown_seconds=30),
        store,
        reviewer,
        snapshot_dir=tmp_path / "snaps",
        zone=ZONE,
        **kw,
    )
    return pipe, store


def test_alerts_snapshotted_stored_and_reviewed(tmp_path):
    fake = FakeLLMClient([FakeLLMClient.text('{"verdict": "confirmed", "description": "确认违规"}')] * 2)
    written = []
    pipe, store = make_pipeline(tmp_path, LlmVlmReviewer(fake), sink=written.append)

    out = [a for pkt, img in frames(3 * FPS) for a in pipe.process(pkt, img)]

    assert {a.type for a in out} == {AlertType.ZONE_INTRUSION, AlertType.NO_HELMET}
    assert len(out) == 2 and len(fake.calls) == 2  # cooldown: one alert per (track, type)
    assert len(written) == 3 * FPS
    stored = store.query_alerts(T0, T0 + timedelta(minutes=1))
    assert {a.id for a in stored} == {a.id for a in out}
    for a in stored:
        assert a.review_status == ReviewStatus.CONFIRMED and a.review_note == "确认违规"
        assert a.snapshot_path.endswith(f"{T0.date().isoformat()}/{a.id}.jpg")
        assert cv2.imread(a.snapshot_path).shape == (240, 320, 3)
    assert pipe.alert_counts == {"zone_intrusion": 1, "no_helmet": 1}
    assert pipe.review_counts == {"confirmed": 2}


def test_env_readings_once_per_second_and_env_alert_not_reviewed(tmp_path):
    reviewer = NoopReviewer()
    pipe, store = make_pipeline(tmp_path, reviewer, sensors=FixedSensors(), face=BrokenFace(),
                                attendance=object())
    out = [a for pkt, img in frames(2 * FPS + 1) for a in pipe.process(pkt, img)]  # t = 0..2s

    assert pipe.readings_count == 3 * 2  # sampled at t=0,1,2
    assert len(store.latest_readings()) == 2
    env = [a for a in out if a.type == AlertType.ENV_THRESHOLD]
    assert len(env) == 1  # EnvMonitor cooldown
    got = store.get_alert(env[0].id)
    assert got.review_status == ReviewStatus.SKIPPED and got.review_note == ENV_REVIEW_NOTE
    assert got.snapshot_path is None
    assert pipe.face is None  # broken face part dropped, safety chain kept running
    assert pipe.alert_counts["zone_intrusion"] == 1


def test_run_end_to_end(tmp_path, monkeypatch):
    video = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (320, 240))
    for _ in range(3 * FPS):
        w.write(np.zeros((240, 320, 3), np.uint8))
    w.release()
    monkeypatch.setattr(registry, "build_detector", lambda cfg: ScriptedDetector())
    cfg = Settings(
        _env_file=None,
        vlm_enabled=False,
        danger_zone=ZONE,
        alert_min_seconds=1.0,
        db_path=str(tmp_path / "db.sqlite"),
        snapshot_dir=str(tmp_path / "snaps"),
        face_db_dir=str(tmp_path / "faces"),
    )
    out = tmp_path / "out.mp4"

    summary = run(cfg, str(video), max_frames=2 * FPS + 2, output_video=str(out))

    assert isinstance(summary, RunSummary)
    assert summary.frames == 2 * FPS + 2
    assert summary.alerts.get("zone_intrusion") == 1
    assert summary.reviews.get("skipped", 0) >= 1 and summary.readings > 0
    assert summary.output_video == str(out) and out.stat().st_size > 0
    assert summary.detector_fallback is False
    json.loads(summary.model_dump_json())
    store = SqliteEventStore(cfg.db_path)
    alerts = store.list_alerts()
    zone = [a for a in alerts if a.type == AlertType.ZONE_INTRUSION]
    assert zone and all(a.snapshot_path and cv2.imread(a.snapshot_path) is not None for a in zone)

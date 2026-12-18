import subprocess
import sys
from pathlib import Path
from datetime import datetime, time, timezone

import pytest

from factory_safety.core.config import Settings, get_settings
from factory_safety.core.schemas import (
    AlertType,
    AttendanceRecord,
    BBox,
    Detection,
    FramePacket,
    ReviewStatus,
    SafetyAlert,
    SensorReading,
    new_id,
)

TS = datetime(2026, 12, 18, 9, 5, tzinfo=timezone.utc)


def roundtrip(model):
    return type(model).model_validate_json(model.model_dump_json())


def test_new_id_unique_hex():
    a, b = new_id(), new_id()
    assert a != b and len(a) == 32
    int(a, 16)


def test_safety_alert_roundtrip_and_defaults():
    alert = SafetyAlert(
        id=new_id(),
        type=AlertType.NO_HELMET,
        camera_id="cam0",
        ts=TS,
        track_id=3,
        bbox=BBox(x1=1, y1=2, x2=3, y2=4),
        snapshot_path="outputs/snapshots/x.jpg",
        extra={"conf": 0.9},
    )
    assert alert.review_status is ReviewStatus.PENDING
    assert alert.review_note is None
    back = roundtrip(alert)
    assert back == alert
    assert back.type is AlertType.NO_HELMET
    assert '"no_helmet"' in alert.model_dump_json()


def test_alert_extra_not_shared():
    kw = dict(type=AlertType.ZONE_INTRUSION, camera_id="c", ts=TS, track_id=None, bbox=None, snapshot_path=None)
    a, b = SafetyAlert(id="a", **kw), SafetyAlert(id="b", **kw)
    a.extra["k"] = 1
    assert b.extra == {}


@pytest.mark.parametrize(
    "model",
    [
        Detection(bbox=BBox(x1=0, y1=0, x2=10, y2=10), cls="Person", conf=0.8),
        FramePacket(camera_id="cam0", frame_idx=12, ts=TS),
        AttendanceRecord(
            id=new_id(), employee_id="e1", name="张三", ts=TS, camera_id="gate", similarity=0.61, is_late=True
        ),
        SensorReading(sensor_id="s1", metric="temperature", value=31.5, unit="C", ts=TS),
    ],
)
def test_models_roundtrip(model):
    assert roundtrip(model) == model


def test_enums_are_str():
    assert AlertType("env_threshold") is AlertType.ENV_THRESHOLD
    assert ReviewStatus.SKIPPED == "skipped"


def test_settings_defaults_without_keys(monkeypatch):
    for k in ("LLM_API_KEY", "VLM_API_KEY", "DANGER_ZONE", "WORK_START_TIME", "VLM_ENABLED"):
        monkeypatch.delenv(k, raising=False)
    s = Settings(_env_file=None)
    assert s.llm_api_key == "" and s.vlm_api_key == ""
    assert s.danger_zone == [(100, 400), (600, 400), (600, 700), (100, 700)]
    assert s.work_start_time == time(9, 0)
    assert s.vlm_enabled is True


def test_settings_overrides():
    s = Settings(
        _env_file=None,
        danger_zone="[[0,0],[10,0],[10,10]]",
        work_start_time="08:30",
        vlm_enabled="false",
    )
    assert s.danger_zone == [(0, 0), (10, 0), (10, 10)]
    assert s.work_start_time == time(8, 30)
    assert s.vlm_enabled is False


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("DANGER_ZONE", "[[1,2],[3,4],[5,6]]")
    monkeypatch.setenv("WORK_START_TIME", "07:45")
    monkeypatch.setenv("VLM_ENABLED", "false")
    monkeypatch.setenv("DETECTOR_CONF", "0.5")
    monkeypatch.setenv("LLM_API_KEY", "")
    s = Settings(_env_file=None)
    assert s.danger_zone == [(1, 2), (3, 4), (5, 6)]
    assert s.work_start_time == time(7, 45)
    assert s.vlm_enabled is False
    assert s.detector_conf == 0.5
    assert s.llm_api_key == ""


def test_settings_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("ALERT_MIN_SECONDS=2\nVLM_API_KEY=\nWORK_START_TIME=10:00\n")
    s = Settings(_env_file=str(env))
    assert s.alert_min_seconds == 2.0
    assert s.work_start_time == time(10, 0)


def test_get_settings_cached():
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()


def test_light_imports_no_heavy_deps():
    code = (
        "import sys\n"
        "import factory_safety.core.interfaces, factory_safety.core.registry\n"
        "heavy = {'torch', 'ultralytics', 'cv2', 'openai', 'insightface', 'supervision'}\n"
        "bad = heavy & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[1])


def test_registry_exports():
    from factory_safety.core import registry

    for name in (
        "build_detector",
        "build_tracker",
        "build_rule_engine",
        "build_store",
        "build_llm_client",
        "build_vlm_reviewer",
        "build_face_recognizer",
        "build_video_source",
        "build_sensor_source",
        "build_retriever",
    ):
        assert callable(getattr(registry, name))


def test_protocols_runtime_checkable():
    from factory_safety.core.interfaces import RuleRetriever, SensorSource

    class R:
        def search(self, query, k=3):
            return []

    class S:
        def read(self):
            return []

    assert isinstance(R(), RuleRetriever)
    assert isinstance(S(), SensorSource)
    assert not isinstance(S(), RuleRetriever)

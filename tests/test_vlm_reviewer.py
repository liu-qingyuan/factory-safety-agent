from datetime import datetime, timezone

import numpy as np
import pytest

from factory_safety.core.interfaces import VlmReviewer
from factory_safety.core.schemas import AlertType, BBox, ReviewStatus, SafetyAlert, new_id
from factory_safety.llm.client import FakeLLMClient
from factory_safety.llm.vlm_reviewer import LlmVlmReviewer, NoopReviewer, parse_verdict

TS = datetime(2026, 12, 18, 14, 30, tzinfo=timezone.utc)


@pytest.fixture
def snapshot(tmp_path):
    cv2 = pytest.importorskip("cv2")
    p = tmp_path / "snap.jpg"
    cv2.imwrite(str(p), np.zeros((40, 60, 3), dtype=np.uint8))
    return str(p)


def make_alert(type=AlertType.NO_HELMET, snapshot_path=None, **kw):
    return SafetyAlert(
        id=new_id(),
        type=type,
        camera_id="cam0",
        ts=TS,
        track_id=3,
        bbox=BBox(x1=10, y1=20, x2=50, y2=120),
        snapshot_path=snapshot_path,
        **kw,
    )


def test_noop_reviewer():
    r = NoopReviewer()
    assert isinstance(r, VlmReviewer)
    assert r.review(make_alert(), "x.jpg") == (ReviewStatus.SKIPPED, "VLM review disabled")


def test_confirmed_json_and_message_shape(snapshot):
    fake = FakeLLMClient([FakeLLMClient.text('{"verdict": "confirmed", "description": "一名工人未戴安全帽"}')])
    reviewer = LlmVlmReviewer(fake)
    assert isinstance(reviewer, VlmReviewer)
    status, note = reviewer.review(make_alert(), snapshot)
    assert status == ReviewStatus.CONFIRMED and note == "一名工人未戴安全帽"

    messages, tools = fake.calls[0]
    assert tools is None
    user = messages[-1]
    assert user["role"] == "user" and isinstance(user["content"], list)
    text = next(c for c in user["content"] if c["type"] == "text")["text"]
    img = next(c for c in user["content"] if c["type"] == "image_url")["image_url"]
    assert "安全帽" in text and "verdict" in text
    assert img["url"].startswith("data:image/jpeg;base64,") and img["detail"] == "low"


@pytest.mark.parametrize(
    "type,keyword",
    [
        (AlertType.NO_HELMET, "安全帽"),
        (AlertType.NO_VEST, "反光"),
        (AlertType.ZONE_INTRUSION, "危险区域"),
        (AlertType.ENV_THRESHOLD, "环境"),
    ],
)
def test_prompt_per_alert_type(snapshot, type, keyword):
    fake = FakeLLMClient([FakeLLMClient.text('{"verdict":"rejected","description":"误报"}')])
    status, _ = LlmVlmReviewer(fake).review(make_alert(type=type), snapshot)
    assert status == ReviewStatus.REJECTED
    text = fake.calls[0][0][-1]["content"][0]["text"]
    assert keyword in text


def test_fenced_json_with_extra_text(snapshot):
    reply = '好的，复核结果如下：\n```json\n{"verdict": "Rejected", "description": "人员已佩戴安全帽"}\n```\n以上。'
    status, note = LlmVlmReviewer(FakeLLMClient([FakeLLMClient.text(reply)])).review(make_alert(), snapshot)
    assert (status, note) == (ReviewStatus.REJECTED, "人员已佩戴安全帽")


@pytest.mark.parametrize("reply", ["我无法判断", '{"verdict": "maybe"}', "{not json}", ""])
def test_garbage_reply_is_skipped(snapshot, reply):
    status, note = LlmVlmReviewer(FakeLLMClient([FakeLLMClient.text(reply)])).review(make_alert(), snapshot)
    assert status == ReviewStatus.SKIPPED and "unparseable" in note


def test_client_exception_is_skipped(snapshot):
    def boom(messages, tools):
        raise ConnectionError("network down")

    status, note = LlmVlmReviewer(FakeLLMClient([boom])).review(make_alert(), snapshot)
    assert status == ReviewStatus.SKIPPED and "network down" in note


def test_missing_image_skipped_without_calling_llm(tmp_path):
    fake = FakeLLMClient([])
    status, _ = LlmVlmReviewer(fake).review(make_alert(), str(tmp_path / "missing.jpg"))
    assert status == ReviewStatus.SKIPPED and fake.calls == []
    assert LlmVlmReviewer(fake).review(make_alert(), "")[0] == ReviewStatus.SKIPPED


def test_parse_verdict_none():
    assert parse_verdict(None) is None


import base64
import json
from types import SimpleNamespace

import pytest

from factory_safety.core.interfaces import LLMClient
from factory_safety.llm.client import (
    FakeLLMClient,
    OpenAICompatClient,
    image_to_data_url,
    normalize_message,
)


def _sdk_response(content=None, tool_calls=None):
    msg = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _sdk_tool_call(id, name, arguments):
    return SimpleNamespace(id=id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def test_fake_client_replays_script_and_records_calls():
    fake = FakeLLMClient(
        [
            FakeLLMClient.tool_call("count_alerts", {"type": "no_helmet"}, id="c1"),
            lambda messages, tools: FakeLLMClient.text(f"seen {len(messages)}"),
        ]
    )
    assert isinstance(fake, LLMClient)
    tools = [{"type": "function", "function": {"name": "count_alerts", "parameters": {}}}]
    r1 = fake.chat([{"role": "user", "content": "hi"}], tools)
    assert r1["tool_calls"][0]["id"] == "c1"
    assert r1["tool_calls"][0]["function"]["name"] == "count_alerts"
    assert json.loads(r1["tool_calls"][0]["function"]["arguments"]) == {"type": "no_helmet"}
    r2 = fake.chat([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert r2 == {"role": "assistant", "content": "seen 2"}
    assert len(fake.calls) == 2 and fake.calls[0][1] is tools and fake.calls[1][1] is None


def test_fake_client_exhausted_raises_clear_error():
    fake = FakeLLMClient([FakeLLMClient.text("only one")])
    fake.chat([])
    with pytest.raises(RuntimeError, match="exhausted"):
        fake.chat([])


def test_tool_call_helper_generates_id_and_keeps_chinese():
    m = FakeLLMClient.tool_call("search_safety_rules", {"query": "安全帽"})
    tc = m["tool_calls"][0]
    assert tc["id"] and tc["type"] == "function"
    assert "安全帽" in tc["function"]["arguments"]


def test_normalize_message_without_tool_calls_omits_key():
    assert normalize_message(SimpleNamespace(content="你好", tool_calls=None)) == {
        "role": "assistant",
        "content": "你好",
    }


def test_openai_client_normalizes_sdk_response(monkeypatch):
    client = OpenAICompatClient(base_url="http://localhost:9/v1", api_key="", model="m")
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return _sdk_response(tool_calls=[_sdk_tool_call("call_1", "query_attendance", '{"day": "2026-12-18"}')])

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    tools = [{"type": "function", "function": {"name": "query_attendance", "parameters": {}}}]
    out = client.chat([{"role": "user", "content": "今天谁迟到了"}], tools=tools)
    assert out == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "query_attendance", "arguments": '{"day": "2026-12-18"}'},
            }
        ],
    }
    assert captured["model"] == "m" and captured["tools"] is tools
    assert captured["temperature"] == 0.2


def test_openai_client_omits_tools_when_none(monkeypatch):
    client = OpenAICompatClient(base_url="http://localhost:9/v1", api_key="k", model="m")
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return _sdk_response(content="ok")

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    assert client.chat([{"role": "user", "content": "x"}]) == {"role": "assistant", "content": "ok"}
    assert "tools" not in captured


def test_openai_client_retries_transient_errors(monkeypatch):
    import httpx
    import openai

    monkeypatch.setattr("factory_safety.llm.client.time.sleep", lambda s: None)
    client = OpenAICompatClient(base_url="http://localhost:9/v1", api_key="k", model="m")
    attempts = []

    def create(**kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://localhost:9"))
        return _sdk_response(content="ok")

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    assert client.chat([])["content"] == "ok"
    assert len(attempts) == 3


def test_openai_client_does_not_retry_client_errors(monkeypatch):
    client = OpenAICompatClient(base_url="http://localhost:9/v1", api_key="k", model="m")
    attempts = []

    def create(**kwargs):
        attempts.append(1)
        raise ValueError("bad request")

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    with pytest.raises(ValueError):
        client.chat([])
    assert len(attempts) == 1


def test_image_to_data_url_jpeg_and_downscale(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    p = tmp_path / "big.png"
    cv2.imwrite(str(p), np.full((300, 600, 3), 128, dtype=np.uint8))
    url = image_to_data_url(p, max_side=100)
    assert url.startswith("data:image/jpeg;base64,")
    img = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (50, 100)


def test_image_to_data_url_falls_back_to_raw_bytes(tmp_path):
    p = tmp_path / "not_really.gif"
    p.write_bytes(b"GIF89a-not-decodable")
    url = image_to_data_url(p)
    assert url.startswith("data:image/gif;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"GIF89a-not-decodable"

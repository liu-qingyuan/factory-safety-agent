"""LLM clients (OpenAI-compatible chat) and helpers.

``OpenAICompatClient`` talks to any OpenAI-compatible endpoint (DeepSeek by default).
``FakeLLMClient`` replays a script of assistant messages for tests.
Both return the assistant message as a plain dict:

    {"role": "assistant", "content": str | None,
     "tool_calls": [{"id", "type": "function", "function": {"name", "arguments": <json str>}}]}

``tool_calls`` is omitted when the model made none.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from factory_safety.core.schemas import new_id

log = logging.getLogger(__name__)

_PLACEHOLDER_KEY = "sk-placeholder"  # a network proxy may inject the real key


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def normalize_message(msg: Any) -> dict:
    """Convert an SDK ChatCompletionMessage (or dict) into the plain-dict contract."""
    out: dict[str, Any] = {"role": "assistant", "content": _get(msg, "content")}
    calls = []
    for tc in _get(msg, "tool_calls") or []:
        fn = _get(tc, "function")
        args = _get(fn, "arguments")
        if args is None:
            args = "{}"
        elif not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append(
            {
                "id": _get(tc, "id") or f"call_{new_id()[:12]}",
                "type": "function",
                "function": {"name": _get(fn, "name"), "arguments": args},
            }
        )
    if calls:
        out["tool_calls"] = calls
    return out


class OpenAICompatClient:
    """LLMClient over the ``openai`` SDK against any OpenAI-compatible base_url."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        temperature: float = 0.2,
        max_retries: int = 2,
    ) -> None:
        import openai

        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._openai = openai
        # SDK retries disabled; we retry ourselves so the policy is explicit.
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key or _PLACEHOLDER_KEY,
            timeout=timeout,
            max_retries=0,
        )

    def _transient(self, exc: Exception) -> bool:
        o = self._openai
        if isinstance(exc, (o.APITimeoutError, o.APIConnectionError, o.RateLimitError)):
            return True
        return isinstance(exc, o.APIStatusError) and exc.status_code >= 500

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
        attempt = 0
        while True:
            try:
                resp = self._client.chat.completions.create(**kwargs)
                return normalize_message(resp.choices[0].message)
            except Exception as exc:
                if attempt >= self.max_retries or not self._transient(exc):
                    raise
                attempt += 1
                delay = 0.5 * 2 ** (attempt - 1)
                log.warning("LLM call failed (%s), retry %d in %.1fs", exc, attempt, delay)
                time.sleep(delay)


ScriptItem = dict | Callable[[list[dict], list[dict] | None], dict]


class FakeLLMClient:
    """Scripted LLMClient for tests. Each script item is an assistant message dict
    or a callable(messages, tools) -> dict. Calls are recorded in ``calls``."""

    def __init__(self, script: list[ScriptItem]) -> None:
        self.script = list(script)
        self.calls: list[tuple[list[dict], list[dict] | None]] = []

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        idx = len(self.calls)
        self.calls.append((messages, tools))
        if idx >= len(self.script):
            raise RuntimeError(
                f"FakeLLMClient script exhausted: call #{idx + 1} but only "
                f"{len(self.script)} scripted response(s)"
            )
        item = self.script[idx]
        msg = item(messages, tools) if callable(item) else item
        return normalize_message(msg)

    @staticmethod
    def tool_call(name: str, args: dict, id: str | None = None) -> dict:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": id or f"call_{new_id()[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        }

    @staticmethod
    def text(content: str) -> dict:
        return {"role": "assistant", "content": content}


def image_to_data_url(path: str | Path, max_side: int = 1024) -> str:
    """Encode an image file as a data URL (JPEG, downscaled to max_side) for vision models."""
    path = Path(path)
    try:
        import cv2
    except ImportError:  # pragma: no cover - cv2 is a project dependency
        cv2 = None
    if cv2 is not None:
        img = cv2.imread(str(path))
        if img is not None:
            h, w = img.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1:
                img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                                 interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    data = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(data).decode()


__all__ = ["FakeLLMClient", "OpenAICompatClient", "image_to_data_url", "normalize_message"]

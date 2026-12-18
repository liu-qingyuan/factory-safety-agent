"""Vision-LLM review of alert snapshots: confirm/reject and write a one-line description."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from factory_safety.core.interfaces import LLMClient, VlmReviewer
from factory_safety.core.schemas import AlertType, ReviewStatus, SafetyAlert
from factory_safety.llm.client import image_to_data_url

log = logging.getLogger(__name__)


class NoopReviewer:
    """Used when VLM review is disabled."""

    def review(self, alert: SafetyAlert, image_path: str) -> tuple[ReviewStatus, str]:
        return ReviewStatus.SKIPPED, "VLM review disabled"


SYSTEM_PROMPT = (
    "你是工厂安全监管系统的视觉复核员。系统的目标检测模型产生了一条报警，"
    "请仔细观察现场截图，判断该违规是否真实存在，排除误报。"
    "只输出严格的 JSON，不要输出其他内容。"
)

_TASKS: dict[AlertType, str] = {
    AlertType.NO_HELMET: "报警类型：未佩戴安全帽。请检查截图中（尤其是框选区域内）的人员头部是否佩戴了安全帽。"
    "若人员确实未戴安全帽则为 confirmed；若已佩戴安全帽、画面中没有人或目标看不清无法判断为人，则为 rejected。",
    AlertType.NO_VEST: "报警类型：未穿反光衣。请检查截图中（尤其是框选区域内）的人员是否穿着反光背心/反光衣。"
    "若人员确实未穿反光衣则为 confirmed；若已穿着或画面中没有人，则为 rejected。",
    AlertType.ZONE_INTRUSION: "报警类型：闯入危险区域。请检查截图中是否有人员进入了标注的危险区域（多边形区域）。"
    "若确有人员站在或走入危险区域内则为 confirmed；若区域内没有人或误检（如物体、影子）则为 rejected。",
    AlertType.ENV_THRESHOLD: "报警类型：环境监测超阈值。请检查截图中是否能看到异常迹象（如烟雾、粉尘弥漫、明火、仪表读数异常）。"
    "若画面支持该报警则为 confirmed；若画面明显正常则为 rejected。",
}

_FORMAT = (
    '请严格按如下 JSON 格式回答：{"verdict": "confirmed" 或 "rejected", '
    '"description": "一句中文描述，说明画面中人员/现场的情况"}'
)


def build_prompt(alert: SafetyAlert) -> str:
    parts = [_TASKS.get(alert.type, f"报警类型：{alert.type.value}。请判断该报警是否真实。")]
    parts.append(f"摄像头：{alert.camera_id}；时间：{alert.ts.isoformat(timespec='seconds')}。")
    if alert.bbox is not None:
        b = alert.bbox
        parts.append(f"检测框像素坐标 (x1,y1,x2,y2) = ({b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f})。")
    if alert.extra:
        parts.append("附加信息：" + json.dumps(alert.extra, ensure_ascii=False, default=str))
    parts.append(_FORMAT)
    return "\n".join(parts)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def parse_verdict(text: str | None) -> tuple[ReviewStatus, str] | None:
    """Extract (status, description) from a model reply; None if unparseable."""
    if not text:
        return None
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        start, end = cand.find("{"), cand.rfind("}")
        if start < 0 or end <= start:
            continue
        try:
            data = json.loads(cand[start : end + 1])
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        verdict = str(data.get("verdict", "")).strip().lower()
        desc = str(data.get("description") or "").strip()
        if verdict == "confirmed":
            return ReviewStatus.CONFIRMED, desc
        if verdict == "rejected":
            return ReviewStatus.REJECTED, desc
    return None


class LlmVlmReviewer:
    """VlmReviewer backed by an OpenAI-compatible vision model. Never raises."""

    def __init__(self, client: LLMClient, detail: str = "low", max_side: int = 1024) -> None:
        self.client = client
        self.detail = detail
        self.max_side = max_side

    def build_messages(self, alert: SafetyAlert, image_path: str) -> list[dict]:
        url = image_to_data_url(image_path, max_side=self.max_side)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_prompt(alert)},
                    {"type": "image_url", "image_url": {"url": url, "detail": self.detail}},
                ],
            },
        ]

    def review(self, alert: SafetyAlert, image_path: str) -> tuple[ReviewStatus, str]:
        if not image_path or not Path(image_path).is_file():
            return ReviewStatus.SKIPPED, f"snapshot not found: {image_path}"
        try:
            reply = self.client.chat(self.build_messages(alert, image_path))
        except Exception as exc:  # network / API errors must not break the pipeline
            log.warning("VLM review failed for %s: %s", alert.id, exc)
            return ReviewStatus.SKIPPED, f"VLM error: {type(exc).__name__}: {exc}"[:300]
        content = reply.get("content") if isinstance(reply, dict) else None
        parsed = parse_verdict(content if isinstance(content, str) else None)
        if parsed is None:
            return ReviewStatus.SKIPPED, f"VLM reply unparseable: {str(content)[:200]}"
        return parsed


__all__ = ["LlmVlmReviewer", "NoopReviewer", "build_prompt", "parse_verdict"]

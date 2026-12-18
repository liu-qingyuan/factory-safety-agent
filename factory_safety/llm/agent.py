"""SafetyAgent: tool-calling Q&A over the event store and the safety regulations.

    agent = SafetyAgent(client, store, retriever)
    ans = agent.ask("今天谁迟到了")             # -> AgentAnswer(answer, tool_calls, messages)
    agent.ask("那昨天呢", history=ans.messages)  # follow-up

A tiny LangGraph loop ("llm" -> "tools" -> "llm" ...) over our own ``LLMClient`` with plain
OpenAI-format dict messages. All tools are read-only. Tool failures (unknown tool, bad
arguments) are returned to the model as ``{"error": ...}``; hitting ``max_steps`` yields a
polite answer instead of an exception.

CLI: ``python -m factory_safety.llm.agent "下午有几次没戴安全帽"``
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from factory_safety.core.interfaces import EventStore, LLMClient, RuleRetriever
from factory_safety.core.schemas import AlertType, AttendanceRecord, SafetyAlert, SensorReading

MAX_ITEMS = 50
PREVIEW_CHARS = 200
_WEEKDAYS = "一二三四五六日"

SYSTEM_PROMPT = """你是工厂安全生产助手，可以调用只读工具查询报警记录、考勤记录、环境传感器读数和《工厂安全生产管理规程》。
当前本地时间：{now}（星期{weekday}）。所有工具的时间参数都用本地时间的 ISO 格式（如 2026-01-31T13:00:00 或 2026-01-31），“今天”“下午”等请据此换算；下午按 12:00–18:00 计算。
规则：
1. 只根据工具返回的数据回答，不要编造数字、人名或规程内容；数据为空或缺失时要明确说明“没有查到相关记录”。
2. 使用 search_safety_rules 的结果时，引用规程的章节标题（如“第四章 危险区域管理与闯入处置”）。
3. 写安全日报时先调用 get_daily_summary，再根据数据整理成条理清晰的日报。
4. 回答使用简洁的中文。"""

_TIME_DESC = "本地时间，ISO 格式，如 2026-01-31T13:00:00"
_DAY_DESC = "日期，ISO 格式，如 2026-01-31"
_TYPE_DESC = "报警类型（可选）：no_helmet=未戴安全帽，no_vest=未穿反光衣，zone_intrusion=闯入危险区域，env_threshold=环境指标超限"


def _fn(name: str, description: str, props: dict[str, str], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": "string", "description": d}
                    | ({"enum": [t.value for t in AlertType]} if k == "type" else {})
                    for k, d in props.items()
                },
                "required": required,
            },
        },
    }


_RANGE = {"start": "起始时间（含），" + _TIME_DESC, "end": "结束时间（不含），" + _TIME_DESC, "type": _TYPE_DESC}
TOOLS = [
    _fn("query_alerts", "查询时间范围内的安全报警明细（类型、摄像头、时间、复核状态和复核说明）。", _RANGE, ["start", "end"]),
    _fn("count_alerts", "统计时间范围内的安全报警次数，并按类型分组。", _RANGE, ["start", "end"]),
    _fn("query_attendance", "查询某天的人脸考勤打卡记录（每人当天首次打卡）。", {"day": _DAY_DESC}, ["day"]),
    _fn("list_late_employees", "列出某天迟到的员工及打卡时间。", {"day": _DAY_DESC}, ["day"]),
    _fn("get_latest_sensor_readings", "获取每个环境传感器各指标的最新读数（温度、气体浓度、噪声等）。", {}, []),
    _fn("search_safety_rules", "在《工厂安全生产管理规程》中检索相关条款，返回章节标题和原文。", {"query": "检索内容，如“闯入危险区域 处置”"}, ["query"]),
    _fn("get_daily_summary", "汇总某天的安全数据：报警按类型和复核状态统计、考勤与迟到名单、当天各传感器最新读数。用于撰写安全日报。", {"day": _DAY_DESC}, ["day"]),
]


class AgentAnswer(BaseModel):
    answer: str
    tool_calls: list[dict]  # {"name", "args", "result"} with result truncated, for display
    messages: list[dict]  # transcript without the system prompt; pass back as ``history``


class _State(TypedDict):
    messages: list[dict]
    steps: int


def _ts(dt: datetime) -> str:
    return dt.isoformat(sep=" ", timespec="seconds")


def _limited(items: list) -> dict:
    out: dict[str, Any] = {"total": len(items), "items": items[:MAX_ITEMS]}
    if len(items) > MAX_ITEMS:
        out["omitted"] = len(items) - MAX_ITEMS
    return out


def _alert(a: SafetyAlert) -> dict:
    return {
        "id": a.id[:8],
        "type": AlertType(a.type).value,
        "camera_id": a.camera_id,
        "ts": _ts(a.ts),
        "review_status": a.review_status.value,
        "review_note": a.review_note,
    }


def _checkin(r: AttendanceRecord) -> dict:
    return {"employee_id": r.employee_id, "name": r.name, "ts": _ts(r.ts), "is_late": r.is_late}


def _reading(r: SensorReading) -> dict:
    return {"sensor_id": r.sensor_id, "metric": r.metric, "value": r.value, "unit": r.unit, "ts": _ts(r.ts)}


def _alert_type(type: str | None) -> AlertType | None:
    return AlertType(type) if type else None


class SafetyAgent:
    def __init__(
        self,
        client: LLMClient,
        store: EventStore,
        retriever: RuleRetriever,
        now: Callable[[], datetime] = datetime.now,
        max_steps: int = 6,
    ) -> None:
        self.client = client
        self.store = store
        self.retriever = retriever
        self.now = now
        self.max_steps = max_steps
        self._tools: dict[str, Callable[..., dict]] = {
            "query_alerts": self._query_alerts,
            "count_alerts": self._count_alerts,
            "query_attendance": self._query_attendance,
            "list_late_employees": self._list_late_employees,
            "get_latest_sensor_readings": self._latest_readings,
            "search_safety_rules": self._search_rules,
            "get_daily_summary": self._daily_summary,
        }
        g = StateGraph(_State)
        g.add_node("llm", self._llm_node)
        g.add_node("tools", self._tools_node)
        g.set_entry_point("llm")
        g.add_conditional_edges("llm", lambda s: "tools" if s["messages"][-1].get("tool_calls") else END)
        g.add_conditional_edges("tools", lambda s: END if s["steps"] >= self.max_steps else "llm")
        self._graph = g.compile()

    def ask(self, question: str, history: list[dict] | None = None) -> AgentAnswer:
        start = list(history or []) + [{"role": "user", "content": question}]
        final = self._graph.invoke(
            {"messages": start, "steps": 0}, {"recursion_limit": 2 * self.max_steps + 4}
        )
        messages = final["messages"]
        last = messages[-1]
        if last["role"] != "assistant" or last.get("tool_calls"):
            last = {"role": "assistant", "content": f"抱歉，已达到最大推理步数（{self.max_steps}），未能得出完整结论，请把问题拆小一些再问。"}
            messages = messages + [last]
        return AgentAnswer(
            answer=last.get("content") or "",
            tool_calls=self._tool_log(messages[len(start):]),
            messages=messages,
        )

    # -- graph nodes ---------------------------------------------------------

    def _llm_node(self, state: _State) -> dict:
        now = self.now()
        system = {
            "role": "system",
            "content": SYSTEM_PROMPT.format(now=now.strftime("%Y-%m-%d %H:%M"), weekday=_WEEKDAYS[now.weekday()]),
        }
        reply = self.client.chat([system, *state["messages"]], TOOLS)
        return {"messages": state["messages"] + [reply], "steps": state["steps"] + 1}

    def _tools_node(self, state: _State) -> dict:
        results = [
            {"role": "tool", "tool_call_id": tc["id"], "content": self._run_tool(tc["function"])}
            for tc in state["messages"][-1]["tool_calls"]
        ]
        return {"messages": state["messages"] + results}

    def _run_tool(self, fn: dict) -> str:
        name = fn.get("name")
        tool = self._tools.get(name)
        if tool is None:
            result: dict = {"error": f"未知工具 {name}，可用工具：{', '.join(self._tools)}"}
        else:
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments 必须是 JSON 对象")
                result = tool(**args)
            except Exception as exc:  # bad JSON, missing/unknown args, bad dates or types
                result = {"error": f"参数错误：{type(exc).__name__}: {exc}"}
        return json.dumps(result, ensure_ascii=False, default=str)

    @staticmethod
    def _tool_log(new_messages: list[dict]) -> list[dict]:
        outputs = {m["tool_call_id"]: m["content"] for m in new_messages if m["role"] == "tool"}
        log = []
        for m in new_messages:
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = fn.get("arguments")
                out = outputs.get(tc["id"], "")
                preview = out if len(out) <= PREVIEW_CHARS else out[:PREVIEW_CHARS] + "…"
                log.append({"name": fn.get("name"), "args": args, "result": preview})
        return log

    # -- tools (read-only) ---------------------------------------------------

    def _query_alerts(self, start: str, end: str, type: str | None = None) -> dict:
        alerts = self.store.query_alerts(datetime.fromisoformat(start), datetime.fromisoformat(end), _alert_type(type))
        return _limited([_alert(a) for a in alerts])

    def _count_alerts(self, start: str, end: str, type: str | None = None) -> dict:
        alerts = self.store.query_alerts(datetime.fromisoformat(start), datetime.fromisoformat(end), _alert_type(type))
        return {"count": len(alerts), "by_type": dict(Counter(AlertType(a.type).value for a in alerts))}

    def _query_attendance(self, day: str) -> dict:
        return _limited([_checkin(r) for r in self.store.query_attendance(date.fromisoformat(day))])

    def _list_late_employees(self, day: str) -> dict:
        records = self.store.query_attendance(date.fromisoformat(day))  # ordered by ts
        return _limited([_checkin(r) for r in records if r.is_late])

    def _latest_readings(self) -> dict:
        return _limited([_reading(r) for r in self.store.latest_readings()])

    def _search_rules(self, query: str) -> dict:
        hits = self.retriever.search(query, k=3)
        return {"results": [{"section": t, "text": x} for t, x in hits]}

    def _daily_summary(self, day: str) -> dict:
        d = date.fromisoformat(day)
        start = datetime.combine(d, time.min)
        end = start + timedelta(days=1)
        alerts = self.store.query_alerts(start, end)
        records = self.store.query_attendance(d)
        latest: dict[tuple[str, str], SensorReading] = {}
        for r in self.store.query_readings(start, end):  # ordered by ts
            latest[(r.sensor_id, r.metric)] = r
        return {
            "day": d.isoformat(),
            "alerts": {
                "total": len(alerts),
                "by_type": dict(Counter(AlertType(a.type).value for a in alerts)),
                "by_review_status": dict(Counter(a.review_status.value for a in alerts)),
            },
            "attendance": {
                "checked_in": len(records),
                "late": [_checkin(r) for r in records if r.is_late][:MAX_ITEMS],
            },
            "sensor_latest": [_reading(r) for r in latest.values()],
        }


def main(argv: list[str] | None = None) -> None:
    import sys

    from factory_safety.core.config import get_settings
    from factory_safety.core.registry import build_agent

    args = sys.argv[1:] if argv is None else argv
    if not args:
        raise SystemExit('用法: python -m factory_safety.llm.agent "今天谁迟到了"')
    ans = build_agent(get_settings()).ask(" ".join(args))
    for tc in ans.tool_calls:
        print(f"[tool] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
    print(ans.answer)


if __name__ == "__main__":
    main()


__all__ = ["AgentAnswer", "SafetyAgent", "TOOLS"]

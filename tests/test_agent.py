import json
from datetime import datetime

import pytest

from factory_safety.core.schemas import (
    AlertType,
    AttendanceRecord,
    ReviewStatus,
    SafetyAlert,
    SensorReading,
    new_id,
)
from factory_safety.llm.agent import SafetyAgent
from factory_safety.llm.client import FakeLLMClient
from factory_safety.llm.rag import BM25RuleRetriever
from factory_safety.store.sqlite_store import SqliteEventStore

NOW = datetime(2026, 12, 18, 16, 30)
T = FakeLLMClient.tool_call
TXT = FakeLLMClient.text


@pytest.fixture(scope="module")
def retriever():
    return BM25RuleRetriever()


@pytest.fixture
def store():
    s = SqliteEventStore(":memory:")

    def alert(type, ts, status=ReviewStatus.PENDING, note=None):
        s.add_alert(SafetyAlert(id=new_id(), type=type, camera_id="cam0", ts=ts, track_id=1, bbox=None,
                                snapshot_path=None, review_status=status, review_note=note))

    alert(AlertType.NO_HELMET, datetime(2026, 12, 18, 8, 30))
    alert(AlertType.NO_HELMET, datetime(2026, 12, 18, 13, 10), ReviewStatus.CONFIRMED, "工人未戴安全帽")
    alert(AlertType.NO_HELMET, datetime(2026, 12, 18, 14, 20), ReviewStatus.REJECTED, "误报")
    alert(AlertType.ZONE_INTRUSION, datetime(2026, 12, 18, 15, 5), ReviewStatus.CONFIRMED)
    alert(AlertType.NO_HELMET, datetime(2026, 12, 17, 14, 0))  # yesterday

    def checkin(name, ts, late):
        s.add_attendance(AttendanceRecord(id=new_id(), employee_id=f"E-{name}", name=name, ts=ts,
                                          camera_id="gate", similarity=0.8, is_late=late))

    checkin("张三", datetime(2026, 12, 18, 8, 50), False)
    checkin("李四", datetime(2026, 12, 18, 9, 12), True)
    checkin("王五", datetime(2026, 12, 18, 9, 40), True)
    checkin("赵六", datetime(2026, 12, 17, 9, 30), True)  # yesterday

    s.add_reading(SensorReading(sensor_id="gas1", metric="co", value=10, unit="ppm", ts=datetime(2026, 12, 18, 14)))
    s.add_reading(SensorReading(sensor_id="gas1", metric="co", value=28, unit="ppm", ts=datetime(2026, 12, 18, 16)))
    s.add_reading(SensorReading(sensor_id="th1", metric="temp", value=31, unit="C", ts=datetime(2026, 12, 17, 12)))
    return s


def make_agent(script, store, retriever, **kw):
    fake = FakeLLMClient(script)
    return SafetyAgent(fake, store, retriever, now=lambda: NOW, **kw), fake


def tool_results(fake, call_idx=-1):
    """Tool messages fed to the model on the given chat call, parsed."""
    msgs = fake.calls[call_idx][0]
    return [json.loads(m["content"]) for m in msgs if m["role"] == "tool"]


def test_who_was_late_today(store, retriever):
    agent, fake = make_agent([T("list_late_employees", {"day": "2026-12-18"}), TXT("李四、王五迟到了。")],
                             store, retriever)
    ans = agent.ask("今天谁迟到了")
    assert ans.answer == "李四、王五迟到了。"
    [res] = tool_results(fake)
    assert [i["name"] for i in res["items"]] == ["李四", "王五"]
    assert ans.tool_calls[0]["name"] == "list_late_employees"
    assert ans.tool_calls[0]["args"] == {"day": "2026-12-18"}
    # system prompt carries the current local time and the tool schemas are offered
    msgs, tools = fake.calls[0]
    assert msgs[0]["role"] == "system" and "2026-12-18 16:30" in msgs[0]["content"]
    assert {t["function"]["name"] for t in tools} >= {"list_late_employees", "get_daily_summary"}


def test_afternoon_no_helmet_count(store, retriever):
    agent, fake = make_agent(
        [T("count_alerts", {"start": "2026-12-18T12:00:00", "end": "2026-12-18T18:00:00", "type": "no_helmet"}),
         TXT("下午共 2 次未戴安全帽。")],
        store, retriever)
    ans = agent.ask("下午有几次没戴安全帽")
    assert tool_results(fake) == [{"count": 2, "by_type": {"no_helmet": 2}}]
    assert "2" in ans.answer


def test_zone_intrusion_rules_cite_section(store, retriever):
    agent, fake = make_agent([T("search_safety_rules", {"query": "闯入危险区域 处置"}),
                              TXT("依据第四章……")], store, retriever)
    agent.ask("闯入危险区域应该怎么处理")
    [res] = tool_results(fake)
    assert any("第四章" in r["section"] for r in res["results"])
    assert "引用" in fake.calls[0][0][0]["content"]  # system prompt asks to cite section titles


def test_daily_report_uses_summary(store, retriever):
    # DeepSeek style: content "" alongside tool_calls
    call = T("get_daily_summary", {"day": "2026-12-18"}) | {"content": ""}
    agent, fake = make_agent([call, TXT("## 2026-12-18 安全日报 ...")], store, retriever)
    ans = agent.ask("写一份今天的安全日报")
    [s] = tool_results(fake)
    assert s["alerts"] == {
        "total": 4,
        "by_type": {"no_helmet": 3, "zone_intrusion": 1},
        "by_review_status": {"pending": 1, "confirmed": 2, "rejected": 1},
    }
    assert s["attendance"]["checked_in"] == 3
    assert [r["name"] for r in s["attendance"]["late"]] == ["李四", "王五"]
    assert s["sensor_latest"] == [
        {"sensor_id": "gas1", "metric": "co", "value": 28.0, "unit": "ppm", "ts": "2026-12-18 16:00:00"}
    ]
    assert ans.answer.startswith("## 2026-12-18")
    assert len(fake.calls) == 2  # no nested LLM call


def test_query_alerts_attendance_readings_and_truncation(store, retriever):
    for i in range(60):
        store.add_alert(SafetyAlert(id=new_id(), type=AlertType.NO_VEST, camera_id="cam1",
                                    ts=datetime(2026, 12, 16, 10, 0, i), track_id=None, bbox=None,
                                    snapshot_path=None))
    agent, fake = make_agent(
        [{"role": "assistant", "content": "", "tool_calls": [
            T("query_alerts", {"start": "2026-12-16", "end": "2026-12-17"})["tool_calls"][0],
            T("query_attendance", {"day": "2026-12-17"})["tool_calls"][0],
            T("get_latest_sensor_readings", {})["tool_calls"][0],
        ]}, TXT("ok")],
        store, retriever)
    agent.ask("x")
    alerts, att, readings = tool_results(fake)
    assert alerts["total"] == 60 and len(alerts["items"]) == 50 and alerts["omitted"] == 10
    assert [r["name"] for r in att["items"]] == ["赵六"]
    assert {(r["sensor_id"], r["value"]) for r in readings["items"]} == {("gas1", 28.0), ("th1", 31.0)}


def test_unknown_tool_and_bad_args_return_errors(store, retriever):
    bad_json = T("count_alerts", {})
    bad_json["tool_calls"][0]["function"]["arguments"] = "{not json"
    agent, fake = make_agent(
        [T("drop_table", {}), T("count_alerts", {"start": "昨天", "end": "2026-12-18"}),
         T("count_alerts", {"start": "2026-12-18", "end": "2026-12-19", "type": "smoking"}),
         T("list_late_employees", {}), bad_json, TXT("抱歉，查询失败。")],
        store, retriever, max_steps=10)
    ans = agent.ask("x")
    errors = tool_results(fake)
    assert len(errors) == 5 and all("error" in e for e in errors)
    assert "未知工具" in errors[0]["error"]
    assert ans.answer == "抱歉，查询失败。"
    assert [tc["name"] for tc in ans.tool_calls] == ["drop_table", "count_alerts", "count_alerts",
                                                     "list_late_employees", "count_alerts"]


def test_max_steps_cutoff_is_graceful(store, retriever):
    loop = lambda messages, tools: T("get_latest_sensor_readings", {})  # noqa: E731
    agent, fake = make_agent([loop] * 10, store, retriever, max_steps=3)
    ans = agent.ask("x")
    assert len(fake.calls) == 3
    assert "最大推理步数" in ans.answer
    # transcript stays valid: every tool call is answered, ends with an assistant message
    assert ans.messages[-2]["role"] == "tool" and ans.messages[-1]["role"] == "assistant"


def test_history_pass_through(store, retriever):
    agent, fake = make_agent([TXT("你好"), TXT("刚才你问的是问候")], store, retriever)
    first = agent.ask("你好")
    assert first.messages == [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好"}]
    second = agent.ask("我刚才问了什么", history=first.messages)
    sent = fake.calls[1][0]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]  # one fresh system prompt
    assert sent[1:3] == first.messages
    assert second.messages[:2] == first.messages and second.tool_calls == []

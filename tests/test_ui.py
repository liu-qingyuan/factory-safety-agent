import gradio as gr

from factory_safety.app.ui import build_ui
from factory_safety.core.config import Settings
from factory_safety.llm.agent import SafetyAgent
from factory_safety.llm.client import FakeLLMClient
from factory_safety.llm.rag import BM25RuleRetriever
from factory_safety.store.sqlite_store import SqliteEventStore


def test_build_ui_without_launch():
    store = SqliteEventStore(":memory:")
    agent = SafetyAgent(FakeLLMClient([]), store, BM25RuleRetriever())
    demo = build_ui(Settings(_env_file=None, video_source="missing.mp4"), store=store, agent=agent)
    assert isinstance(demo, gr.Blocks)
    labels = {getattr(b, "label", None) for b in demo.blocks.values()}
    assert {"视频检测", "报警列表", "安全助手"} <= labels

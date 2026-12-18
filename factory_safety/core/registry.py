"""Build implementations from Settings. All implementation imports are lazy.

Implementation contract (other modules MUST provide exactly these names/signatures):

    factory_safety.ingest.video        OpenCVVideoSource(path_or_url: str, camera_id: str = "cam0")      -> VideoSource
    factory_safety.ingest.sensors      SimulatedSensorSource(seed: int | None = None)                     -> SensorSource
    factory_safety.perception.yolo_detector
                                       UltralyticsDetector(weights: str, device: str, conf: float)        -> Detector
    factory_safety.perception.tracker  SupervisionByteTrack(frame_rate=25)                                           -> Tracker
    factory_safety.perception.face     InsightFaceRecognizer(db_dir: str, threshold: float,
                                                             model_name: str = "buffalo_s")               -> FaceRecognizer
    factory_safety.rules.safety_rules  SafetyRuleEngine(danger_zone: list[tuple[int, int]],
                                                        min_seconds: float, cooldown_seconds: float)      -> RuleEngine
    factory_safety.store.sqlite_store  SqliteEventStore(db_path: str)                                     -> EventStore
    factory_safety.llm.client          OpenAICompatClient(base_url: str, api_key: str, model: str)        -> LLMClient
                                       FakeLLMClient(script: list[dict])  (tests only; not built here)    -> LLMClient
    factory_safety.llm.vlm_reviewer    LlmVlmReviewer(client: LLMClient)                                  -> VlmReviewer
                                       NoopReviewer()  (review() returns (ReviewStatus.SKIPPED, ...))     -> VlmReviewer
    factory_safety.llm.agent           SafetyAgent(client, store, retriever)                              -> .ask(question, history)
    factory_safety.llm.rag             BM25RuleRetriever(path: str = "knowledge/safety_rules.md")         -> RuleRetriever

All constructor arguments are positional-or-keyword with the names above.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from factory_safety.core.config import Settings
    from factory_safety.core.interfaces import (
        Detector,
        EventStore,
        FaceRecognizer,
        LLMClient,
        RuleEngine,
        RuleRetriever,
        SensorSource,
        Tracker,
        VideoSource,
        VlmReviewer,
    )
    from factory_safety.llm.agent import SafetyAgent


def build_video_source(cfg: Settings, source: str | None = None) -> VideoSource:
    from factory_safety.ingest.video import OpenCVVideoSource

    return OpenCVVideoSource(path_or_url=source or cfg.video_source)


def build_sensor_source(cfg: Settings) -> SensorSource:
    from factory_safety.ingest.sensors import SimulatedSensorSource

    return SimulatedSensorSource()


def build_detector(cfg: Settings) -> Detector:
    from factory_safety.perception.yolo_detector import UltralyticsDetector

    return UltralyticsDetector(
        weights=cfg.detector_weights, device=cfg.detector_device, conf=cfg.detector_conf
    )


def build_tracker(cfg: Settings, frame_rate: float = 25) -> Tracker:
    from factory_safety.perception.tracker import SupervisionByteTrack

    return SupervisionByteTrack(frame_rate=frame_rate)


def build_face_recognizer(cfg: Settings) -> FaceRecognizer:
    from factory_safety.perception.face import InsightFaceRecognizer

    return InsightFaceRecognizer(db_dir=cfg.face_db_dir, threshold=cfg.face_match_threshold)


def build_rule_engine(cfg: Settings) -> RuleEngine:
    from factory_safety.rules.safety_rules import SafetyRuleEngine

    return SafetyRuleEngine(
        danger_zone=cfg.danger_zone,
        min_seconds=cfg.alert_min_seconds,
        cooldown_seconds=cfg.alert_cooldown_seconds,
    )


def build_store(cfg: Settings) -> EventStore:
    from factory_safety.store.sqlite_store import SqliteEventStore

    return SqliteEventStore(db_path=cfg.db_path)


def build_llm_client(cfg: Settings) -> LLMClient:
    """Real text-LLM client. Tests construct FakeLLMClient directly instead."""
    from factory_safety.llm.client import OpenAICompatClient

    return OpenAICompatClient(base_url=cfg.llm_base_url, api_key=cfg.llm_api_key, model=cfg.llm_model)


def build_vlm_client(cfg: Settings) -> LLMClient:
    """Real vision-LLM client (VLM_* settings)."""
    from factory_safety.llm.client import OpenAICompatClient

    return OpenAICompatClient(base_url=cfg.vlm_base_url, api_key=cfg.vlm_api_key, model=cfg.vlm_model)


def build_vlm_reviewer(cfg: Settings, client: LLMClient | None = None) -> VlmReviewer:
    """NoopReviewer when VLM_ENABLED is false (an empty key is allowed: a proxy may inject auth).

    Otherwise LlmVlmReviewer(client); client defaults to build_vlm_client(cfg).
    """
    from factory_safety.llm.vlm_reviewer import LlmVlmReviewer, NoopReviewer

    if not cfg.vlm_enabled:
        return NoopReviewer()
    return LlmVlmReviewer(client=client if client is not None else build_vlm_client(cfg))


def build_retriever(cfg: Settings) -> RuleRetriever:
    from factory_safety.llm.rag import BM25RuleRetriever

    return BM25RuleRetriever()


def build_agent(cfg: Settings, store: EventStore | None = None) -> SafetyAgent:
    """SafetyAgent over the text LLM; store defaults to build_store(cfg)."""
    from factory_safety.llm.agent import SafetyAgent

    return SafetyAgent(
        client=build_llm_client(cfg),
        store=store if store is not None else build_store(cfg),
        retriever=build_retriever(cfg),
    )


__all__ = [
    "build_agent",
    "build_detector",
    "build_face_recognizer",
    "build_llm_client",
    "build_retriever",
    "build_rule_engine",
    "build_sensor_source",
    "build_store",
    "build_tracker",
    "build_video_source",
    "build_vlm_client",
    "build_vlm_reviewer",
]

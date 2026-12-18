"""Capability interfaces (HANDOFF 2.3). Implementations satisfy these structurally.

This module must stay light: no torch / ultralytics / cv2 / openai imports.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from factory_safety.core.schemas import (
    AlertType,
    AttendanceRecord,
    BBox,
    Detection,
    FramePacket,
    ReviewStatus,
    SafetyAlert,
    SensorReading,
)

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class VideoSource(Protocol):
    def frames(self) -> Iterator[tuple[FramePacket, np.ndarray]]: ...


@runtime_checkable
class SensorSource(Protocol):
    def read(self) -> list[SensorReading]: ...


@runtime_checkable
class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Detection]: ...


@runtime_checkable
class Tracker(Protocol):
    def update(self, dets: list[Detection]) -> list[Detection]:
        """Return detections with track_id filled in."""
        ...


@runtime_checkable
class RuleEngine(Protocol):
    def evaluate(self, pkt: FramePacket, dets: list[Detection]) -> list[SafetyAlert]:
        """no_helmet/no_vest/zone_intrusion with ALERT_MIN_SECONDS persistence
        and ALERT_COOLDOWN_SECONDS dedup per (track, type). Zone test uses the
        bottom-center point of the Person box."""
        ...


@runtime_checkable
class FaceRecognizer(Protocol):
    def register(self, employee_id: str, name: str, images: list[np.ndarray]) -> None: ...

    def identify(self, image: np.ndarray) -> list[tuple[str, float, BBox]]:
        """Return (employee_id, similarity, bbox) for each recognized face."""
        ...


@runtime_checkable
class EventStore(Protocol):
    def add_alert(self, a: SafetyAlert) -> None: ...

    def get_alert(self, alert_id: str) -> SafetyAlert | None: ...

    def update_review(self, alert_id: str, status: ReviewStatus, note: str | None) -> None: ...

    def query_alerts(
        self, start: datetime, end: datetime, type: AlertType | None = None
    ) -> list[SafetyAlert]: ...

    def add_attendance(self, r: AttendanceRecord) -> None: ...

    def query_attendance(self, day: date) -> list[AttendanceRecord]: ...

    def add_reading(self, r: SensorReading) -> None: ...

    def query_readings(
        self, start: datetime, end: datetime, sensor_id: str | None = None
    ) -> list[SensorReading]: ...

    def latest_readings(self) -> list[SensorReading]:
        """Most recent reading per (sensor_id, metric)."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """OpenAI chat format in; returns the assistant message as a dict
        (keys: role, content, optional tool_calls). Images go in content as
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}."""
        ...


@runtime_checkable
class VlmReviewer(Protocol):
    def review(self, alert: SafetyAlert, image_path: str) -> tuple[ReviewStatus, str]: ...


@runtime_checkable
class RuleRetriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[tuple[str, str]]:
        """Return up to k (section_title, text) chunks of the safety rules."""
        ...


__all__ = [
    "Detector",
    "EventStore",
    "FaceRecognizer",
    "LLMClient",
    "RuleEngine",
    "RuleRetriever",
    "SensorSource",
    "Tracker",
    "VideoSource",
    "VlmReviewer",
]

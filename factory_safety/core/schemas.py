"""Event model: the contract every module talks through (HANDOFF 2.2).

Images are never part of these models; pipeline code passes them alongside as np.ndarray.
All datetimes are naive local time (attendance lateness and "today" queries depend on it).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def new_id() -> str:
    """Return a new unique id (uuid4 hex, 32 chars)."""
    return uuid.uuid4().hex


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    bbox: BBox
    cls: str  # "Person" | "helmet" | "no_helmet" | "vest" | "no_vest" | ...
    conf: float
    track_id: int | None = None


class FramePacket(BaseModel):
    """Frame metadata; not persisted. The image travels separately as np.ndarray."""

    camera_id: str
    frame_idx: int
    ts: datetime


class AlertType(str, Enum):
    NO_HELMET = "no_helmet"
    NO_VEST = "no_vest"
    ZONE_INTRUSION = "zone_intrusion"
    ENV_THRESHOLD = "env_threshold"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    SKIPPED = "skipped"


class SafetyAlert(BaseModel):
    id: str
    type: AlertType
    camera_id: str
    ts: datetime
    track_id: int | None
    bbox: BBox | None
    snapshot_path: str | None
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_note: str | None = None  # one-sentence description written by the VLM
    extra: dict[str, Any] = Field(default_factory=dict)


class AttendanceRecord(BaseModel):
    id: str
    employee_id: str
    name: str
    ts: datetime
    camera_id: str
    similarity: float
    is_late: bool


class SensorReading(BaseModel):
    sensor_id: str
    metric: str
    value: float
    unit: str
    ts: datetime


class Employee(BaseModel):
    employee_id: str
    name: str


__all__ = [
    "AlertType",
    "AttendanceRecord",
    "BBox",
    "Detection",
    "Employee",
    "FramePacket",
    "ReviewStatus",
    "SafetyAlert",
    "SensorReading",
    "new_id",
]

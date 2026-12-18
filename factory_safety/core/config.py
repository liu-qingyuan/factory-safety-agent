"""Settings loaded from environment / .env (keys mirror .env.example).

Field names are the lower-case env keys (LLM_BASE_URL -> llm_base_url).
Tests: ``Settings(_env_file=None, danger_zone=[[0, 0], ...], ...)`` overrides
any field; string forms accepted for danger_zone (JSON) and work_start_time ("HH:MM").
"""

from __future__ import annotations

import json
from datetime import time
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_ignore_empty=True,
        extra="ignore",
    )

    # Text LLM
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-flash"

    # Vision LLM
    vlm_enabled: bool = True
    vlm_base_url: str = "https://api.deepseek.com"
    vlm_api_key: str = ""
    vlm_model: str = "deepseek-flash"

    # Vision pipeline
    video_source: str = "data/videos/sample.mp4"
    detector_weights: str = "weights/ppe_yolo11n.pt"
    detector_device: str = "cpu"
    detector_conf: float = 0.35
    danger_zone: list[tuple[int, int]] = [(100, 400), (600, 400), (600, 700), (100, 700)]
    alert_min_seconds: float = 1.5
    alert_cooldown_seconds: float = 30.0

    # Storage
    db_path: str = "data/factory.db"
    snapshot_dir: str = "outputs/snapshots"

    # Face attendance
    face_db_dir: str = "data/faces"
    face_match_threshold: float = 0.45
    work_start_time: time = time(9, 0)

    @field_validator("danger_zone", mode="before")
    @classmethod
    def _parse_danger_zone(cls, v):
        if isinstance(v, str):
            v = json.loads(v)
        return v

    @field_validator("work_start_time", mode="before")
    @classmethod
    def _parse_time(cls, v):
        if isinstance(v, str):
            return time.fromisoformat(v.strip())
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings (call ``get_settings.cache_clear()`` to reload)."""
    return Settings()


__all__ = ["Settings", "get_settings"]

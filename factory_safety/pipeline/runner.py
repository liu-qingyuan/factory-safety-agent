"""Vision-side composition root: video -> detect -> track -> rules -> store -> VLM review.

Public interface::

    run(cfg, source=None, *, max_frames=None, output_video=None) -> RunSummary

``Pipeline`` is the per-frame step over already-built parts (tests inject fakes);
``run()`` builds the parts from Settings via the registry and drives a video through it.

Per frame: detect -> track -> rules -> annotate. Each safety alert gets the annotated
full frame saved as ``<snapshot_dir>/<YYYY-MM-DD>/<alert_id>.jpg``, is stored, reviewed
by the VLM (synchronously) and its review written back. Once per second of video time
the optional parts run: face identification -> AttendanceService, and sensor readings ->
store + EnvMonitor (env alerts have no snapshot and are stored as SKIPPED, not reviewed).
Optional parts that fail (e.g. model download) are logged and dropped; the safety chain
keeps going.

CLI (from the repo root)::

    python -m factory_safety.pipeline.runner --source data/videos/sample.mp4 \
        [--max-frames N] [--output outputs/x.mp4] [--no-vlm]
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from factory_safety.core import registry
from factory_safety.core.config import Settings
from factory_safety.core.interfaces import (
    Detector,
    EventStore,
    FaceRecognizer,
    RuleEngine,
    SensorSource,
    Tracker,
    VlmReviewer,
)
from factory_safety.core.schemas import FramePacket, ReviewStatus, SafetyAlert
from factory_safety.perception.annotate import draw
from factory_safety.rules.attendance import AttendanceService
from factory_safety.rules.env_monitor import EnvMonitor

log = logging.getLogger(__name__)

ENV_REVIEW_NOTE = "no snapshot for sensor alerts; VLM review not applicable"


class RunSummary(BaseModel):
    frames: int
    duration_s: float
    fps: float
    alerts: dict[str, int]  # by AlertType value
    reviews: dict[str, int]  # by ReviewStatus value
    attendance: int
    readings: int
    output_video: str | None
    detector_fallback: bool


class Pipeline:
    """Per-frame wiring over built parts. ``process`` returns this frame's alerts
    (safety + env) with their final review status/note."""

    def __init__(
        self,
        detector: Detector,
        tracker: Tracker,
        rules: RuleEngine,
        store: EventStore,
        reviewer: VlmReviewer,
        *,
        snapshot_dir: str | Path,
        zone: list[tuple[int, int]] | None = None,
        sensors: SensorSource | None = None,
        env_monitor: EnvMonitor | None = None,
        face: FaceRecognizer | None = None,
        attendance: AttendanceService | None = None,
        employee_names: dict[str, str] | None = None,
        sample_seconds: float = 1.0,
        sink: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.detector, self.tracker, self.rules = detector, tracker, rules
        self.store, self.reviewer = store, reviewer
        self.snapshot_dir = Path(snapshot_dir)
        self.zone = zone
        self.sensors = sensors
        self.env_monitor = env_monitor or (EnvMonitor() if sensors else None)
        self.face = face if attendance is not None else None
        self.attendance = attendance
        self.employee_names = employee_names or {}
        self.sample_every = timedelta(seconds=sample_seconds)
        self.sink = sink
        self._next_sample: datetime | None = None
        self.frames = 0
        self.alert_counts: Counter[str] = Counter()
        self.review_counts: Counter[str] = Counter()
        self.attendance_count = 0
        self.readings_count = 0

    def process(self, pkt: FramePacket, image: np.ndarray) -> list[SafetyAlert]:
        self.frames += 1
        dets = self.tracker.update(self.detector.detect(image))
        alerts = self.rules.evaluate(pkt, dets)
        annotated = draw(image, dets, zone=self.zone, alerts=alerts)
        out = [self._handle_safety_alert(a, annotated) for a in alerts]
        if self._next_sample is None or pkt.ts >= self._next_sample:
            self._next_sample = pkt.ts + self.sample_every
            self._sample_face(pkt, image)
            out += self._sample_sensors()
        if self.sink is not None:
            self.sink(annotated)
        return out

    # -- internals -----------------------------------------------------------

    def _handle_safety_alert(self, alert: SafetyAlert, annotated: np.ndarray) -> SafetyAlert:
        path = self.snapshot_dir / alert.ts.date().isoformat() / f"{alert.id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot = str(path) if cv2.imwrite(str(path), annotated) else None
        alert = alert.model_copy(update={"snapshot_path": snapshot})
        self.store.add_alert(alert)
        status, note = self.reviewer.review(alert, snapshot or "")
        self.store.update_review(alert.id, status, note)
        return self._count(alert.model_copy(update={"review_status": status, "review_note": note}))

    def _sample_face(self, pkt: FramePacket, image: np.ndarray) -> None:
        if self.face is None:
            return
        try:
            hits = self.face.identify(image)
        except Exception as exc:  # model load/download failure: drop attendance, keep going
            log.warning("face recognition disabled: %s", exc)
            self.face = None
            return
        for employee_id, sim, _bbox in hits:
            name = self.employee_names.get(employee_id, employee_id)
            if self.attendance.on_identified(employee_id, name, sim, pkt.ts, pkt.camera_id):
                self.attendance_count += 1

    def _sample_sensors(self) -> list[SafetyAlert]:
        if self.sensors is None:
            return []
        try:
            readings = self.sensors.read()
        except Exception as exc:
            log.warning("sensor source disabled: %s", exc)
            self.sensors = None
            return []
        for r in readings:
            self.store.add_reading(r)
        self.readings_count += len(readings)
        out = []
        for a in self.env_monitor.evaluate(readings):
            a = a.model_copy(update={"review_status": ReviewStatus.SKIPPED, "review_note": ENV_REVIEW_NOTE})
            self.store.add_alert(a)
            out.append(self._count(a))
        return out

    def _count(self, alert: SafetyAlert) -> SafetyAlert:
        self.alert_counts[alert.type.value] += 1
        self.review_counts[alert.review_status.value] += 1
        return alert


def _optional(what: str, build: Callable[[], object]):
    try:
        return build()
    except Exception as exc:
        log.warning("%s unavailable, continuing without it: %s", what, exc)
        return None


def _video_sink(path: Path, fps: float):
    """Lazy mp4v writer sized from the first frame; returns (sink, close)."""
    state: dict[str, cv2.VideoWriter] = {}

    def sink(frame: np.ndarray) -> None:
        w = state.get("w")
        if w is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            h, wd = frame.shape[:2]
            w = state["w"] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (wd, h))
        w.write(frame)

    def close() -> bool:
        w = state.get("w")
        if w is not None:
            w.release()
        return w is not None

    return sink, close


def run(
    cfg: Settings,
    source: str | None = None,
    *,
    max_frames: int | None = None,
    output_video: str | None = None,
) -> RunSummary:
    src = registry.build_video_source(cfg, source)
    out_path = Path(output_video or f"outputs/annotated_{Path(source or cfg.video_source).stem}.mp4")
    detector = registry.build_detector(cfg)
    store = registry.build_store(cfg)

    face = _optional("face recognizer", lambda: registry.build_face_recognizer(cfg))
    names = (_optional("face gallery", face.list_employees) or {}) if face is not None else {}
    attendance = AttendanceService(store, cfg.work_start_time, camera_id=src.camera_id) if names else None
    sink, close_video = _video_sink(out_path, src.output_fps)

    pipe = Pipeline(
        detector,
        registry.build_tracker(cfg, frame_rate=src.output_fps),
        registry.build_rule_engine(cfg),
        store,
        registry.build_vlm_reviewer(cfg),
        snapshot_dir=cfg.snapshot_dir,
        zone=cfg.danger_zone,
        sensors=_optional("sensor source", lambda: registry.build_sensor_source(cfg)),
        face=face,
        attendance=attendance,
        employee_names=names,
        sink=sink,
    )
    t0 = time.monotonic()
    try:
        for pkt, image in src.frames():
            if max_frames is not None and pipe.frames >= max_frames:
                break
            pipe.process(pkt, image)
    finally:
        wrote = close_video()
        close = getattr(store, "close", None)
        if close:
            close()
    duration = time.monotonic() - t0
    return RunSummary(
        frames=pipe.frames,
        duration_s=round(duration, 2),
        fps=round(pipe.frames / duration, 2) if duration > 0 else 0.0,
        alerts=dict(pipe.alert_counts),
        reviews=dict(pipe.review_counts),
        attendance=pipe.attendance_count,
        readings=pipe.readings_count,
        output_video=str(out_path) if wrote else None,
        detector_fallback=bool(getattr(detector, "is_fallback", False)),
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run the vision safety pipeline on a video.")
    p.add_argument("--source", default=None, help="video file / rtsp URL / webcam index (default: VIDEO_SOURCE)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--output", default=None, help="annotated video path (default outputs/annotated_<stem>.mp4)")
    p.add_argument("--no-vlm", action="store_true", help="skip VLM review (overrides VLM_ENABLED)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = Settings()
    if args.no_vlm:
        cfg = cfg.model_copy(update={"vlm_enabled": False})
    summary = run(cfg, args.source, max_frames=args.max_frames, output_video=args.output)
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()


__all__ = ["Pipeline", "RunSummary", "run"]

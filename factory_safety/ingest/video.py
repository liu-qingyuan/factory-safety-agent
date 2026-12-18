"""OpenCV-backed VideoSource for files, RTSP/HTTP streams and webcams.

Timestamps:
  * files: ``start + frame_idx / fps`` where ``start`` is the wall clock at open time,
    so rule durations (ALERT_MIN_SECONDS etc.) follow *video time*, not processing speed.
  * live sources (rtsp://, http(s)://, digit string -> webcam index): wall clock per frame.

``max_fps`` drops frames to cap the yielded rate. ``frame_idx`` is always the index in
the source stream (skipped frames still count), so it stays consistent with ``ts``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from datetime import datetime, timedelta

import cv2
import numpy as np

from factory_safety.core.schemas import FramePacket

log = logging.getLogger(__name__)

_LIVE_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")
_DEFAULT_FPS = 25.0


class OpenCVVideoSource:
    def __init__(self, path_or_url: str, camera_id: str = "cam0", max_fps: float | None = None):
        self.path_or_url = str(path_or_url)
        self.camera_id = camera_id
        self.max_fps = max_fps if max_fps and max_fps > 0 else None
        src = self.path_or_url.strip()
        self.is_webcam = src.isdigit()
        self.is_live = self.is_webcam or src.lower().startswith(_LIVE_PREFIXES)
        self._target = int(src) if self.is_webcam else src

        cap = self._open()
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            self._fps = float(fps) if fps and fps > 0 and fps < 1000 else _DEFAULT_FPS
            self._size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._frame_count = n if n > 0 and not self.is_live else None
        finally:
            cap.release()

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self._target)
        if not cap.isOpened():
            cap.release()
            kind = "webcam" if self.is_webcam else ("stream" if self.is_live else "video file")
            raise RuntimeError(f"cannot open {kind}: {self.path_or_url!r}")
        return cap

    @property
    def fps(self) -> float:
        """Native FPS of the source (25 if the backend does not report it)."""
        return self._fps

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) as reported by the backend."""
        return self._size

    @property
    def frame_count(self) -> int | None:
        """Total frames for files, None for live sources / unknown."""
        return self._frame_count

    @property
    def output_fps(self) -> float:
        """Approximate rate at which frames() yields (after max_fps skipping)."""
        return min(self._fps, self.max_fps) if self.max_fps else self._fps

    def frames(self) -> Iterator[tuple[FramePacket, np.ndarray]]:
        cap = self._open()
        start = datetime.now()
        min_dt = 1.0 / self.max_fps if self.max_fps else 0.0
        last_t: float | None = None
        idx = -1
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                idx += 1
                if self.is_live:
                    now = time.monotonic()
                    if last_t is not None and now - last_t < min_dt:
                        continue
                    last_t = now
                    ts = datetime.now()
                else:
                    t = idx / self._fps
                    if last_t is not None and t - last_t < min_dt - 1e-9:
                        continue
                    last_t = t
                    ts = start + timedelta(seconds=t)
                yield FramePacket(camera_id=self.camera_id, frame_idx=idx, ts=ts), frame
        finally:
            cap.release()


__all__ = ["OpenCVVideoSource"]

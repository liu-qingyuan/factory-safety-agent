"""ByteTrack multi-object tracker adapter.

Backend note: ``supervision.ByteTrack`` was removed from supervision >= 0.27 (moved to
the separate ``trackers`` package, not installed here). This adapter therefore runs the
ByteTrack implementation bundled with ultralytics (``ultralytics.trackers.byte_tracker``),
which is the same algorithm. The class keeps the registry name ``SupervisionByteTrack``.

Behaviour:
  * One ByteTrack instance per class name, sharing a single id counter, so a helmet box
    can never steal a Person's track and ids are unique across classes.
  * ``update`` returns *every* input detection, in input order, with the detector's
    original bbox/cls/conf. ``track_id`` is set when ByteTrack matched/confirmed it and
    left ``None`` otherwise (e.g. a brand-new object on its first frame after frame 1,
    or a degenerate zero-size box). Rules ignore detections without a track_id.
  * Requires the ``lap`` package (in requirements.txt); without it ultralytics tries to
    pip-install it at runtime.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from factory_safety.core.schemas import Detection


class _Dets:
    """Minimal results-like object accepted by ultralytics BYTETracker.update."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    @property
    def xywh(self) -> np.ndarray:
        out = np.empty_like(self.xyxy)
        out[:, 0] = (self.xyxy[:, 0] + self.xyxy[:, 2]) / 2
        out[:, 1] = (self.xyxy[:, 1] + self.xyxy[:, 3]) / 2
        out[:, 2] = self.xyxy[:, 2] - self.xyxy[:, 0]
        out[:, 3] = self.xyxy[:, 3] - self.xyxy[:, 1]
        return out

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> _Dets:
        return _Dets(self.xyxy[mask], self.conf[mask], self.cls[mask])


class SupervisionByteTrack:
    def __init__(
        self,
        frame_rate: float = 25,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        low_score_threshold: float = 0.1,
        fuse_score: bool = True,
    ) -> None:
        """Parameter names follow supervision.ByteTrack; lost_track_buffer is in frames at
        30 fps and is scaled by frame_rate (as supervision does)."""
        self.args = SimpleNamespace(
            track_high_thresh=track_activation_threshold,
            track_low_thresh=low_score_threshold,
            new_track_thresh=track_activation_threshold,
            track_buffer=max(1, int(round(frame_rate / 30.0 * lost_track_buffer))),
            match_thresh=minimum_matching_threshold,
            fuse_score=fuse_score,
        )
        self.reset()

    def reset(self) -> None:
        import itertools

        self._ids = itertools.count(1)
        self._trackers: dict[str, object] = {}

    def _tracker_for(self, cls: str):
        trk = self._trackers.get(cls)
        if trk is None:
            from ultralytics.trackers.byte_tracker import BYTETracker  # lazy

            trk = BYTETracker(self.args)
            trk._ids = self._ids  # shared id counter across classes
            self._trackers[cls] = trk
        return trk

    def update(self, dets: list[Detection]) -> list[Detection]:
        by_cls: dict[str, list[int]] = {}
        for i, d in enumerate(dets):
            by_cls.setdefault(d.cls, []).append(i)
        # classes seen before but absent now still need an (empty) update to age their tracks
        for cls in self._trackers:
            by_cls.setdefault(cls, [])

        track_ids: dict[int, int] = {}
        for cls, idxs in by_cls.items():
            xyxy = np.array([[dets[i].bbox.x1, dets[i].bbox.y1, dets[i].bbox.x2, dets[i].bbox.y2] for i in idxs],
                            dtype=np.float32).reshape(-1, 4)
            conf = np.array([dets[i].conf for i in idxs], dtype=np.float32)
            out = self._tracker_for(cls).update(_Dets(xyxy, conf, np.zeros(len(idxs), dtype=np.float32)))
            for row in out:
                track_ids[idxs[int(row[7])]] = int(row[4])

        return [d.model_copy(update={"track_id": track_ids.get(i)}) for i, d in enumerate(dets)]


__all__ = ["SupervisionByteTrack"]

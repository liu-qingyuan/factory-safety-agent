"""SafetyRuleEngine: per-frame PPE / danger-zone rules with persistence and cooldown.

Pure Python. Rules (HANDOFF 2.3, option A for PPE):

* ``no_helmet`` / ``no_vest``: trust the detector's ``no_helmet`` / ``no_vest`` classes.
  Each violation box is associated with the ``Person`` box that contains its center
  (best overlap wins). The state key uses the violation's own ``track_id`` when it has one,
  otherwise the matched person's ``track_id``. The alert bbox is the person box when matched.
* ``zone_intrusion``: the bottom-center point of a tracked ``Person`` box lies inside
  ``danger_zone`` (an empty / degenerate polygon disables the rule).

A (track_id, alert_type) key fires once it has been continuously present for
``min_seconds`` (gaps up to ``gap_tolerance_seconds`` are tolerated), then stays quiet for
``cooldown_seconds``. Detections that end up without a track_id are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from factory_safety.core.schemas import (
    AlertType,
    BBox,
    Detection,
    FramePacket,
    SafetyAlert,
    new_id,
)

PERSON_CLASSES = frozenset({"person"})
VIOLATION_CLASSES: dict[str, AlertType] = {
    "no_helmet": AlertType.NO_HELMET,
    "no_vest": AlertType.NO_VEST,
}


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting test. Polygons with fewer than 3 vertices contain nothing."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _area(b: BBox) -> float:
    return max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)


def _intersection(a: BBox, b: BBox) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    return max(0.0, w) * max(0.0, h)


def _contains_point(b: BBox, x: float, y: float) -> bool:
    return b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2


def match_person(violation: Detection, persons: list[Detection]) -> Detection | None:
    """The Person whose box contains the violation box center, with the largest overlap."""
    cx = (violation.bbox.x1 + violation.bbox.x2) / 2
    cy = (violation.bbox.y1 + violation.bbox.y2) / 2
    best: Detection | None = None
    best_key = (-1.0, -1.0)
    for p in persons:
        if not _contains_point(p.bbox, cx, cy):
            continue
        key = (_intersection(violation.bbox, p.bbox), p.conf)
        if key > best_key:
            best, best_key = p, key
    return best


@dataclass
class _TrackState:
    start: datetime
    last_seen: datetime
    last_fired: datetime | None = None


@dataclass
class _Hit:
    bbox: BBox
    conf: float
    source_cls: str


class SafetyRuleEngine:
    def __init__(
        self,
        danger_zone: list[tuple[int, int]],
        min_seconds: float,
        cooldown_seconds: float,
        gap_tolerance_seconds: float = 1.0,
        stale_seconds: float = 120.0,
    ) -> None:
        self.danger_zone = [(float(x), float(y)) for x, y in (danger_zone or [])]
        self.min_seconds = float(min_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.gap_tolerance_seconds = float(gap_tolerance_seconds)
        # State is kept at least as long as the cooldown so pruning never re-arms an alert early.
        self.stale_seconds = max(float(stale_seconds), self.cooldown_seconds, self.gap_tolerance_seconds)
        self._state: dict[tuple[int, AlertType], _TrackState] = {}

    def evaluate(self, pkt: FramePacket, dets: list[Detection]) -> list[SafetyAlert]:
        hits = self._collect_hits(dets)
        alerts: list[SafetyAlert] = []
        for key, hit in hits.items():
            alert = self._update(key, hit, pkt)
            if alert is not None:
                alerts.append(alert)
        self._prune(pkt.ts)
        return alerts

    def reset(self) -> None:
        self._state.clear()

    # -- internals -----------------------------------------------------------

    def _collect_hits(self, dets: list[Detection]) -> dict[tuple[int, AlertType], _Hit]:
        persons = [d for d in dets if d.cls.lower() in PERSON_CLASSES]
        hits: dict[tuple[int, AlertType], _Hit] = {}

        def put(key: tuple[int, AlertType], hit: _Hit) -> None:
            if key not in hits or hit.conf > hits[key].conf:
                hits[key] = hit

        for d in dets:
            alert_type = VIOLATION_CLASSES.get(d.cls.lower())
            if alert_type is None:
                continue
            person = match_person(d, persons)
            # Key by the person's track: person boxes track more stably than small PPE boxes.
            track_id = person.track_id if person and person.track_id is not None else d.track_id
            if track_id is None:
                continue
            put((track_id, alert_type), _Hit(person.bbox if person else d.bbox, d.conf, d.cls))

        if len(self.danger_zone) >= 3:
            for p in persons:
                if p.track_id is None:
                    continue
                foot_x = (p.bbox.x1 + p.bbox.x2) / 2
                if point_in_polygon(foot_x, p.bbox.y2, self.danger_zone):
                    put((p.track_id, AlertType.ZONE_INTRUSION), _Hit(p.bbox, p.conf, p.cls))
        return hits

    def _update(self, key: tuple[int, AlertType], hit: _Hit, pkt: FramePacket) -> SafetyAlert | None:
        now = pkt.ts
        st = self._state.get(key)
        if st is None:
            st = self._state[key] = _TrackState(start=now, last_seen=now)
        elif (now - st.last_seen).total_seconds() > self.gap_tolerance_seconds:
            st.start = now  # gap too long: restart the persistence timer
        st.last_seen = now

        duration = (now - st.start).total_seconds()
        if duration < self.min_seconds:
            return None
        if st.last_fired is not None and (now - st.last_fired).total_seconds() < self.cooldown_seconds:
            return None
        st.last_fired = now
        track_id, alert_type = key
        return SafetyAlert(
            id=new_id(),
            type=alert_type,
            camera_id=pkt.camera_id,
            ts=now,
            track_id=track_id,
            bbox=hit.bbox,
            snapshot_path=None,
            extra={
                "conf": round(hit.conf, 4),
                "duration": round(duration, 3),
                "frame_idx": pkt.frame_idx,
                "source_cls": hit.source_cls,
            },
        )

    def _prune(self, now: datetime) -> None:
        stale = [
            k for k, st in self._state.items() if (now - st.last_seen).total_seconds() > self.stale_seconds
        ]
        for k in stale:
            del self._state[k]


__all__ = ["SafetyRuleEngine", "match_person", "point_in_polygon"]

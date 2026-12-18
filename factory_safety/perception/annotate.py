"""Frame annotation with plain cv2 (no supervision annotators).

``draw(image, dets, zone=None, alerts=None)`` returns an annotated *copy*:
  * danger-zone polygon: semi-transparent red fill + outline
  * boxes with ``cls #track_id conf`` labels; violation classes (no_helmet / no_vest)
    and Persons whose track_id appears in ``alerts`` are drawn red
  * a banner listing the alert types of ``alerts`` (top-left)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from factory_safety.core.schemas import Detection, SafetyAlert

RED = (0, 0, 255)
GREEN = (0, 200, 0)
ORANGE = (0, 165, 255)
GRAY = (200, 200, 200)

VIOLATION_CLASSES = frozenset({"no_helmet", "no_vest"})
CLASS_COLORS = {"Person": GREEN, "helmet": ORANGE, "vest": ORANGE}


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float) -> None:
    th = max(1, int(round(scale * 2)))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    y = max(y, tht + base + 2)
    cv2.rectangle(img, (x, y - tht - base - 2), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)


def draw(
    image: np.ndarray,
    dets: Iterable[Detection],
    zone: Sequence[Sequence[int | float]] | None = None,
    alerts: Iterable[SafetyAlert] | None = None,
    zone_alpha: float = 0.25,
) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(0.4, min(w, h) / 1200)
    thick = max(1, int(round(min(w, h) / 400)))

    if zone is not None and len(zone) >= 3:
        pts = np.asarray(zone, dtype=np.int32).reshape(-1, 1, 2)
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], RED)
        cv2.addWeighted(overlay, zone_alpha, out, 1 - zone_alpha, 0, dst=out)
        cv2.polylines(out, [pts], True, RED, thick, cv2.LINE_AA)

    alerts = list(alerts or [])
    alert_tracks = {a.track_id for a in alerts if a.track_id is not None}

    for d in dets:
        b = d.bbox
        p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
        bad = d.cls in VIOLATION_CLASSES or (d.cls == "Person" and d.track_id in alert_tracks)
        color = RED if bad else CLASS_COLORS.get(d.cls, GRAY)
        cv2.rectangle(out, p1, p2, color, thick + (1 if bad else 0))
        tid = f" #{d.track_id}" if d.track_id is not None else ""
        _label(out, f"{d.cls}{tid} {d.conf:.2f}", p1[0], p1[1], color, scale)

    if alerts:
        text = "ALERT: " + ", ".join(sorted({a.type.value for a in alerts}))
        _label(out, text, 5, int(30 * scale * 2) + 5, RED, scale * 1.2)
    return out


__all__ = ["draw"]

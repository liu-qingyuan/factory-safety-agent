"""Ultralytics YOLO detector adapter.

Class names are normalized to the strings the rule engine uses:
``Person``, ``helmet``, ``no_helmet``, ``vest``, ``no_vest`` (Construction-PPE already
uses exactly these; COCO ``person`` becomes ``Person``). Matching is case-insensitive.

If ``weights`` does not exist (e.g. PPE training not finished yet) the detector falls
back to COCO ``yolo11n.pt`` (``weights/yolo11n.pt`` if present, else ultralytics
auto-download) with a warning: only ``Person`` is produced then, which is enough for
the zone-intrusion chain.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from factory_safety.core.schemas import BBox, Detection

log = logging.getLogger(__name__)

CANONICAL_CLASSES = ("Person", "helmet", "no_helmet", "vest", "no_vest")
DEFAULT_KEEP = frozenset(CANONICAL_CLASSES)
FALLBACK_WEIGHTS = "yolo11n.pt"
_CANON_BY_LOWER = {c.lower(): c for c in CANONICAL_CLASSES}


def canonical_name(name: str) -> str:
    """Map a model class name to the rule-engine spelling (unknown names pass through)."""
    return _CANON_BY_LOWER.get(name.strip().lower(), name)


def resolve_weights(weights: str) -> str:
    if Path(weights).exists():
        return str(weights)
    local = Path(weights).parent / FALLBACK_WEIGHTS
    for cand in (local, Path("weights") / FALLBACK_WEIGHTS):
        if cand.exists():
            log.warning("weights %s not found; falling back to COCO %s (Person only)", weights, cand)
            return str(cand)
    log.warning("weights %s not found; falling back to COCO %s (auto-download, Person only)",
                weights, FALLBACK_WEIGHTS)
    return FALLBACK_WEIGHTS


class UltralyticsDetector:
    def __init__(
        self,
        weights: str,
        device: str = "cpu",
        conf: float = 0.35,
        imgsz: int = 640,
        classes: Iterable[int | str] | None = None,
        keep_classes: Iterable[str] | None = DEFAULT_KEEP,
    ) -> None:
        from ultralytics import YOLO  # lazy: heavy import

        self.weights = resolve_weights(weights)
        self.is_fallback = self.weights != str(weights)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(self.weights)
        names = self.model.names  # {idx: name}
        self.names: dict[int, str] = {int(i): canonical_name(n) for i, n in names.items()}
        self.keep_classes = frozenset(keep_classes) if keep_classes is not None else None
        self.classes = self._class_indices(classes)

    def _class_indices(self, classes: Iterable[int | str] | None) -> list[int] | None:
        """Ultralytics ``classes=`` filter. Defaults to the indices of keep_classes."""
        if classes is None:
            if self.keep_classes is None:
                return None
            idx = [i for i, n in self.names.items() if n in self.keep_classes]
            return idx or None
        by_name = {n.lower(): i for i, n in self.names.items()}
        out = []
        for c in classes:
            if isinstance(c, str):
                if c.lower() not in by_name:
                    raise ValueError(f"class {c!r} not in model classes {sorted(self.names.values())}")
                out.append(by_name[c.lower()])
            else:
                out.append(int(c))
        return out

    def detect(self, image: np.ndarray) -> list[Detection]:
        res = self.model.predict(
            image, conf=self.conf, imgsz=self.imgsz, device=self.device,
            classes=self.classes, verbose=False,
        )[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        dets: list[Detection] = []
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            name = self.names.get(int(k), str(k))
            if self.keep_classes is not None and name not in self.keep_classes:
                continue
            dets.append(Detection(bbox=BBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                                  cls=name, conf=float(c)))
        return dets


__all__ = ["CANONICAL_CLASSES", "UltralyticsDetector", "canonical_name"]

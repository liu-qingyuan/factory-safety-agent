"""Face attendance: InsightFace adapter + pure-numpy embedding gallery.

``FaceGallery`` holds the matching logic (cosine similarity over L2-normalized
embeddings, save/load) and needs no model. ``InsightFaceRecognizer`` wraps an
*embedder* (image -> [(embedding, BBox)]); by default the embedder is an
InsightFace ``FaceAnalysis`` pack loaded lazily on first use, but tests can
inject any callable.

Storage layout under ``db_dir``: ``embeddings.npz`` (ids + matrix) and
``employees.json`` ({employee_id: name}).

Model packs download from GitHub releases into ``~/.insightface/models`` on
first use; override with the ``root`` kwarg or the ``INSIGHTFACE_HOME`` env var.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from factory_safety.core.schemas import BBox

Embedder = Callable[[np.ndarray], list[tuple[np.ndarray, BBox]]]

_EMB_FILE = "embeddings.npz"
_NAMES_FILE = "employees.json"


def _l2norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("zero-length embedding")
    return v / n


def _bbox_area(b: BBox) -> float:
    return max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)


class FaceGallery:
    """In-memory gallery of one normalized embedding per employee."""

    def __init__(self) -> None:
        self._emb: dict[str, np.ndarray] = {}
        self._names: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._emb)

    def __contains__(self, employee_id: object) -> bool:
        return employee_id in self._emb

    def add(self, employee_id: str, name: str, embeddings: list[np.ndarray] | np.ndarray) -> None:
        """Average the L2-normalized embeddings (re-normalized) and store/replace."""
        vecs = [_l2norm(e) for e in (embeddings if isinstance(embeddings, list) else [embeddings])]
        if not vecs:
            raise ValueError("no embeddings")
        self._emb[employee_id] = _l2norm(np.mean(vecs, axis=0))
        self._names[employee_id] = name

    def remove(self, employee_id: str) -> bool:
        self._names.pop(employee_id, None)
        return self._emb.pop(employee_id, None) is not None

    def employees(self) -> dict[str, str]:
        return dict(self._names)

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[str, float] | None:
        """Best (employee_id, cosine similarity) if similarity >= threshold, else None."""
        if not self._emb:
            return None
        ids = list(self._emb)
        sims = np.stack([self._emb[i] for i in ids]) @ _l2norm(embedding)
        k = int(np.argmax(sims))
        sim = float(sims[k])
        return (ids[k], sim) if sim >= threshold else None

    def save(self, db_dir: str | os.PathLike) -> None:
        d = Path(db_dir)
        d.mkdir(parents=True, exist_ok=True)
        ids = list(self._emb)
        dim = next(iter(self._emb.values())).shape[0] if ids else 0
        mat = np.stack([self._emb[i] for i in ids]) if ids else np.zeros((0, dim), np.float32)
        np.savez(d / _EMB_FILE, ids=np.array(ids, dtype=str), embeddings=mat)
        (d / _NAMES_FILE).write_text(
            json.dumps(self._names, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, db_dir: str | os.PathLike) -> FaceGallery:
        """Load from ``db_dir``; an empty gallery if nothing is stored yet."""
        g = cls()
        d = Path(db_dir)
        if not (d / _EMB_FILE).exists():
            return g
        with np.load(d / _EMB_FILE) as z:
            ids = [str(i) for i in z["ids"]]
            mat = z["embeddings"].astype(np.float32)
        names = {}
        if (d / _NAMES_FILE).exists():
            names = json.loads((d / _NAMES_FILE).read_text(encoding="utf-8"))
        for i, row in zip(ids, mat, strict=True):
            g._emb[i] = row
            g._names[i] = names.get(i, i)
        return g


class InsightFaceRecognizer:
    """FaceRecognizer backed by an InsightFace model pack (CPU by default)."""

    def __init__(
        self,
        db_dir: str,
        threshold: float,
        model_name: str = "buffalo_s",
        det_size: tuple[int, int] = (640, 640),
        root: str | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_dir = db_dir
        self.threshold = threshold
        self.model_name = model_name
        self.det_size = det_size
        self.root = root or os.environ.get("INSIGHTFACE_HOME") or "~/.insightface"
        self._embedder = embedder
        self.gallery = FaceGallery.load(db_dir)

    # --- model -----------------------------------------------------------
    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            from insightface.app import FaceAnalysis  # heavy; lazy

            app = FaceAnalysis(
                name=self.model_name,
                root=os.path.expanduser(self.root),
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=self.det_size)

            def embed(image: np.ndarray) -> list[tuple[np.ndarray, BBox]]:
                out = []
                for f in app.get(image):
                    x1, y1, x2, y2 = (float(v) for v in f.bbox)
                    out.append((f.normed_embedding, BBox(x1=x1, y1=y1, x2=x2, y2=y2)))
                return out

            self._embedder = embed
        return self._embedder

    # --- FaceRecognizer --------------------------------------------------
    def register(self, employee_id: str, name: str, images: list[np.ndarray]) -> None:
        """Enroll from the largest face of each image; ValueError if none found."""
        embed = self._get_embedder()
        vecs = []
        for img in images:
            faces = embed(img)
            if faces:
                vecs.append(max(faces, key=lambda fb: _bbox_area(fb[1]))[0])
        if not vecs:
            raise ValueError(f"no face found in any of {len(images)} image(s) for {employee_id}")
        self.gallery.add(employee_id, name, vecs)
        self.gallery.save(self.db_dir)

    def identify(self, image: np.ndarray) -> list[tuple[str, float, BBox]]:
        """(employee_id, similarity, bbox) for each face matching >= threshold."""
        if len(self.gallery) == 0:
            return []
        out = []
        for emb, bbox in self._get_embedder()(image):
            m = self.gallery.match(emb, self.threshold)
            if m is not None:
                out.append((m[0], m[1], bbox))
        return out

    # --- management ------------------------------------------------------
    def list_employees(self) -> dict[str, str]:
        """{employee_id: name}."""
        return self.gallery.employees()

    def remove(self, employee_id: str) -> bool:
        removed = self.gallery.remove(employee_id)
        if removed:
            self.gallery.save(self.db_dir)
        return removed


__all__ = ["Embedder", "FaceGallery", "InsightFaceRecognizer"]

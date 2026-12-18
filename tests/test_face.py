"""Face gallery + recognizer tests with a fake embedder (no model, no network)."""

import numpy as np
import pytest

from factory_safety.core.interfaces import FaceRecognizer
from factory_safety.core.schemas import BBox
from factory_safety.perception.face import FaceGallery, InsightFaceRecognizer


def unit(*v):
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


A = unit(1, 0, 0, 0)
B = unit(0, 1, 0, 0)
C = unit(0, 0, 1, 0)


def box(x1, y1, x2, y2):
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2)


# --- FaceGallery -----------------------------------------------------------


def test_gallery_match_best_and_threshold():
    g = FaceGallery()
    g.add("E1", "Alice", [A])
    g.add("E2", "Bob", [B])
    eid, sim = g.match(unit(0.9, 0.1, 0, 0), threshold=0.5)
    assert eid == "E1" and sim == pytest.approx(0.9 / np.hypot(0.9, 0.1), abs=1e-5)
    assert g.match(C, threshold=0.5) is None
    assert g.match(unit(1, 1, 0, 0), threshold=0.7) is not None  # sim ~0.707
    assert g.match(unit(1, 1, 0, 0), threshold=0.71) is None


def test_gallery_normalizes_and_averages():
    g = FaceGallery()
    g.add("E1", "Alice", [A * 5, unit(1, 0.2, 0, 0) * 3])
    _, sim = g.match(A, threshold=0.0)
    assert 0.98 < sim < 1.0
    _, sim = g.match(A * 10, threshold=0.0)  # query scale does not matter
    assert sim <= 1.0 + 1e-6


def test_gallery_empty_and_remove():
    g = FaceGallery()
    assert g.match(A, 0.0) is None
    g.add("E1", "Alice", [A])
    assert g.remove("E1") is True and g.remove("E1") is False
    assert len(g) == 0 and g.employees() == {}


def test_gallery_save_load_roundtrip(tmp_path):
    g = FaceGallery()
    g.add("E1", "张三", [A])
    g.add("E2", "Bob", [B])
    g.save(tmp_path)
    g2 = FaceGallery.load(tmp_path)
    assert g2.employees() == {"E1": "张三", "E2": "Bob"}
    assert g2.match(B, 0.9)[0] == "E2"
    assert len(FaceGallery.load(tmp_path / "missing")) == 0


def test_gallery_save_empty(tmp_path):
    FaceGallery().save(tmp_path)
    assert len(FaceGallery.load(tmp_path)) == 0


# --- InsightFaceRecognizer with fake embedder --------------------------------


class FakeEmbedder:
    """Image is a key: images[0,0,0] selects a scripted face list."""

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        return self.script[int(image[0, 0, 0])]


def img(key):
    a = np.zeros((4, 4, 3), np.uint8)
    a[0, 0, 0] = key
    return a


@pytest.fixture
def script():
    return {
        0: [],  # no face
        1: [(A, box(0, 0, 100, 100)), (B, box(0, 0, 10, 10))],  # largest = A
        2: [(unit(1, 0.1, 0, 0), box(0, 0, 50, 50))],
        3: [(B, box(10, 10, 20, 20)), (unit(0.95, 0.05, 0, 0), box(30, 30, 60, 60)), (C, box(70, 70, 90, 90))],
    }


def test_recognizer_satisfies_protocol(tmp_path, script):
    rec = InsightFaceRecognizer(str(tmp_path), 0.5, embedder=FakeEmbedder(script))
    assert isinstance(rec, FaceRecognizer)


def test_register_uses_largest_face_and_identifies(tmp_path, script):
    rec = InsightFaceRecognizer(str(tmp_path), 0.5, embedder=FakeEmbedder(script))
    rec.register("E1", "Alice", [img(1), img(0), img(2)])
    res = rec.identify(img(3))
    assert len(res) == 1
    eid, sim, bbox = res[0]
    assert eid == "E1" and sim > 0.9 and bbox == box(30, 30, 60, 60)


def test_register_no_face_raises(tmp_path, script):
    rec = InsightFaceRecognizer(str(tmp_path), 0.5, embedder=FakeEmbedder(script))
    with pytest.raises(ValueError):
        rec.register("E1", "Alice", [img(0)])
    assert rec.list_employees() == {}


def test_persistence_list_and_remove(tmp_path, script):
    rec = InsightFaceRecognizer(str(tmp_path), 0.5, embedder=FakeEmbedder(script))
    rec.register("E1", "Alice", [img(1)])
    rec2 = InsightFaceRecognizer(str(tmp_path), 0.5, embedder=FakeEmbedder(script))
    assert rec2.list_employees() == {"E1": "Alice"}
    assert rec2.identify(img(1))[0][0] == "E1"
    assert rec2.remove("E1") is True and rec2.remove("E1") is False
    assert InsightFaceRecognizer(str(tmp_path), 0.5, embedder=FakeEmbedder(script)).list_employees() == {}


def test_identify_empty_gallery_skips_embedder(tmp_path, script):
    fake = FakeEmbedder(script)
    rec = InsightFaceRecognizer(str(tmp_path), 0.5, embedder=fake)
    assert rec.identify(img(3)) == []
    assert fake.calls == 0


def test_constructor_is_lazy_no_model(tmp_path):
    # Default embedder must not load insightface at construction time.
    rec = InsightFaceRecognizer(db_dir=str(tmp_path), threshold=0.45)
    assert rec._embedder is None and rec.model_name == "buffalo_s"
    assert rec.identify(img(1)) == []  # empty gallery: still no model load
    assert rec._embedder is None


def test_register_faces_folder_name_parsing():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "register_faces.py"
    spec = importlib.util.spec_from_file_location("register_faces", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_folder_name("E001_张三") == ("E001", "张三")
    assert mod.parse_folder_name("E002_Li_Si") == ("E002", "Li_Si")
    assert mod.parse_folder_name("E003") == ("E003", "E003")

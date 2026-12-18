from pathlib import Path

import pytest

from factory_safety.perception.yolo_detector import canonical_name

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "yolo11n.pt"
VAL_DIR = ROOT / "datasets" / "construction-ppe" / "images" / "val"


def test_canonical_name():
    assert canonical_name("person") == "Person"
    assert canonical_name("Person") == "Person"
    assert canonical_name("NO_HELMET") == "no_helmet"
    assert canonical_name("forklift") == "forklift"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="weights/yolo11n.pt missing (run scripts/download_assets.py)")
def test_coco_detector_finds_people():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("ultralytics")
    from factory_safety.core.interfaces import Detector
    from factory_safety.perception.yolo_detector import UltralyticsDetector

    det = UltralyticsDetector(str(WEIGHTS), conf=0.25)
    assert isinstance(det, Detector)
    imgs = sorted(VAL_DIR.glob("*.jpg"))[:5] if VAL_DIR.is_dir() else []
    if not imgs:
        pytest.skip("Construction-PPE val images missing")
    dets = [d for p in imgs for d in det.detect(cv2.imread(str(p)))]
    assert dets, "expected at least one Person in 5 construction images"
    assert {d.cls for d in dets} == {"Person"}  # COCO weights keep only person
    assert all(d.track_id is None and 0 < d.conf <= 1 for d in dets)

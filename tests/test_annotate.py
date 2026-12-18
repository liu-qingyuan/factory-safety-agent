from datetime import datetime, timezone

import numpy as np

from factory_safety.core.schemas import AlertType, BBox, Detection, SafetyAlert
from factory_safety.perception.annotate import draw


def det(cls, x1, y1, x2, y2, tid=None):
    return Detection(bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2), cls=cls, conf=0.9, track_id=tid)


def test_draw_returns_copy_with_boxes_and_zone():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    out = draw(img, [det("Person", 10, 40, 60, 200, 1)], zone=[(200, 100), (300, 100), (300, 230), (200, 230)])
    assert out.shape == img.shape and out is not img
    assert img.sum() == 0  # input untouched
    # zone interior is tinted red (BGR) but not opaque
    b, g, r = out[200, 250]
    assert r > 0 and r < 255 and b == 0 and g == 0
    # person box outline is green
    assert tuple(out[150, 10]) == (0, 200, 0)


def test_violation_and_alerted_person_are_red():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    alert = SafetyAlert(id="a", type=AlertType.ZONE_INTRUSION, camera_id="cam0",
                        ts=datetime.now(timezone.utc), track_id=7, bbox=None, snapshot_path=None)
    out = draw(img, [det("no_helmet", 100, 60, 140, 100), det("Person", 200, 60, 260, 220, 7)], alerts=[alert])
    assert tuple(out[80, 100]) == (0, 0, 255)
    assert tuple(out[150, 200]) == (0, 0, 255)


def test_no_dets_no_zone_is_identity():
    img = np.random.default_rng(0).integers(0, 255, (50, 60, 3), dtype=np.uint8)
    assert np.array_equal(draw(img, []), img)

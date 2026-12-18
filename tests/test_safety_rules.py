from datetime import datetime, timedelta

from factory_safety.core.interfaces import RuleEngine
from factory_safety.core.schemas import AlertType, BBox, Detection, FramePacket
from factory_safety.rules.safety_rules import SafetyRuleEngine, match_person, point_in_polygon

T0 = datetime(2026, 12, 18, 10, 0, 0)
ZONE = [(100, 400), (600, 400), (600, 700), (100, 700)]


def pkt(t: float, idx: int = 0) -> FramePacket:
    return FramePacket(camera_id="cam1", frame_idx=idx, ts=T0 + timedelta(seconds=t))


def person(x1, y1, x2, y2, tid=None, conf=0.9):
    return Detection(bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2), cls="Person", conf=conf, track_id=tid)


def det(cls, x1, y1, x2, y2, tid=None, conf=0.8):
    return Detection(bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2), cls=cls, conf=conf, track_id=tid)


def engine(**kw):
    kw.setdefault("danger_zone", [])
    kw.setdefault("min_seconds", 1.5)
    kw.setdefault("cooldown_seconds", 30.0)
    return SafetyRuleEngine(**kw)


def run(eng, frames):
    """frames: list of (t, dets). Returns list of (t, alerts)."""
    return [(t, eng.evaluate(pkt(t, i), dets)) for i, (t, dets) in enumerate(frames)]


def fired_times(results):
    return [t for t, alerts in results if alerts]


def test_protocol():
    assert isinstance(engine(), RuleEngine)


def test_point_in_polygon():
    assert point_in_polygon(300, 500, ZONE)
    assert not point_in_polygon(50, 500, ZONE)
    assert not point_in_polygon(300, 300, ZONE)
    tri = [(0, 0), (10, 0), (0, 10)]
    assert point_in_polygon(2, 2, tri)
    assert not point_in_polygon(8, 8, tri)
    assert not point_in_polygon(1, 1, [])
    assert not point_in_polygon(1, 1, [(0, 0), (5, 5)])


def test_no_helmet_fires_after_min_seconds():
    eng = engine()
    frames = [(t / 10, [person(0, 0, 100, 300, tid=1), det("no_helmet", 30, 0, 70, 40)]) for t in range(0, 21)]
    res = run(eng, frames)
    assert fired_times(res) == [1.5]
    alert = dict(res)[1.5][0]
    assert alert.type == AlertType.NO_HELMET
    assert alert.track_id == 1
    assert alert.camera_id == "cam1"
    assert alert.ts == T0 + timedelta(seconds=1.5)
    assert alert.bbox == BBox(x1=0, y1=0, x2=100, y2=300)  # person box
    assert alert.snapshot_path is None
    assert alert.extra["duration"] >= 1.5
    assert alert.extra["conf"] == 0.8


def test_not_fired_below_min_seconds():
    eng = engine()
    frames = [(t / 10, [person(0, 0, 100, 300, tid=1), det("no_vest", 20, 100, 80, 200)]) for t in range(0, 14)]
    assert fired_times(run(eng, frames)) == []


def test_brief_gap_tolerated():
    eng = engine()
    d = [person(0, 0, 100, 300, tid=1), det("no_helmet", 30, 0, 70, 40)]
    frames = [(0.0, d), (0.5, d), (1.2, [person(0, 0, 100, 300, tid=1)]), (1.4, d), (1.6, d)]
    assert fired_times(run(eng, frames)) == [1.6]


def test_long_gap_resets_timer():
    eng = engine()
    d = [person(0, 0, 100, 300, tid=1), det("no_helmet", 30, 0, 70, 40)]
    frames = [(0.0, d), (1.0, d), (2.5, d), (3.5, d), (4.0, d)]
    # 1.0 -> 2.5 is a 1.5s gap (> 1.0 tolerance): timer restarts at 2.5, fires at 4.0
    assert fired_times(run(eng, frames)) == [4.0]


def test_gap_tolerance_kwarg():
    eng = engine(gap_tolerance_seconds=2.0)
    d = [person(0, 0, 100, 300, tid=1), det("no_helmet", 30, 0, 70, 40)]
    assert fired_times(run(eng, [(0.0, d), (1.0, d), (2.5, d)])) == [2.5]


def test_cooldown():
    eng = engine(min_seconds=1.0, cooldown_seconds=10.0)
    d = [person(0, 0, 100, 300, tid=1), det("no_helmet", 30, 0, 70, 40)]
    frames = [(t * 0.5, d) for t in range(0, 41)]  # 0 .. 20s
    assert fired_times(run(eng, frames)) == [1.0, 11.0]


def test_independent_keys_per_track_and_type():
    eng = engine(min_seconds=0.0)
    dets = [
        person(0, 0, 100, 300, tid=1),
        person(200, 0, 300, 300, tid=2),
        det("no_helmet", 30, 0, 70, 40),
        det("no_vest", 30, 100, 70, 200),
        det("no_helmet", 230, 0, 270, 40),
    ]
    alerts = eng.evaluate(pkt(0), dets)
    assert sorted((a.track_id, a.type.value) for a in alerts) == [
        (1, "no_helmet"),
        (1, "no_vest"),
        (2, "no_helmet"),
    ]


def test_person_association_best_overlap():
    v = det("no_helmet", 90, 0, 130, 40)  # center (110, 20)
    small = person(0, 0, 112, 300, tid=1)
    big = person(80, 0, 300, 300, tid=2)
    far = person(400, 0, 500, 300, tid=3)
    assert match_person(v, [small, big, far]).track_id == 2
    assert match_person(v, [far]) is None


def test_person_track_id_preferred_over_violation_track():
    eng = engine(min_seconds=0.0)
    alerts = eng.evaluate(pkt(0), [person(0, 0, 100, 300, tid=1), det("no_helmet", 30, 0, 70, 40, tid=7)])
    assert [a.track_id for a in alerts] == [1]
    assert alerts[0].bbox == BBox(x1=0, y1=0, x2=100, y2=300)


def test_unmatched_violation_uses_own_track_or_is_ignored():
    eng = engine(min_seconds=0.0)
    assert eng.evaluate(pkt(0), [det("no_helmet", 30, 0, 70, 40)]) == []  # no track at all
    assert eng.evaluate(pkt(0.1), [person(0, 0, 100, 300), det("no_helmet", 30, 0, 70, 40)]) == []
    alerts = eng.evaluate(pkt(0.2), [det("no_helmet", 30, 0, 70, 40, tid=5)])
    assert [(a.track_id, a.bbox) for a in alerts] == [(5, BBox(x1=30, y1=0, x2=70, y2=40))]


def test_helmet_and_vest_classes_do_not_alert():
    eng = engine(min_seconds=0.0)
    assert eng.evaluate(pkt(0), [person(0, 0, 100, 300, tid=1), det("helmet", 30, 0, 70, 40), det("vest", 30, 100, 70, 200)]) == []


def test_zone_intrusion_bottom_center():
    eng = engine(danger_zone=ZONE, min_seconds=1.0)
    inside = person(250, 300, 350, 500, tid=4)  # foot (300, 500) inside
    res = run(eng, [(t / 2, [inside]) for t in range(0, 5)])
    assert fired_times(res) == [1.0]
    a = dict(res)[1.0][0]
    assert a.type == AlertType.ZONE_INTRUSION and a.track_id == 4 and a.bbox == inside.bbox


def test_zone_outside_when_only_head_inside():
    eng = engine(danger_zone=ZONE, min_seconds=0.0)
    # box overlaps the zone but the foot point (300, 390) is above it
    assert eng.evaluate(pkt(0), [person(250, 100, 350, 390, tid=1)]) == []
    # foot left of the zone
    assert eng.evaluate(pkt(0.1), [person(0, 450, 80, 600, tid=2)]) == []


def test_zone_lowercase_person_class():
    eng = engine(danger_zone=ZONE, min_seconds=0.0)
    d = Detection(bbox=BBox(x1=250, y1=300, x2=350, y2=500), cls="person", conf=0.9, track_id=9)
    assert [a.type for a in eng.evaluate(pkt(0), [d])] == [AlertType.ZONE_INTRUSION]


def test_empty_zone_disables_rule():
    eng = engine(danger_zone=[], min_seconds=0.0)
    assert eng.evaluate(pkt(0), [person(250, 300, 350, 500, tid=4)]) == []


def test_zone_untracked_person_ignored():
    eng = engine(danger_zone=ZONE, min_seconds=0.0)
    assert eng.evaluate(pkt(0), [person(250, 300, 350, 500)]) == []


def test_stale_state_pruned():
    eng = engine(min_seconds=0.0, cooldown_seconds=5.0, stale_seconds=10.0)
    d = [det("no_helmet", 30, 0, 70, 40, tid=1)]
    assert len(eng.evaluate(pkt(0), d)) == 1
    eng.evaluate(pkt(5), [])
    assert len(eng._state) == 1
    eng.evaluate(pkt(20), [])
    assert eng._state == {}

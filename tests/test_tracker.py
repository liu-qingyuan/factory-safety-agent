from factory_safety.core.schemas import BBox, Detection
from factory_safety.core.interfaces import Tracker
from factory_safety.perception.tracker import SupervisionByteTrack


def det(x, y, cls="Person", conf=0.9, w=50, h=100):
    return Detection(bbox=BBox(x1=x, y1=y, x2=x + w, y2=y + h), cls=cls, conf=conf)


def frame(f):
    return [
        det(10 + 6 * f, 20),            # A moves right
        det(400 - 6 * f, 60),           # B moves left
        det(20 + 6 * f, 20, "helmet", 0.8, 30, 20),
    ]


def test_satisfies_protocol():
    assert isinstance(SupervisionByteTrack(), Tracker)


def test_stable_ids_across_frames():
    t = SupervisionByteTrack(frame_rate=25)
    ids = [[d.track_id for d in t.update(frame(f))] for f in range(10)]
    assert all(None not in row for row in ids)
    assert all(row == ids[0] for row in ids)
    assert len(set(ids[0])) == 3  # unique across classes too


def test_preserves_input_order_and_fields():
    t = SupervisionByteTrack()
    dets = frame(0)
    out = t.update(dets)
    assert [d.cls for d in out] == [d.cls for d in dets]
    assert [d.bbox for d in out] == [d.bbox for d in dets]
    assert all(d.track_id is None for d in dets)  # inputs not mutated


def test_reacquires_after_short_gap():
    t = SupervisionByteTrack()
    first = [d.track_id for d in t.update(frame(0))]
    for f in range(1, 4):
        t.update(frame(f))
    gap = t.update([frame(4)[0], frame(4)[2]])  # B missing for one frame
    assert [d.track_id for d in gap] == [first[0], first[2]]
    back = t.update(frame(5))
    assert [d.track_id for d in back] == first


def test_new_object_gets_new_id_after_confirmation():
    t = SupervisionByteTrack()
    for f in range(3):
        t.update(frame(f))
    newcomer = det(800, 300)
    out1 = t.update(frame(3) + [newcomer])
    out2 = t.update(frame(4) + [newcomer])
    assert out1[-1].track_id is None  # unconfirmed on its first frame
    assert out2[-1].track_id is not None
    assert out2[-1].track_id not in {d.track_id for d in out2[:-1]}


def test_empty_frames():
    t = SupervisionByteTrack()
    assert t.update([]) == []
    t.update(frame(0))
    assert t.update([]) == []

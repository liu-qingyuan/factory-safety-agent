import threading
from datetime import date, datetime, timedelta

import pytest

from factory_safety.core.interfaces import EventStore
from factory_safety.core.schemas import (
    AlertType,
    AttendanceRecord,
    BBox,
    ReviewStatus,
    SafetyAlert,
    SensorReading,
    new_id,
)
from factory_safety.store.sqlite_store import SqliteEventStore

T0 = datetime(2026, 12, 18, 10, 0, 0)


def alert(t=0.0, type=AlertType.NO_HELMET, **kw):
    kw.setdefault("bbox", BBox(x1=1, y1=2.5, x2=3, y2=4))
    return SafetyAlert(
        id=new_id(),
        type=type,
        camera_id="cam0",
        ts=T0 + timedelta(seconds=t),
        track_id=kw.pop("track_id", 3),
        snapshot_path=kw.pop("snapshot_path", "outputs/snapshots/x.jpg"),
        extra=kw.pop("extra", {"conf": 0.9, "note": "中文"}),
        **kw,
    )


@pytest.fixture
def store():
    s = SqliteEventStore(":memory:")
    yield s
    s.close()


def test_protocol(store):
    assert isinstance(store, EventStore)


def test_file_db_creates_parent_dirs_and_persists(tmp_path):
    path = tmp_path / "a" / "b" / "f.db"
    s = SqliteEventStore(str(path))
    a = alert()
    s.add_alert(a)
    s.close()
    assert path.exists()
    assert SqliteEventStore(str(path)).get_alert(a.id) == a


def test_alert_round_trip(store):
    a = alert()
    store.add_alert(a)
    assert store.get_alert(a.id) == a
    assert store.get_alert("missing") is None
    b = alert(type=AlertType.ENV_THRESHOLD, bbox=None, track_id=None, snapshot_path=None)
    store.add_alert(b)
    assert store.get_alert(b.id) == b


def test_update_review(store):
    a = alert()
    store.add_alert(a)
    store.update_review(a.id, ReviewStatus.CONFIRMED, "工人未戴安全帽")
    got = store.get_alert(a.id)
    assert got.review_status == ReviewStatus.CONFIRMED and got.review_note == "工人未戴安全帽"
    store.update_review(a.id, ReviewStatus.SKIPPED, None)
    assert store.get_alert(a.id).review_note is None


def test_update_snapshot(store):
    a = alert(snapshot_path=None)
    store.add_alert(a)
    store.update_snapshot(a.id, "s.jpg")
    assert store.get_alert(a.id).snapshot_path == "s.jpg"


def test_query_alerts_range_type_order(store):
    alerts = [alert(5), alert(0), alert(10, type=AlertType.ZONE_INTRUSION), alert(0.5)]
    for a in alerts:
        store.add_alert(a)
    got = store.query_alerts(T0, T0 + timedelta(seconds=10))  # end exclusive
    assert [a.ts for a in got] == [T0, T0 + timedelta(seconds=0.5), T0 + timedelta(seconds=5)]
    got = store.query_alerts(T0 + timedelta(seconds=5), T0 + timedelta(seconds=11))  # start inclusive
    assert len(got) == 2
    z = store.query_alerts(T0, T0 + timedelta(hours=1), type=AlertType.ZONE_INTRUSION)
    assert [a.type for a in z] == [AlertType.ZONE_INTRUSION]


def test_count_and_list_alerts(store):
    for t in range(5):
        store.add_alert(alert(t, type=AlertType.NO_VEST if t % 2 else AlertType.NO_HELMET))
    end = T0 + timedelta(seconds=4)
    assert store.count_alerts(T0, end) == 4
    assert store.count_alerts(T0, end, type=AlertType.NO_VEST) == 2
    newest = store.list_alerts(limit=2)
    assert [a.ts for a in newest] == [T0 + timedelta(seconds=4), T0 + timedelta(seconds=3)]
    assert [a.ts for a in store.list_alerts(limit=2, offset=4)] == [T0]


def test_attendance_by_day(store):
    def rec(ts, eid="E1", late=False):
        return AttendanceRecord(id=new_id(), employee_id=eid, name="张三", ts=ts, camera_id="cam0", similarity=0.61, is_late=late)

    day = date(2026, 12, 18)
    r1 = rec(datetime(2026, 12, 18, 9, 5), late=True)
    r2 = rec(datetime(2026, 12, 18, 0, 0), eid="E2")
    r3 = rec(datetime(2026, 12, 19, 0, 0), eid="E3")
    r4 = rec(datetime(2026, 12, 17, 23, 59, 59, 999999), eid="E4")
    for r in (r1, r2, r3, r4):
        store.add_attendance(r)
    assert store.query_attendance(day) == [r2, r1]
    assert store.query_attendance(date(2026, 12, 20)) == []


def test_readings(store):
    def rd(sensor, metric, v, t):
        return SensorReading(sensor_id=sensor, metric=metric, value=v, unit="u", ts=T0 + timedelta(seconds=t))

    rs = [rd("s1", "co", 1, 0), rd("s1", "co", 2, 10), rd("s1", "dust", 3, 5), rd("s2", "co", 4, 1), rd("s1", "co", 0.5, 3)]
    for r in rs:
        store.add_reading(r)
    got = store.query_readings(T0, T0 + timedelta(seconds=10))
    assert [r.value for r in got] == [1, 4, 0.5, 3]
    assert [r.value for r in store.query_readings(T0, T0 + timedelta(seconds=11), sensor_id="s1")] == [1, 0.5, 3, 2]
    latest = store.latest_readings()
    assert [(r.sensor_id, r.metric, r.value) for r in latest] == [("s1", "co", 2), ("s1", "dust", 3), ("s2", "co", 4)]


def test_concurrent_writes(store):
    def worker(k):
        for i in range(50):
            store.add_alert(alert(k * 100 + i))

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.count_alerts(T0, T0 + timedelta(days=1)) == 200

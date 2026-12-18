from datetime import date, datetime, time

from factory_safety.rules.attendance import AttendanceService
from factory_safety.store.sqlite_store import SqliteEventStore

DAY = date(2026, 12, 18)


def at(h, m, s=0, day=DAY):
    return datetime.combine(day, time(h, m, s))


def make(**kw):
    store = SqliteEventStore(":memory:")
    return store, AttendanceService(store, work_start_time=time(9, 0), **kw)


def test_first_checkin_recorded_and_on_time():
    store, svc = make()
    r = svc.on_identified("E1", "张三", 0.8, at(8, 55))
    assert r is not None and r.employee_id == "E1" and r.name == "张三"
    assert r.is_late is False and r.camera_id == "cam0" and r.similarity == 0.8
    assert store.query_attendance(DAY) == [r]


def test_late_judgment():
    _, svc = make()
    assert svc.on_identified("E1", "a", 0.7, at(9, 0)).is_late is False  # exactly on time
    assert svc.on_identified("E2", "b", 0.7, at(9, 0, 1)).is_late is True


def test_dedupe_same_day():
    store, svc = make(dedupe_seconds=0)
    assert svc.on_identified("E1", "a", 0.7, at(8, 0)) is not None
    assert svc.on_identified("E1", "a", 0.9, at(8, 0, 1)) is None
    assert svc.on_identified("E1", "a", 0.9, at(13, 0)) is None
    assert len(store.query_attendance(DAY)) == 1


def test_dedupe_window_short_circuits():
    _, svc = make(dedupe_seconds=60)
    assert svc.on_identified("E1", "a", 0.7, at(8, 0)) is not None
    assert svc.on_identified("E1", "a", 0.7, at(8, 0, 30)) is None


def test_new_day_records_again():
    store, svc = make()
    svc.on_identified("E1", "a", 0.7, at(8, 0))
    nxt = date(2026, 12, 19)
    r = svc.on_identified("E1", "a", 0.7, at(9, 30, day=nxt))
    assert r is not None and r.is_late
    assert len(store.query_attendance(nxt)) == 1


def test_dedupe_uses_store_across_restarts():
    store, svc = make()
    svc.on_identified("E1", "a", 0.7, at(8, 0))
    svc2 = AttendanceService(store, time(9, 0))
    assert svc2.on_identified("E1", "a", 0.7, at(10, 0)) is None
    assert len(store.query_attendance(DAY)) == 1


def test_camera_override():
    _, svc = make()
    svc.on_identified("E3", "c", 0.7, at(9, 45), camera_id="gate")
    svc.on_identified("E1", "a", 0.7, at(8, 50))
    svc.on_identified("E2", "b", 0.7, at(9, 10))
    late = sorted((r for r in svc.store.query_attendance(DAY) if r.is_late), key=lambda r: r.ts)
    assert [r.employee_id for r in late] == ["E2", "E3"]
    assert late[1].camera_id == "gate"

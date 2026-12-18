"""AttendanceService: turn face identifications into first-check-in-of-the-day records.

Pure Python. Only the first identification of an employee per calendar day (by ``ts.date()``)
becomes an ``AttendanceRecord``; ``is_late`` is ``ts.time() > work_start_time``.
"""

from __future__ import annotations

from datetime import date, datetime, time

from factory_safety.core.interfaces import EventStore
from factory_safety.core.schemas import AttendanceRecord, new_id


class AttendanceService:
    def __init__(
        self,
        store: EventStore,
        work_start_time: time,
        camera_id: str = "cam0",
        dedupe_seconds: float = 60.0,
    ) -> None:
        """``dedupe_seconds``: repeated identifications of one employee within this window
        are dropped without consulting the store (the face recognizer fires every frame)."""
        self.store = store
        self.work_start_time = work_start_time
        self.camera_id = camera_id
        self.dedupe_seconds = float(dedupe_seconds)
        self._checked_in: dict[date, set[str]] = {}
        self._last_seen: dict[str, datetime] = {}

    def on_identified(
        self,
        employee_id: str,
        name: str,
        similarity: float,
        ts: datetime,
        camera_id: str | None = None,
    ) -> AttendanceRecord | None:
        """Record a check-in if this is the employee's first one today; otherwise None."""
        last = self._last_seen.get(employee_id)
        self._last_seen[employee_id] = ts
        if last is not None and last.date() == ts.date() and abs((ts - last).total_seconds()) < self.dedupe_seconds:
            return None

        day = ts.date()
        seen = self._day_cache(day)
        if employee_id in seen:
            return None

        record = AttendanceRecord(
            id=new_id(),
            employee_id=employee_id,
            name=name,
            ts=ts,
            camera_id=camera_id or self.camera_id,
            similarity=float(similarity),
            is_late=ts.time() > self.work_start_time,
        )
        self.store.add_attendance(record)
        seen.add(employee_id)
        return record

    def list_late(self, day: date) -> list[AttendanceRecord]:
        """Late first check-ins for ``day``, ordered by time."""
        return sorted((r for r in self.store.query_attendance(day) if r.is_late), key=lambda r: r.ts)

    def _day_cache(self, day: date) -> set[str]:
        seen = self._checked_in.get(day)
        if seen is None:
            # New day: drop older caches and seed from the store (survives restarts).
            self._checked_in = {day: {r.employee_id for r in self.store.query_attendance(day)}}
            seen = self._checked_in[day]
        return seen


__all__ = ["AttendanceService"]

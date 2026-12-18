"""SqliteEventStore: EventStore backed by stdlib sqlite3.

Thread-safe (one connection, ``check_same_thread=False`` + a lock). bbox / extra are JSON;
timestamps are ISO-8601 strings with fixed microsecond precision so string order == time
order (use naive local datetimes, or consistently the same tz). Time ranges are
start-inclusive / end-exclusive.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path

from factory_safety.core.schemas import (
    AlertType,
    AttendanceRecord,
    BBox,
    ReviewStatus,
    SafetyAlert,
    SensorReading,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    track_id INTEGER,
    bbox TEXT,
    snapshot_path TEXT,
    review_status TEXT NOT NULL,
    review_note TEXT,
    extra TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
CREATE TABLE IF NOT EXISTS attendance (
    id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL,
    name TEXT NOT NULL,
    ts TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    similarity REAL NOT NULL,
    is_late INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attendance_ts ON attendance(ts);
CREATE TABLE IF NOT EXISTS readings (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    sensor_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_readings_ts ON readings(ts);
CREATE INDEX IF NOT EXISTS idx_readings_key ON readings(sensor_id, metric, ts);
"""

_ALERT_COLS = "id, type, camera_id, ts, track_id, bbox, snapshot_path, review_status, review_note, extra"


def _ts(dt: datetime) -> str:
    return dt.isoformat(timespec="microseconds")


def _day_range(day: date) -> tuple[str, str]:
    start = datetime.combine(day, time.min)
    return _ts(start), _ts(start + timedelta(days=1))


def _row_to_alert(row: sqlite3.Row) -> SafetyAlert:
    return SafetyAlert(
        id=row["id"],
        type=AlertType(row["type"]),
        camera_id=row["camera_id"],
        ts=datetime.fromisoformat(row["ts"]),
        track_id=row["track_id"],
        bbox=BBox(**json.loads(row["bbox"])) if row["bbox"] else None,
        snapshot_path=row["snapshot_path"],
        review_status=ReviewStatus(row["review_status"]),
        review_note=row["review_note"],
        extra=json.loads(row["extra"] or "{}"),
    )


def _row_to_attendance(row: sqlite3.Row) -> AttendanceRecord:
    return AttendanceRecord(
        id=row["id"],
        employee_id=row["employee_id"],
        name=row["name"],
        ts=datetime.fromisoformat(row["ts"]),
        camera_id=row["camera_id"],
        similarity=row["similarity"],
        is_late=bool(row["is_late"]),
    )


def _row_to_reading(row: sqlite3.Row) -> SensorReading:
    return SensorReading(
        sensor_id=row["sensor_id"],
        metric=row["metric"],
        value=row["value"],
        unit=row["unit"],
        ts=datetime.fromisoformat(row["ts"]),
    )


class SqliteEventStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:" and not self.db_path.startswith("file:"):
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _write(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    def _read(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # -- alerts --------------------------------------------------------------

    def add_alert(self, a: SafetyAlert) -> None:
        self._write(
            f"INSERT OR REPLACE INTO alerts ({_ALERT_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                a.id,
                AlertType(a.type).value,
                a.camera_id,
                _ts(a.ts),
                a.track_id,
                json.dumps(a.bbox.model_dump()) if a.bbox else None,
                a.snapshot_path,
                ReviewStatus(a.review_status).value,
                a.review_note,
                json.dumps(a.extra, ensure_ascii=False, default=str),
            ),
        )

    def get_alert(self, alert_id: str) -> SafetyAlert | None:
        rows = self._read(f"SELECT {_ALERT_COLS} FROM alerts WHERE id = ?", (alert_id,))
        return _row_to_alert(rows[0]) if rows else None

    def update_review(self, alert_id: str, status: ReviewStatus, note: str | None) -> None:
        self._write(
            "UPDATE alerts SET review_status = ?, review_note = ? WHERE id = ?",
            (ReviewStatus(status).value, note, alert_id),
        )

    def update_snapshot(self, alert_id: str, snapshot_path: str | None) -> None:
        self._write("UPDATE alerts SET snapshot_path = ? WHERE id = ?", (snapshot_path, alert_id))

    def query_alerts(
        self, start: datetime, end: datetime, type: AlertType | None = None
    ) -> list[SafetyAlert]:
        sql = f"SELECT {_ALERT_COLS} FROM alerts WHERE ts >= ? AND ts < ?"
        params: tuple = (_ts(start), _ts(end))
        if type is not None:
            sql += " AND type = ?"
            params += (AlertType(type).value,)
        return [_row_to_alert(r) for r in self._read(sql + " ORDER BY ts, id", params)]

    def count_alerts(self, start: datetime, end: datetime, type: AlertType | None = None) -> int:
        sql = "SELECT COUNT(*) FROM alerts WHERE ts >= ? AND ts < ?"
        params: tuple = (_ts(start), _ts(end))
        if type is not None:
            sql += " AND type = ?"
            params += (AlertType(type).value,)
        return int(self._read(sql, params)[0][0])

    def list_alerts(self, limit: int = 100, offset: int = 0) -> list[SafetyAlert]:
        """Newest first."""
        rows = self._read(
            f"SELECT {_ALERT_COLS} FROM alerts ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
            (int(limit), int(offset)),
        )
        return [_row_to_alert(r) for r in rows]

    # -- attendance ----------------------------------------------------------

    def add_attendance(self, r: AttendanceRecord) -> None:
        self._write(
            "INSERT OR REPLACE INTO attendance (id, employee_id, name, ts, camera_id, similarity, is_late)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (r.id, r.employee_id, r.name, _ts(r.ts), r.camera_id, r.similarity, int(r.is_late)),
        )

    def query_attendance(self, day: date) -> list[AttendanceRecord]:
        start, end = _day_range(day)
        rows = self._read(
            "SELECT * FROM attendance WHERE ts >= ? AND ts < ? ORDER BY ts, id", (start, end)
        )
        return [_row_to_attendance(r) for r in rows]

    # -- sensor readings -----------------------------------------------------

    def add_reading(self, r: SensorReading) -> None:
        self._write(
            "INSERT INTO readings (sensor_id, metric, value, unit, ts) VALUES (?, ?, ?, ?, ?)",
            (r.sensor_id, r.metric, r.value, r.unit, _ts(r.ts)),
        )

    def query_readings(
        self, start: datetime, end: datetime, sensor_id: str | None = None
    ) -> list[SensorReading]:
        sql = "SELECT * FROM readings WHERE ts >= ? AND ts < ?"
        params: tuple = (_ts(start), _ts(end))
        if sensor_id is not None:
            sql += " AND sensor_id = ?"
            params += (sensor_id,)
        return [_row_to_reading(r) for r in self._read(sql + " ORDER BY ts, rowid", params)]

    def latest_readings(self) -> list[SensorReading]:
        """Most recent reading per (sensor_id, metric); ties broken by insertion order."""
        rows = self._read(
            """
            SELECT r.* FROM readings r
            WHERE r.rowid = (
                SELECT r2.rowid FROM readings r2
                WHERE r2.sensor_id = r.sensor_id AND r2.metric = r.metric
                ORDER BY r2.ts DESC, r2.rowid DESC LIMIT 1
            )
            ORDER BY r.sensor_id, r.metric
            """
        )
        return [_row_to_reading(r) for r in rows]


__all__ = ["SqliteEventStore"]

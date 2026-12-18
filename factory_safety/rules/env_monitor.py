"""EnvMonitor: threshold checks on sensor readings.

Pure Python. Metric names (``SensorReading.metric``) and default limits ``(low, high)``;
``None`` means no limit on that side:

* ``temperature`` -- degC,  (5.0, 35.0)
* ``dust``        -- mg/m3, (None, 8.0)
* ``co``          -- ppm,   (None, 24.0)   carbon monoxide

A reading below ``low`` or above ``high`` produces an ``AlertType.ENV_THRESHOLD`` alert
(``camera_id`` = sensor_id, ``extra`` = {metric, value, limit, unit, direction}).
The same (sensor_id, metric) does not alert again within ``cooldown_seconds`` (by reading ts).
Metrics without a threshold are ignored.
"""

from __future__ import annotations

from datetime import datetime

from factory_safety.core.schemas import AlertType, SafetyAlert, SensorReading, new_id

Threshold = tuple[float | None, float | None]

DEFAULT_THRESHOLDS: dict[str, Threshold] = {
    "temperature": (5.0, 35.0),
    "dust": (None, 8.0),
    "co": (None, 24.0),
}

DEFAULT_UNITS: dict[str, str] = {
    "temperature": "°C",
    "dust": "mg/m3",
    "co": "ppm",
}


class EnvMonitor:
    def __init__(
        self,
        thresholds: dict[str, Threshold] | None = None,
        cooldown_seconds: float = 60,
    ) -> None:
        self.thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)
        self.cooldown_seconds = float(cooldown_seconds)
        self._last_fired: dict[tuple[str, str], datetime] = {}

    def evaluate(self, readings: list[SensorReading]) -> list[SafetyAlert]:
        alerts: list[SafetyAlert] = []
        for r in readings:
            limits = self.thresholds.get(r.metric)
            if limits is None:
                continue
            low, high = limits
            if high is not None and r.value > high:
                limit, direction = high, "above"
            elif low is not None and r.value < low:
                limit, direction = low, "below"
            else:
                continue
            key = (r.sensor_id, r.metric)
            last = self._last_fired.get(key)
            if last is not None and (r.ts - last).total_seconds() < self.cooldown_seconds:
                continue
            self._last_fired[key] = r.ts
            alerts.append(
                SafetyAlert(
                    id=new_id(),
                    type=AlertType.ENV_THRESHOLD,
                    camera_id=r.sensor_id,
                    ts=r.ts,
                    track_id=None,
                    bbox=None,
                    snapshot_path=None,
                    extra={
                        "metric": r.metric,
                        "value": r.value,
                        "limit": limit,
                        "unit": r.unit or DEFAULT_UNITS.get(r.metric, ""),
                        "direction": direction,
                    },
                )
            )
        return alerts


__all__ = ["DEFAULT_THRESHOLDS", "DEFAULT_UNITS", "EnvMonitor"]

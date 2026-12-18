"""Simulated environment sensors (temperature / dust / CO) for the env-monitor demo.

Each ``read()`` advances a bounded random walk per (sensor, metric) and returns one
SensorReading per pair, timestamped with the wall clock. With probability
``spike_prob`` a reading is a transient spike well above the normal band (the
walk state itself is not moved), so EnvMonitor thresholds fire now and then.

Metric names / units match rules/env_monitor.py: temperature (°C), dust (mg/m3), co (ppm).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime

from factory_safety.core.schemas import SensorReading


@dataclass(frozen=True)
class MetricSpec:
    unit: str
    base: float  # starting / mean value
    step: float  # random-walk step std
    lo: float  # walk clamp
    hi: float
    spike: tuple[float, float]  # spike value range


METRICS: dict[str, MetricSpec] = {
    "temperature": MetricSpec("°C", 26.0, 0.3, 18.0, 33.0, (36.0, 42.0)),
    "dust": MetricSpec("mg/m3", 3.0, 0.25, 0.5, 7.0, (9.0, 15.0)),
    "co": MetricSpec("ppm", 8.0, 0.8, 0.0, 20.0, (26.0, 50.0)),
}

DEFAULT_SENSORS = ("env-01", "env-02")


class SimulatedSensorSource:
    def __init__(
        self,
        seed: int | None = None,
        sensor_ids: tuple[str, ...] = DEFAULT_SENSORS,
        spike_prob: float = 0.03,
    ) -> None:
        self._rng = random.Random(seed)
        self.sensor_ids = tuple(sensor_ids)
        self.spike_prob = spike_prob
        self._state: dict[tuple[str, str], float] = {
            (s, m): spec.base + self._rng.uniform(-1, 1) * spec.step * 3
            for s in self.sensor_ids
            for m, spec in METRICS.items()
        }

    def read(self, ts: datetime | None = None) -> list[SensorReading]:
        ts = ts or datetime.now()
        out: list[SensorReading] = []
        for (sensor_id, metric), value in self._state.items():
            spec = METRICS[metric]
            # mean-reverting random walk, clamped to the normal band
            value += self._rng.gauss(0.0, spec.step) + 0.05 * (spec.base - value)
            value = min(max(value, spec.lo), spec.hi)
            self._state[(sensor_id, metric)] = value
            shown = self._rng.uniform(*spec.spike) if self._rng.random() < self.spike_prob else value
            out.append(SensorReading(sensor_id=sensor_id, metric=metric, value=round(shown, 2), unit=spec.unit, ts=ts))
        return out


__all__ = ["METRICS", "SimulatedSensorSource"]

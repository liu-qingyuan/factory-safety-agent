from datetime import datetime, timedelta

from factory_safety.core.schemas import AlertType, SensorReading
from factory_safety.rules.env_monitor import DEFAULT_THRESHOLDS, DEFAULT_UNITS, EnvMonitor

T0 = datetime(2026, 12, 18, 10, 0, 0)


def rd(metric, value, t=0.0, sensor="s1", unit=None):
    return SensorReading(
        sensor_id=sensor, metric=metric, value=value, unit=unit or DEFAULT_UNITS[metric], ts=T0 + timedelta(seconds=t)
    )


def test_default_metrics():
    assert set(DEFAULT_THRESHOLDS) == {"temperature", "dust", "co"}
    assert set(DEFAULT_UNITS) == set(DEFAULT_THRESHOLDS)


def test_normal_readings_no_alert():
    m = EnvMonitor()
    assert m.evaluate([rd("temperature", 25), rd("dust", 1.0), rd("co", 5)]) == []


def test_high_threshold_alert():
    m = EnvMonitor()
    alerts = m.evaluate([rd("co", 50, sensor="gas-1")])
    assert len(alerts) == 1
    a = alerts[0]
    assert a.type == AlertType.ENV_THRESHOLD
    assert a.camera_id == "gas-1" and a.track_id is None and a.bbox is None
    assert a.ts == T0
    assert a.extra == {"metric": "co", "value": 50, "limit": DEFAULT_THRESHOLDS["co"][1], "unit": "ppm", "direction": "above"}


def test_low_threshold_alert():
    m = EnvMonitor(thresholds={"temperature": (5.0, None)})
    alerts = m.evaluate([rd("temperature", 2.0), rd("temperature", 100.0, sensor="s2")])
    assert [(a.camera_id, a.extra["direction"], a.extra["limit"]) for a in alerts] == [("s1", "below", 5.0)]


def test_unknown_metric_ignored():
    m = EnvMonitor()
    r = SensorReading(sensor_id="s", metric="noise", value=999, unit="dB", ts=T0)
    assert m.evaluate([r]) == []


def test_cooldown_per_sensor_metric():
    m = EnvMonitor(cooldown_seconds=60)
    assert len(m.evaluate([rd("dust", 20, 0), rd("dust", 20, 0, sensor="s2"), rd("co", 99, 0)])) == 3
    assert m.evaluate([rd("dust", 20, 30), rd("co", 99, 59)]) == []
    assert len(m.evaluate([rd("dust", 20, 60)])) == 1

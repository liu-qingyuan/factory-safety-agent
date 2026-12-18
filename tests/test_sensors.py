from datetime import datetime

from factory_safety.core.interfaces import SensorSource
from factory_safety.ingest.sensors import METRICS, SimulatedSensorSource


def test_reading_shape():
    src = SimulatedSensorSource(seed=1)
    assert isinstance(src, SensorSource)
    rs = src.read()
    assert {(r.sensor_id, r.metric) for r in rs} == {
        (s, m) for s in ("env-01", "env-02") for m in ("temperature", "dust", "co")
    }
    units = {r.metric: r.unit for r in rs}
    assert units == {"temperature": "°C", "dust": "mg/m3", "co": "ppm"}
    assert len({r.ts for r in rs}) == 1


def test_seed_is_deterministic():
    ts = datetime(2026, 12, 18)
    a, b = SimulatedSensorSource(seed=7), SimulatedSensorSource(seed=7)
    assert [a.read(ts) for _ in range(5)] == [b.read(ts) for _ in range(5)]


def test_values_mostly_normal_with_occasional_spikes():
    src = SimulatedSensorSource(seed=3, spike_prob=0.03)
    normal = spikes = 0
    for _ in range(500):
        for r in src.read():
            spec = METRICS[r.metric]
            if spec.lo <= r.value <= spec.hi:
                normal += 1
            else:
                assert spec.spike[0] <= r.value <= spec.spike[1]
                spikes += 1
    assert spikes > 0
    assert spikes < 0.1 * (normal + spikes)


def test_no_spikes_when_disabled():
    src = SimulatedSensorSource(seed=0, spike_prob=0.0)
    for _ in range(200):
        for r in src.read():
            assert METRICS[r.metric].lo <= r.value <= METRICS[r.metric].hi

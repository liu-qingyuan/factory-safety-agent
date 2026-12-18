import cv2
import numpy as np
import pytest

from factory_safety.core.interfaces import VideoSource
from factory_safety.ingest.video import OpenCVVideoSource


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert w.isOpened()
    for i in range(20):
        img = np.full((48, 64, 3), i * 10, dtype=np.uint8)
        w.write(img)
    w.release()
    return path


def test_reads_back_frames_with_video_time(video):
    src = OpenCVVideoSource(str(video), camera_id="camX")
    assert isinstance(src, VideoSource)
    assert src.size == (64, 48)
    assert src.fps == pytest.approx(10, abs=0.5)
    items = list(src.frames())
    assert len(items) == 20
    pkts = [p for p, _ in items]
    assert [p.frame_idx for p in pkts] == list(range(20))
    assert all(p.camera_id == "camX" for p in pkts)
    assert all(b.ts > a.ts for a, b in zip(pkts, pkts[1:]))
    assert (pkts[-1].ts - pkts[0].ts).total_seconds() == pytest.approx(1.9, abs=0.01)
    img = items[0][1]
    assert img.shape == (48, 64, 3) and img.dtype == np.uint8


def test_max_fps_skips_frames(video):
    pkts = [p for p, _ in OpenCVVideoSource(str(video), max_fps=5).frames()]
    assert [p.frame_idx for p in pkts] == list(range(0, 20, 2))
    assert (pkts[1].ts - pkts[0].ts).total_seconds() == pytest.approx(0.2, abs=0.01)


def test_frames_can_be_iterated_twice(video):
    src = OpenCVVideoSource(str(video))
    assert len(list(src.frames())) == len(list(src.frames())) == 20


def test_missing_file_raises(tmp_path):
    with pytest.raises(RuntimeError, match="cannot open"):
        OpenCVVideoSource(str(tmp_path / "nope.mp4"))

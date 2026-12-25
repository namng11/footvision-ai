from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.video import VideoReader


def make_test_video(path: Path, frames: int = 5, fps: float = 10.0, size: tuple[int, int] = (320, 240)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((size[1], size[0], 3), (i * 20) % 255, dtype=np.uint8)
        writer.write(img)
    writer.release()
    return path


def test_video_metadata(tmp_path: Path):
    path = make_test_video(tmp_path / "clip.mp4", frames=10, fps=5.0, size=(320, 240))
    with VideoReader(path) as reader:
        meta = reader.get_metadata()
    assert meta.fps == pytest.approx(5.0, abs=0.1)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.frame_count == 10
    assert meta.duration_seconds == pytest.approx(2.0, abs=0.1)


def test_sequential_frame_reading(tmp_path: Path):
    path = make_test_video(tmp_path / "clip.mp4", frames=4, fps=10.0)
    with VideoReader(path) as reader:
        items = list(reader.frames())
    assert len(items) == 4
    assert [i for i, _, _ in items] == [0, 1, 2, 3]
    assert items[0][1] == pytest.approx(0.0)
    assert items[3][1] == pytest.approx(0.3, abs=1e-3)
    assert items[0][2].shape == (240, 320, 3)


def test_invalid_video_path(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        VideoReader(tmp_path / "does_not_exist.mp4")


def test_unreadable_video_file(tmp_path: Path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        VideoReader(bad)

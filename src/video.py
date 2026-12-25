from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2


@dataclass
class VideoMetadata:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration_seconds: float


class VideoReader:
    """Sequential video reader. Does not load all frames into memory."""

    def __init__(self, video_path: str | Path):
        self.path = Path(video_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError(f"Could not open video: {self.path}")

    def get_metadata(self) -> VideoMetadata:
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (frame_count / fps) if fps > 0 else 0.0
        return VideoMetadata(
            path=str(self.path),
            fps=fps,
            width=width,
            height=height,
            frame_count=frame_count,
            duration_seconds=duration,
        )

    def frames(self, max_frames: Optional[int] = None) -> Iterator[tuple[int, float, "cv2.Mat"]]:
        """Yield (frame_index, timestamp_seconds, frame_bgr)."""
        frame_index = 0
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break
            ok, frame = self.cap.read()
            if not ok:
                break
            timestamp = (frame_index / fps) if fps > 0 else float(frame_index)
            yield frame_index, timestamp, frame
            frame_index += 1

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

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

    def frames(
        self, max_frames: Optional[int] = None, start_frame: int = 0
    ) -> Iterator[tuple[int, float, "cv2.Mat"]]:
        """Yield (zero_based_frame_index, timestamp_seconds, frame_bgr).

        `start_frame` seeks once before iteration; `max_frames` counts yielded frames.
        """
        start_frame = max(0, int(start_frame))
        if start_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_index = start_frame
        end_frame = None if max_frames is None else start_frame + int(max_frames)
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        while True:
            if end_frame is not None and frame_index >= end_frame:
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

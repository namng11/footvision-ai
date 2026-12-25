from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.detector import Detection


@dataclass
class Track:
    frame_id: int
    timestamp: float
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    foot_x: float
    foot_y: float
    detection_idx: int = -1
    class_id: int = 0


class _ResultsLike:
    """Minimal detection container expected by Ultralytics' BYTETracker."""

    def __init__(self, detections: Sequence[Detection]):
        if detections:
            self.xywh = np.asarray(
                [
                    [
                        (d.x1 + d.x2) / 2.0,
                        (d.y1 + d.y2) / 2.0,
                        max(0.0, d.x2 - d.x1),
                        max(0.0, d.y2 - d.y1),
                    ]
                    for d in detections
                ],
                dtype=np.float32,
            )
            self.conf = np.asarray([d.confidence for d in detections], dtype=np.float32)
            self.cls = np.asarray([d.class_id for d in detections], dtype=np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)
            self.conf = np.empty((0,), dtype=np.float32)
            self.cls = np.empty((0,), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> "_ResultsLike":
        sliced = _ResultsLike([])
        sliced.xywh = self.xywh[mask]
        sliced.conf = self.conf[mask]
        sliced.cls = self.cls[mask]
        return sliced


class ByteTrackWrapper:
    """Wrapper around Ultralytics' BYTETracker (single instance per video).

    Semantics of the selected implementation (ultralytics.trackers.byte_tracker.BYTETracker):
    - `track_high_thresh`: detections with score >= this value enter first-stage association.
    - `track_low_thresh`: detections with low < score < high enter second-stage IoU association.
    - `new_track_thresh`: unmatched high detections with score >= this value start new tracks.
    - `track_buffer`: number of frames a lost track is kept (frame-based; no `frame_rate` argument
      is accepted by this implementation, video FPS is recorded for reporting only).
    - `match_thresh`, `fuse_score`: first-stage IoU association cost threshold and score fusion.
    - `update()` must be called exactly once per frame, including frames with zero detections.

    Track IDs are temporary within one video, not player identities.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.55,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        fuse_score: bool = True,
        frame_rate: float = 25.0,
    ):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace

        self.config = {
            "tracker_type": "bytetrack",
            "track_high_thresh": float(track_high_thresh),
            "track_low_thresh": float(track_low_thresh),
            "new_track_thresh": float(new_track_thresh),
            "track_buffer": int(track_buffer),
            "match_thresh": float(match_thresh),
            "fuse_score": bool(fuse_score),
        }
        self.frame_rate = float(frame_rate)
        self.tracker = BYTETracker(IterableSimpleNamespace(**self.config))

    def reset(self) -> None:
        """Reset tracker state so a new video starts with fresh track IDs."""
        self.tracker.reset()

    def update(
        self,
        detections: Sequence[Detection],
        frame_id: int,
        timestamp: float,
        frame_size: tuple[int, int],
    ) -> list[Track]:
        """Advance the tracker by exactly one frame and return active tracks."""
        width, height = int(frame_size[0]), int(frame_size[1])
        results = _ResultsLike(detections)
        output = np.asarray(self.tracker.update(results, img=None), dtype=np.float32)
        tracks: list[Track] = []
        if output.size == 0:
            return tracks
        if output.ndim == 1:
            output = output.reshape(1, -1)
        for row in output:
            x1, y1, x2, y2, track_id, score, cls_id, det_idx = row[:8]
            x1 = float(np.clip(x1, 0.0, width))
            y1 = float(np.clip(y1, 0.0, height))
            x2 = float(np.clip(x2, 0.0, width))
            y2 = float(np.clip(y2, 0.0, height))
            tracks.append(
                Track(
                    frame_id=int(frame_id),
                    timestamp=float(timestamp),
                    track_id=int(track_id),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(score),
                    foot_x=(x1 + x2) / 2.0,
                    foot_y=y2,
                    detection_idx=int(det_idx),
                    class_id=int(cls_id),
                )
            )
        tracks.sort(key=lambda t: t.track_id)
        return tracks

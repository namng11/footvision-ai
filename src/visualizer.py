from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from src.detector import Detection


CLASS_COLORS = {
    "person": (66, 200, 66),      # green
    "sports ball": (0, 165, 255), # orange
    "player": (66, 200, 66),
    "goalkeeper": (255, 200, 0),
    "referee": (0, 255, 255),
    "ball": (0, 165, 255),
}
DEFAULT_COLOR = (255, 255, 255)


def draw_detections(
    frame: np.ndarray,
    detections: Iterable[Detection],
    frame_id: int | None = None,
) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, [det.x1, det.y1, det.x2, det.y2])
        color = CLASS_COLORS.get(det.class_name, DEFAULT_COLOR)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(y1 - 6, th + 4)
        cv2.rectangle(out, (x1, y_text - th - baseline - 2), (x1 + tw + 4, y_text + 2), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 2, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    if frame_id is not None:
        hud = f"frame: {frame_id}  detections: {len(list(detections)) if not isinstance(detections, list) else len(detections)}"
        # If detections was an iterator consumed above, recompute count safely by not relying on HUD count in that case.
        # Caller passes a list in our pipeline.
        if not isinstance(detections, list):
            hud = f"frame: {frame_id}"
        cv2.rectangle(out, (8, 8), (8 + 260, 34), (0, 0, 0), -1)
        cv2.putText(out, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out

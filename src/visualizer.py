from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from src.detector import Detection
from src.team_classifier import TEAM_COLORS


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
    det_list = list(detections)
    for det in det_list:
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
        hud = f"frame: {frame_id}  detections: {len(det_list)}"
        cv2.rectangle(out, (8, 8), (8 + 300, 34), (0, 0, 0), -1)
        cv2.putText(out, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_normalized_minimap(
    frame: np.ndarray,
    points: Iterable[tuple[float, float, str]],
    calibration_valid: bool = False,
    panel_width: int = 360,
    panel_height: int = 200,
) -> np.ndarray:
    """Overlay a top-right minimap of foot positions (normalized image space or metric)."""
    h, w = frame.shape[:2]
    x0, y0 = w - panel_width - 12, 12
    cv2.rectangle(frame, (x0, y0), (x0 + panel_width, y0 + panel_height), (20, 20, 20), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_width, y0 + panel_height), (255, 255, 255), 1)
    banner = "METRIC PITCH" if calibration_valid else "NORMALIZED IMAGE SPACE - NOT METRIC"
    cv2.putText(frame, banner, (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
    mx, my = x0 + 10, y0 + 30
    mw, mh = panel_width - 20, panel_height - 40
    for nx, ny, team in points:
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            continue
        color = TEAM_COLORS.get(team, TEAM_COLORS["unknown"])
        cv2.circle(frame, (int(mx + nx * mw), int(my + ny * mh)), 4, color, -1)
    return frame


def draw_tracks(
    frame: np.ndarray,
    rows: Iterable[dict],
    frame_id: int,
    calibration_valid: bool = False,
    minimap: bool = True,
) -> np.ndarray:
    """Annotate a frame with track boxes, temporary IDs, team labels and minimap."""
    out = frame.copy()
    row_list = [r for r in rows if int(r["frame_id"]) == int(frame_id)]
    minimap_points: list[tuple[float, float, str]] = []
    for r in row_list:
        x1, y1, x2, y2 = map(int, [r["x1"], r["y1"], r["x2"], r["y2"]])
        team = str(r.get("team", "unknown"))
        color = TEAM_COLORS.get(team, TEAM_COLORS["unknown"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"id:{int(r['track_id'])} {team} {float(r['confidence']):.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        y_text = max(y1 - 6, th + 4)
        cv2.rectangle(out, (x1, y_text - th - baseline - 2), (x1 + tw + 4, y_text + 2), color, -1)
        cv2.putText(
            out, label, (x1 + 2, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
        )
        fw, fh = float(r.get("frame_width", out.shape[1])), float(r.get("frame_height", out.shape[0]))
        minimap_points.append((float(r["foot_x"]) / fw, float(r["foot_y"]) / fh, team))
    hud = f"frame: {frame_id}  tracks: {len(row_list)}"
    cv2.rectangle(out, (8, 8), (8 + 300, 34), (0, 0, 0), -1)
    cv2.putText(out, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if minimap:
        draw_normalized_minimap(out, minimap_points, calibration_valid=calibration_valid)
    return out

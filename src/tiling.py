from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class Tile:
    x1: int
    y1: int
    x2: int
    y2: int
    row: int
    col: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def generate_tiles(
    frame_width: int,
    frame_height: int,
    tile_width: int = 1024,
    tile_height: int = 1080,
    horizontal_overlap: float = 0.20,
) -> list[Tile]:
    """Generate row/column tiles covering the full frame with horizontal overlap.

    Overlap applies only horizontally; tile_height >= frame_height yields a single row.
    Last tile in each row is shifted left so its right edge equals frame_width.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    if tile_width <= 0 or tile_height <= 0:
        raise ValueError("Tile dimensions must be positive")
    if not (0.0 <= horizontal_overlap < 1.0):
        raise ValueError("horizontal_overlap must be in [0, 1)")

    tw = min(int(tile_width), frame_width)
    th = min(int(tile_height), frame_height)

    x_step = max(1, int(round(tw * (1.0 - horizontal_overlap))))
    x_starts: list[int] = []
    x = 0
    while True:
        x_starts.append(x)
        if x + tw >= frame_width:
            break
        next_x = min(x + x_step, frame_width - tw)
        x = next_x

    y_starts: list[int] = []
    y = 0
    while True:
        y_starts.append(y)
        if y + th >= frame_height:
            break
        y = min(y + th, frame_height - th)

    tiles: list[Tile] = []
    for row, y1 in enumerate(y_starts):
        for col, x1 in enumerate(x_starts):
            tiles.append(Tile(x1=x1, y1=y1, x2=x1 + tw, y2=y1 + th, row=row, col=col))
    return tiles


def clip_box_to_tile(
    box_xyxy: Iterable[float], tile: Tile, min_size: float = 2.0
) -> tuple[float, float, float, float] | None:
    """Clip a global xyxy box to tile-local xyxy coordinates. Returns None if outside or too small."""
    x1, y1, x2, y2 = map(float, box_xyxy)
    cx1 = max(x1, float(tile.x1)) - tile.x1
    cy1 = max(y1, float(tile.y1)) - tile.y1
    cx2 = min(x2, float(tile.x2)) - tile.x1
    cy2 = min(y2, float(tile.y2)) - tile.y1
    if cx2 - cx1 < min_size or cy2 - cy1 < min_size:
        return None
    return cx1, cy1, cx2, cy2


def clip_boxes_to_tile(
    boxes_xyxy: Iterable[Iterable[float]], tile: Tile, min_size: float = 2.0
) -> list[tuple[float, float, float, float]]:
    out = []
    for box in boxes_xyxy:
        clipped = clip_box_to_tile(box, tile, min_size=min_size)
        if clipped is not None:
            out.append(clipped)
    return out


def xyxy_to_yolo(box_xyxy: Iterable[float], tile_width: int, tile_height: int, class_id: int = 0) -> str:
    """Convert tile-local xyxy box to a normalized YOLO label line."""
    x1, y1, x2, y2 = map(float, box_xyxy)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Box must have positive width and height")
    cx = ((x1 + x2) / 2.0) / tile_width
    cy = ((y1 + y2) / 2.0) / tile_height
    w = (x2 - x1) / tile_width
    h = (y2 - y1) / tile_height
    for v in (cx, cy, w, h):
        if not (0.0 <= v <= 1.0):
            raise ValueError("Normalized YOLO values must be in [0, 1]")
    return f"{int(class_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def yolo_to_xyxy(line: str, tile_width: int, tile_height: int) -> tuple[float, float, float, float]:
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError("YOLO label line must have 5 fields")
    _, cx, cy, w, h = map(float, parts)
    x1 = (cx - w / 2.0) * tile_width
    y1 = (cy - h / 2.0) * tile_height
    return x1, y1, x1 + w * tile_width, y1 + h * tile_height


def restore_box_to_frame(box_xyxy: Iterable[float], tile: Tile) -> tuple[float, float, float, float]:
    """Restore tile-local xyxy to original frame xyxy."""
    x1, y1, x2, y2 = map(float, box_xyxy)
    return x1 + tile.x1, y1 + tile.y1, x2 + tile.x1, y2 + tile.y1


def box_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def global_nms(
    boxes_xyxy: Iterable[Iterable[float]], scores: Iterable[float], iou_threshold: float = 0.45
) -> list[int]:
    """Class-agnostic greedy NMS. Returns kept indices sorted by descending score."""
    boxes = [tuple(map(float, b)) for b in boxes_xyxy]
    confs = [float(s) for s in scores]
    order = sorted(range(len(boxes)), key=lambda i: confs[i], reverse=True)
    kept: list[int] = []
    while order:
        i = order.pop(0)
        kept.append(i)
        order = [j for j in order if box_iou(boxes[i], boxes[j]) <= iou_threshold]
    return kept

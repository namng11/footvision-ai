from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.tiling import Tile, generate_tiles, global_nms, restore_box_to_frame


@dataclass
class Detection:
    frame_id: int
    timestamp: float
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class PlayerDetector:
    """YOLO detector wrapper supporting full-frame and sliced inference.

    Weights can be swapped for custom best.pt without changing pipeline code.
    """

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        confidence: float = 0.25,
        iou: float = 0.45,
        image_size: int = 640,
        device: str = "auto",
        allowed_classes: Optional[list[str]] = None,
        tile_width: int = 1024,
        tile_height: int = 1080,
        horizontal_overlap: float = 0.20,
        nms_iou: Optional[float] = None,
    ):
        from ultralytics import YOLO

        self.weights = weights
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = self._resolve_device(device)
        self.allowed_classes = set(allowed_classes) if allowed_classes else None
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.horizontal_overlap = horizontal_overlap
        self.nms_iou = iou if nms_iou is None else nms_iou
        self.model = YOLO(weights)
        self.names = self._load_names(self.model)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device and device != "auto":
            return device
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def _load_names(model: Any) -> dict[int, str]:
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {i: str(n) for i, n in enumerate(names)}
        return {}

    def _predict_image(self, image: np.ndarray) -> list[tuple[tuple[float, float, float, float], float, int, str]]:
        results = self.model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        found = []
        if not results:
            return found
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return found
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
            class_name = self.names.get(int(cls_id), str(int(cls_id)))
            if self.allowed_classes is not None and class_name not in self.allowed_classes:
                continue
            found.append(((float(x1), float(y1), float(x2), float(y2)), float(conf), int(cls_id), class_name))
        return found

    @staticmethod
    def _to_detections(
        items: list[tuple[tuple[float, float, float, float], float, int, str]],
        frame_id: int,
        timestamp: float,
    ) -> list[Detection]:
        return [
            Detection(
                frame_id=frame_id,
                timestamp=float(timestamp),
                class_id=cls_id,
                class_name=class_name,
                confidence=conf,
                x1=box[0],
                y1=box[1],
                x2=box[2],
                y2=box[3],
            )
            for box, conf, cls_id, class_name in items
        ]

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_id: int = 0,
        timestamp: float = 0.0,
        sliced: bool = False,
    ) -> list[Detection]:
        if not sliced:
            return self._to_detections(self._predict_image(frame), frame_id, timestamp)
        return self.detect_frame_sliced(frame, frame_id=frame_id, timestamp=timestamp)

    def detect_frame_sliced(
        self,
        frame: np.ndarray,
        frame_id: int = 0,
        timestamp: float = 0.0,
        tiles: Optional[list[Tile]] = None,
    ) -> list[Detection]:
        """Run inference on overlapping tiles, restore coordinates, apply global NMS."""
        h, w = frame.shape[:2]
        if tiles is None:
            tiles = generate_tiles(
                w, h, self.tile_width, self.tile_height, self.horizontal_overlap
            )
        raw: list[tuple[tuple[float, float, float, float], float, int, str]] = []
        for tile in tiles:
            crop = frame[tile.y1 : tile.y2, tile.x1 : tile.x2]
            for (x1, y1, x2, y2), conf, cls_id, class_name in self._predict_image(crop):
                gx1, gy1, gx2, gy2 = restore_box_to_frame((x1, y1, x2, y2), tile)
                gx1, gy1 = max(0.0, gx1), max(0.0, gy1)
                gx2, gy2 = min(float(w), gx2), min(float(h), gy2)
                if gx2 - gx1 < 2.0 or gy2 - gy1 < 2.0:
                    continue
                raw.append(((gx1, gy1, gx2, gy2), conf, cls_id, class_name))
        if not raw:
            return []
        kept = global_nms([r[0] for r in raw], [r[1] for r in raw], self.nms_iou)
        return self._to_detections([raw[i] for i in kept], frame_id, timestamp)

    @staticmethod
    def detections_to_rows(detections: list[Detection]) -> list[dict[str, Any]]:
        return [
            {
                "frame_id": d.frame_id,
                "timestamp": round(d.timestamp, 4),
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": round(d.confidence, 6),
                "x1": round(d.x1, 2),
                "y1": round(d.y1, 2),
                "x2": round(d.x2, 2),
                "y2": round(d.y2, 2),
            }
            for d in detections
        ]

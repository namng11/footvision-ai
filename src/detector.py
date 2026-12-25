from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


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
    """YOLO detector wrapper. Designed so weights can be swapped in Phase 2."""

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        confidence: float = 0.25,
        iou: float = 0.45,
        image_size: int = 640,
        device: str = "auto",
        allowed_classes: Optional[list[str]] = None,
    ):
        from ultralytics import YOLO

        self.weights = weights
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = self._resolve_device(device)
        self.allowed_classes = set(allowed_classes) if allowed_classes else None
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

    def detect_frame(self, frame: np.ndarray, frame_id: int = 0, timestamp: float = 0.0) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        r = results[0]
        boxes = getattr(r, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
            class_name = self.names.get(int(cls_id), str(int(cls_id)))
            if self.allowed_classes is not None and class_name not in self.allowed_classes:
                continue
            detections.append(
                Detection(
                    frame_id=frame_id,
                    timestamp=float(timestamp),
                    class_id=int(cls_id),
                    class_name=class_name,
                    confidence=float(conf),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )
        return detections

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

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from src.detector import Detection


def foot_point(det: Detection) -> tuple[float, float]:
    """Bottom-center of a detection box, in full-frame pixel coordinates."""
    return (float(det.x1 + det.x2) / 2.0, float(det.y2))


@dataclass
class PitchROI:
    """Polygon region of the visible pitch in full-frame image coordinates.

    Membership is decided from the detection's bottom-center (foot) point using
    OpenCV `pointPolygonTest` with a signed boundary tolerance in pixels.
    """

    polygon: list[tuple[float, float]] = field(default_factory=list)
    tolerance_px: float = 12.0
    enabled: bool = False
    name: str = "unnamed"
    source_frame: int | None = None
    source_note: str = ""
    video: str | None = None
    frame_size: tuple[int, int] | None = None

    def validate_video(self, path, width, height):
        if self.enabled and self.video and Path(path).name != self.video:
            raise ValueError(f"ROI restricted to {self.video}")
        if self.enabled and self.frame_size and (width, height) != self.frame_size:
            raise ValueError(f"ROI requires frame size {self.frame_size}")

    def __post_init__(self) -> None:
        self.polygon = [(float(x), float(y)) for x, y in self.polygon]
        self.tolerance_px = max(0.0, float(self.tolerance_px))
        self.enabled = bool(self.enabled)
        if self.enabled and len(self.polygon) < 3:
            raise ValueError("Enabled PitchROI requires at least 3 polygon vertices")

    @classmethod
    def disabled(cls) -> "PitchROI":
        return cls(enabled=False, name="disabled")

    @classmethod
    def from_config(cls, cfg: dict | None) -> "PitchROI":
        cfg = cfg or {}
        enabled = bool(cfg.get("enabled", False))
        vertices = cfg.get("polygon") or []
        return cls(
            polygon=[tuple(v) for v in vertices],
            tolerance_px=float(cfg.get("tolerance_px", 12.0)),
            enabled=enabled,
            name=str(cfg.get("name", "unnamed")),
            source_frame=cfg.get("source_frame"),
            source_note=str(cfg.get("source_note", "")),
            video=cfg.get("video"),
            frame_size=tuple(cfg["frame_size"]) if cfg.get("frame_size") else None,
        )

    def to_config(self) -> dict:
        return {
            "enabled": self.enabled,
            "name": self.name,
            "tolerance_px": self.tolerance_px,
            "source_frame": self.source_frame,
            "source_note": self.source_note,
            "video": self.video,
            "frame_size": list(self.frame_size) if self.frame_size else None,
            "polygon": [[round(x, 2), round(y, 2)] for x, y in self.polygon],
        }

    @property
    def contour(self) -> np.ndarray | None:
        if len(self.polygon) < 3:
            return None
        return np.asarray(self.polygon, dtype=np.float32).reshape(-1, 1, 2)

    def foot_distance(self, foot_x: float, foot_y: float) -> float | None:
        """Signed distance to polygon: >= 0 inside, < 0 outside (pixels)."""
        contour = self.contour
        if contour is None:
            return None
        return float(cv2.pointPolygonTest(contour, (float(foot_x), float(foot_y)), True))

    def contains_foot(self, foot_x: float, foot_y: float) -> bool:
        if not self.enabled:
            return True
        dist = self.foot_distance(foot_x, foot_y)
        return dist is not None and dist >= -self.tolerance_px

    def filter_detections(self, detections: Sequence[Detection]) -> tuple[list[Detection], int]:
        """Return (kept detections, removed count) using bottom-center foot points."""
        if not self.enabled:
            return list(detections), 0
        kept: list[Detection] = []
        removed = 0
        for det in detections:
            fx, fy = foot_point(det)
            if self.contains_foot(fx, fy):
                kept.append(det)
            else:
                removed += 1
        return kept, removed


def render_roi_preview(
    frame: np.ndarray,
    roi: PitchROI,
    output_path: str | Path,
    detections: Iterable[Detection] = (),
    title: str = "",
) -> Path:
    """Export an ROI preview image with polygon, tolerance band and foot points."""
    img = frame.copy()
    contour = roi.contour
    if contour is not None:
        # Tolerance band around the boundary (inner dashed line, outer tolerance stroke).
        cv2.polylines(img, [contour.astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        if roi.tolerance_px > 0:
            cv2.polylines(
                img,
                [contour.astype(np.int32)],
                True,
                (0, 165, 255),
                max(1, int(round(2 * roi.tolerance_px))),
                cv2.LINE_AA,
            )
            cv2.polylines(img, [contour.astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        for idx, (x, y) in enumerate(roi.polygon):
            cv2.circle(img, (int(round(x)), int(round(y))), 6, (0, 255, 255), -1)
            cv2.putText(img, str(idx), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    for det in detections:
        fx, fy = foot_point(det)
        kept = roi.contains_foot(fx, fy)
        color = (0, 255, 0) if kept else (0, 0, 255)
        cv2.circle(img, (int(round(fx)), int(round(fy))), 4, color, -1)
    label = f"ROI {roi.name} | tol={roi.tolerance_px:g}px | {title}"
    cv2.putText(img, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


def save_roi_config(roi: PitchROI, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(roi.to_config(), indent=2) + "\n", encoding="utf-8")
    return out


def load_roi_config(path: str | Path) -> PitchROI:
    return PitchROI.from_config(json.loads(Path(path).read_text(encoding="utf-8")))

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import cv2
import numpy as np


@dataclass
class PanoramaCandidate:
    """Diagnostic only. SoccerTrack raw pitch origin is the far left corner."""

    K: np.ndarray
    D: np.ndarray
    Knew: np.ndarray
    pitch_to_rectified: np.ndarray

    def rectify(self, pixels):
        points = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.fisheye.undistortPoints(points, self.K, self.D, P=self.Knew)[:, 0]

    def to_pitch(self, pixels):
        rectified = self.rectify(pixels)
        return cv2.perspectiveTransform(
            rectified[:, None], np.linalg.inv(self.pitch_to_rectified)
        )[:, 0]

    def to_pixels(self, pitch):
        points = np.asarray(pitch, dtype=np.float64).reshape(-1, 1, 2)
        normalized = cv2.perspectiveTransform(
            points, np.linalg.inv(self.Knew) @ self.pitch_to_rectified
        )
        return cv2.fisheye.distortPoints(normalized, self.K, self.D)[:, 0]


@dataclass
class PitchMapper:
    """Map foot positions to pitch coordinates only when calibration is validated.

    When `calibration_valid` is False, `map_foot()` returns (None, None, norm_x, norm_y):
    normalized image coordinates are for visualization ONLY and are never meters.
    """

    calibration_valid: bool = False
    coordinate_mode: str = "image_space"
    calibration_source: str = "none"
    pitch_size_m: Optional[tuple[float, float]] = None
    homography: Optional[np.ndarray] = None
    validation: dict = field(default_factory=dict)

    @classmethod
    def uncalibrated(cls, reason: str = "no_matching_calibration_data") -> "PitchMapper":
        return cls(
            calibration_valid=False,
            coordinate_mode="image_space",
            calibration_source="none",
            validation={"valid": False, "reason": reason},
        )

    @classmethod
    def from_homography(
        cls,
        homography: np.ndarray,
        check_points_image: Iterable[Iterable[float]],
        check_points_pitch: Iterable[Iterable[float]],
        max_residual_m: float = 2.0,
        pitch_size_m: Optional[tuple[float, float]] = None,
        source: str = "manual_landmarks",
    ) -> "PitchMapper":
        """Validate a homography on independent check points before accepting metric mapping."""
        H = np.asarray(homography, dtype=np.float64)
        if H.shape != (3, 3):
            raise ValueError("Homography must be 3x3")
        src = np.asarray(list(check_points_image), dtype=np.float64)
        expected = np.asarray(list(check_points_pitch), dtype=np.float64)
        if src.ndim != 2 or src.shape[1] != 2 or src.shape != expected.shape or len(src) < 4:
            raise ValueError("Need >=4 paired image/pitch check points")
        ones = np.ones((len(src), 1), dtype=np.float64)
        proj = cv2_perspective_transform(H, np.hstack([src, ones]))
        residuals = np.linalg.norm(proj - expected, axis=1)
        max_res = float(residuals.max())
        mean_res = float(residuals.mean())
        valid = max_res <= max_residual_m
        return cls(
            calibration_valid=valid,
            coordinate_mode="metric" if valid else "image_space",
            calibration_source=source,
            pitch_size_m=pitch_size_m,
            homography=H if valid else None,
            validation={
                "valid": valid,
                "num_check_points": int(len(src)),
                "max_residual_m": round(max_res, 4),
                "mean_residual_m": round(mean_res, 4),
                "threshold_m": max_residual_m,
                "reason": "validated" if valid else "residual_exceeds_threshold",
            },
        )

    def map_foot(
        self, foot_x: float, foot_y: float, frame_width: int, frame_height: int
    ) -> tuple[Optional[float], Optional[float], float, float]:
        """Return (pitch_x, pitch_y, norm_x, norm_y). pitch_* are None if uncalibrated."""
        fw, fh = float(frame_width), float(frame_height)
        if fw <= 0 or fh <= 0:
            raise ValueError("Frame dimensions must be positive")
        norm_x, norm_y = float(foot_x) / fw, float(foot_y) / fh
        if not self.calibration_valid or self.homography is None:
            return None, None, norm_x, norm_y
        ones = np.array([[foot_x, foot_y, 1.0]], dtype=np.float64)
        px, py = cv2_perspective_transform(self.homography, ones)[0]
        return float(px), float(py), norm_x, norm_y


def cv2_perspective_transform(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Project Nx3 homogeneous points through 3x3 homography H."""
    mapped = points @ H.T
    z = mapped[:, 2:3]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return mapped[:, :2] / z

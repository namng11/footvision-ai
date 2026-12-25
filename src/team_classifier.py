from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np
from sklearn.cluster import KMeans

TEAM_LABELS = ("team_a", "team_b", "unknown")
TEAM_COLORS = {
    "team_a": (255, 80, 80),    # BGR red
    "team_b": (60, 140, 255),   # BGR blue
    "unknown": (200, 200, 200), # BGR gray
}


@dataclass
class TorsoFeature:
    lab_a: float
    lab_b: float
    saturation: float
    quality: float
    valid: bool = False


def extract_torso_feature(frame: np.ndarray, box: Iterable[float]) -> TorsoFeature:
    """Extract a grass-masked LAB color feature from the torso/upper-body region.

    Returns an invalid feature when the crop is too small, too green, or not
    colorful enough; such crops never force a team assignment.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    bx1 = max(0, int(round(x1 + 0.25 * (x2 - x1))))
    bx2 = min(w, int(round(x1 + 0.75 * (x2 - x1))))
    by1 = max(0, int(round(y1 + 0.15 * (y2 - y1))))
    by2 = min(h, int(round(y1 + 0.65 * (y2 - y1))))
    if bx2 - bx1 < 4 or by2 - by1 < 4:
        return TorsoFeature(0.0, 0.0, 0.0, 0.0, False)

    crop = frame[by1:by2, bx1:bx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Remove pitch/grass and very dark regions.
    green = (hue >= 30) & (hue <= 90) & (sat >= 40) & (val >= 40)
    dark = val < 35
    keep = ~(green | dark)
    n_keep = int(keep.sum())
    if n_keep < 12:
        return TorsoFeature(0.0, 0.0, 0.0, 0.0, False)

    med_sat = float(np.median(sat[keep]))
    coverage = n_keep / float(crop.shape[0] * crop.shape[1])
    quality = coverage * min(1.0, med_sat / 60.0)
    if med_sat < 25.0 or quality < 0.20:
        return TorsoFeature(0.0, 0.0, 0.0, 0.0, False)
    return TorsoFeature(
        lab_a=float(np.median(lab[:, :, 1][keep])),
        lab_b=float(np.median(lab[:, :, 2][keep])),
        saturation=med_sat,
        quality=quality,
        valid=True,
    )


class TeamClassifier:
    """Two-cluster jersey-color classifier with fixed per-video prototypes.

    KMeans is fitted **once** on reliable track-level torso features, never
    independently per frame, keeping cluster-to-team mapping stable across the
    video. Temporal voting per track aggregates frame-level assignments and
    can abstain (`unknown`).
    """

    def __init__(
        self,
        min_reliable_tracks: int = 2,
        min_observations_per_track: int = 3,
        min_cluster_distance: float = 8.0,
        min_votes: int = 2,
        min_vote_fraction: float = 0.65,
        random_state: int = 42,
    ):
        self.min_reliable_tracks = min_reliable_tracks
        self.min_observations_per_track = min_observations_per_track
        self.min_cluster_distance = min_cluster_distance
        self.min_votes = min_votes
        self.min_vote_fraction = min_vote_fraction
        self.random_state = random_state
        self.prototypes: dict[str, np.ndarray] = {}
        self.fit_info: dict = {"fitted": False, "reason": "not_fitted"}

    def fit(self, features_by_track: Mapping[int, Sequence[TorsoFeature]]) -> dict:
        track_vectors: list[tuple[int, np.ndarray, float]] = []
        for track_id, feats in features_by_track.items():
            valid = [f for f in feats if f.valid]
            if len(valid) < self.min_observations_per_track:
                continue
            vec = np.array([[f.lab_a, f.lab_b] for f in valid], dtype=np.float64)
            med = np.median(vec, axis=0)
            quality = float(np.mean([f.quality for f in valid]))
            if quality < 0.25:
                continue
            track_vectors.append((int(track_id), med, quality))

        self.prototypes = {}
        required = max(2, self.min_reliable_tracks)
        if len(track_vectors) < required:
            self.fit_info = {
                "fitted": False,
                "reason": "insufficient_reliable_tracks",
                "reliable_tracks": len(track_vectors),
                "required": required,
            }
            return self.fit_info

        X = np.array([v[1] for v in track_vectors], dtype=np.float64)
        if len(np.unique(X, axis=0)) < 2:
            self.fit_info = {
                "fitted": False,
                "reason": "identical_color_features",
                "reliable_tracks": len(track_vectors),
            }
            return self.fit_info
        km = KMeans(n_clusters=2, n_init=10, random_state=self.random_state).fit(X)
        centers = km.cluster_centers_.astype(np.float64)
        separation = float(np.linalg.norm(centers[0] - centers[1]))
        if separation < self.min_cluster_distance:
            self.fit_info = {
                "fitted": False,
                "reason": "clusters_too_close",
                "reliable_tracks": len(track_vectors),
                "separation": round(separation, 4),
                "min_cluster_distance": self.min_cluster_distance,
            }
            return self.fit_info

        # Deterministic mapping along the separation axis: lower projection -> team_a.
        axis = (centers[1] - centers[0]) / separation
        proj = sorted([float(np.dot(c, axis)) for c in centers])
        mid = 0.5 * (proj[0] + proj[1])
        ordered = sorted(centers, key=lambda c: float(np.dot(c, axis)))
        self.prototypes = {"team_a": ordered[0], "team_b": ordered[1]}
        self.fit_info = {
            "fitted": True,
            "reason": "ok",
            "reliable_tracks": len(track_vectors),
            "separation": round(separation, 4),
            "mid_projection": round(mid, 4),
            "cluster_sizes": {
                "team_a": int((km.labels_ == (0 if np.allclose(centers[0], ordered[0]) else 1)).sum()),
                "team_b": int((km.labels_ == (0 if np.allclose(centers[0], ordered[1]) else 1)).sum()),
            },
        }
        return self.fit_info

    def assign_track(self, feats: Sequence[TorsoFeature]) -> tuple[str, float]:
        if not self.prototypes:
            return "unknown", 0.0
        valid = [f for f in feats if f.valid]
        if len(valid) < self.min_votes:
            return "unknown", 0.0
        votes = {"team_a": 0.0, "team_b": 0.0}
        weights = 0.0
        for f in valid:
            vec = np.array([f.lab_a, f.lab_b], dtype=np.float64)
            d_a = float(np.linalg.norm(vec - self.prototypes["team_a"]))
            d_b = float(np.linalg.norm(vec - self.prototypes["team_b"]))
            if d_a == d_b:
                continue
            votes["team_a" if d_a < d_b else "team_b"] += f.quality
            weights += f.quality
        if weights <= 0.0:
            return "unknown", 0.0
        best = max(votes, key=votes.get)
        fraction = votes[best] / weights
        mean_quality = weights / len(valid)
        confidence = fraction * mean_quality
        if fraction < self.min_vote_fraction:
            return "unknown", round(confidence, 4)
        return best, round(confidence, 4)

    def fit_and_assign(
        self, features_by_track: Mapping[int, Sequence[TorsoFeature]]
    ) -> dict[int, tuple[str, float]]:
        self.fit(features_by_track)
        return {
            int(track_id): self.assign_track(feats)
            for track_id, feats in features_by_track.items()
        }

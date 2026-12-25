from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from src.detector import Detection, PlayerDetector
from src.team_classifier import TEAM_LABELS, TeamClassifier, TorsoFeature, extract_torso_feature
from src.tracker import ByteTrackWrapper, Track
from src.video import VideoMetadata, VideoReader
from src.visualizer import draw_tracks

TRACKING_CSV_FIELDS = [
    "frame_id",
    "timestamp",
    "track_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "foot_x",
    "foot_y",
    "team",
    "team_confidence",
    "pitch_x",
    "pitch_y",
    "coordinate_mode",
    "calibration_valid",
]


@dataclass
class DetectionCache:
    """Per-frame sliced detections + torso features, cached once for tracker sweeps."""

    meta: VideoMetadata
    frame_ids: list[int]
    detections_by_frame: dict[int, list[Detection]]
    features_by_frame: dict[int, list[TorsoFeature]]
    detection_time_sec: float
    detector_config: dict


def detect_and_cache(
    detector: PlayerDetector,
    video_path: str | Path,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> DetectionCache:
    """Run sliced detection once over a contiguous frame range, caching full-frame boxes."""
    with VideoReader(video_path) as reader:
        meta = reader.get_metadata()
        last = meta.frame_count if end_frame is None else min(int(end_frame), meta.frame_count)
        if last <= start_frame:
            raise ValueError("end_frame must be greater than start_frame")
        frame_ids: list[int] = []
        detections_by_frame: dict[int, list[Detection]] = {}
        features_by_frame: dict[int, list[TorsoFeature]] = {}
        t0 = time.perf_counter()
        for fid, ts, frame in reader.frames(max_frames=last - start_frame, start_frame=start_frame):
            dets = detector.detect_frame(frame, frame_id=fid, timestamp=ts, sliced=True)
            frame_ids.append(fid)
            detections_by_frame[fid] = dets
            features_by_frame[fid] = [extract_torso_feature(frame, (d.x1, d.y1, d.x2, d.y2)) for d in dets]
        elapsed = time.perf_counter() - t0
    return DetectionCache(
        meta=meta,
        frame_ids=frame_ids,
        detections_by_frame=detections_by_frame,
        features_by_frame=features_by_frame,
        detection_time_sec=elapsed,
        detector_config={
            "weights": detector.weights,
            "confidence": detector.confidence,
            "nms_iou": detector.nms_iou,
            "imgsz": detector.image_size,
            "tile_width": detector.tile_width,
            "tile_height": detector.tile_height,
            "horizontal_overlap": detector.horizontal_overlap,
            "allowed_classes": sorted(detector.allowed_classes) if detector.allowed_classes else None,
        },
    )


def _track_to_row(track: Track, width: int, height: int) -> dict:
    return {
        "frame_id": track.frame_id,
        "timestamp": round(track.timestamp, 4),
        "track_id": track.track_id,
        "confidence": round(track.confidence, 6),
        "x1": round(track.x1, 2),
        "y1": round(track.y1, 2),
        "x2": round(track.x2, 2),
        "y2": round(track.y2, 2),
        "foot_x": round(track.foot_x, 2),
        "foot_y": round(track.foot_y, 2),
        "team": "unknown",
        "team_confidence": 0.0,
        "pitch_x": None,
        "pitch_y": None,
        "coordinate_mode": "image_space",
        "calibration_valid": False,
        "frame_width": width,
        "frame_height": height,
    }


def run_tracker_on_cache(
    cache: DetectionCache,
    tracker: ByteTrackWrapper,
    team_classifier: Optional[TeamClassifier] = None,
    pitch_mapper=None,
) -> tuple[list[dict], dict]:
    """Update the tracker once per cached frame, then assign teams and pitch coordinates."""
    if pitch_mapper is None:
        from src.pitch_mapper import PitchMapper

        pitch_mapper = PitchMapper.uncalibrated()
    width, height = cache.meta.width, cache.meta.height
    fps = cache.meta.fps or 25.0
    feature_records: list[tuple[dict, TorsoFeature]] = []
    features_by_track: dict[int, list[TorsoFeature]] = {}
    t0 = time.perf_counter()
    for fid in cache.frame_ids:
        dets = cache.detections_by_frame.get(fid, [])
        feats = cache.features_by_frame.get(fid, [])
        tracks = tracker.update(dets, fid, fid / fps, (width, height))
        for tr in tracks:
            row = _track_to_row(tr, width, height)
            feat = (
                feats[tr.detection_idx]
                if 0 <= tr.detection_idx < len(feats)
                else TorsoFeature(0.0, 0.0, 0.0, 0.0, False)
            )
            feature_records.append((row, feat))
            features_by_track.setdefault(tr.track_id, []).append(feat)
    tracking_time = time.perf_counter() - t0

    team_map: dict[int, tuple[str, float]] = {}
    team_fit_info: dict = {"fitted": False, "reason": "classifier_disabled"}
    if team_classifier is not None:
        team_fit_info = team_classifier.fit(features_by_track)
        team_map = {
            tid: team_classifier.assign_track(feats) for tid, feats in features_by_track.items()
        }

    rows: list[dict] = []
    for row, _feat in feature_records:
        team, team_conf = team_map.get(int(row["track_id"]), ("unknown", 0.0))
        row["team"] = team
        row["team_confidence"] = team_conf
        px, py, _nx, _ny = pitch_mapper.map_foot(row["foot_x"], row["foot_y"], width, height)
        row["pitch_x"] = None if px is None else round(px, 4)
        row["pitch_y"] = None if py is None else round(py, 4)
        row["coordinate_mode"] = pitch_mapper.coordinate_mode
        row["calibration_valid"] = bool(pitch_mapper.calibration_valid)
        rows.append(row)
    rows.sort(key=lambda r: (r["frame_id"], r["track_id"]))

    expected = list(range(cache.frame_ids[0], cache.frame_ids[-1] + 1)) if cache.frame_ids else []
    continuity_ok = cache.frame_ids == expected
    total_time = cache.detection_time_sec + tracking_time
    stats = {
        "start_frame": cache.frame_ids[0] if cache.frame_ids else None,
        "end_frame_exclusive": (cache.frame_ids[-1] + 1) if cache.frame_ids else None,
        "num_frames": len(cache.frame_ids),
        "frame_continuity_ok": continuity_ok,
        "detection_time_sec": round(cache.detection_time_sec, 3),
        "tracking_time_sec": round(tracking_time, 3),
        "detection_fps": round(len(cache.frame_ids) / max(1e-6, cache.detection_time_sec), 3),
        "end_to_end_fps": round(len(cache.frame_ids) / max(1e-6, total_time), 3),
        "total_detections": sum(len(v) for v in cache.detections_by_frame.values()),
        "avg_detections_per_frame": round(
            sum(len(v) for v in cache.detections_by_frame.values()) / max(1, len(cache.frame_ids)), 3
        ),
        "total_track_rows": len(rows),
        "unique_track_ids": len({int(r["track_id"]) for r in rows}),
        "team_counts": {label: sum(1 for r in rows if r["team"] == label) for label in TEAM_LABELS},
        "team_fit": team_fit_info,
        "coordinate_mode": pitch_mapper.coordinate_mode,
        "calibration_valid": bool(pitch_mapper.calibration_valid),
        "tracker_config": dict(tracker.config),
        "detector_config": dict(cache.detector_config),
    }
    return rows, stats


def export_tracking_csv(rows: Sequence[dict], path: str | Path) -> Path:
    """Export the Phase 3 tracking CSV schema (None values written as empty cells)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRACKING_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in TRACKING_CSV_FIELDS})
    return out


def render_annotated_video(
    video_path: str | Path,
    rows: Sequence[dict],
    output_path: str | Path,
    start_frame: int,
    num_frames: int,
    calibration_valid: bool = False,
) -> Path:
    """Write an annotated demo video from cached tracking rows (one sequential pass)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    by_frame: dict[int, list[dict]] = {}
    for r in rows:
        by_frame.setdefault(int(r["frame_id"]), []).append(r)
    with VideoReader(video_path) as reader:
        meta = reader.get_metadata()
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps or 25.0, (meta.width, meta.height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {out}")
        try:
            for fid, _ts, frame in reader.frames(max_frames=num_frames, start_frame=start_frame):
                annotated = draw_tracks(
                    frame, by_frame.get(fid, []), fid, calibration_valid=calibration_valid
                )
                writer.write(annotated)
        finally:
            writer.release()
    return out

from __future__ import annotations

import numpy as np
import pytest
import yaml
from pathlib import Path

from src.detector import Detection
from src.pitch_mapper import PitchMapper
from src.pitch_roi import PitchROI, foot_point, render_roi_preview
from src.tracker import ByteTrackWrapper
from src.tracking_pipeline import DetectionCache, run_tracker_on_cache, TRACKING_CSV_FIELDS
from src.team_classifier import TorsoFeature
from src.video import VideoMetadata

SQUARE = [(100.0, 100.0), (500.0, 100.0), (500.0, 400.0), (100.0, 400.0)]


def test_refinement_config_matches_annotation_and_baseline():
    configs = Path(__file__).resolve().parents[1] / "configs"
    def load(name):
        return yaml.safe_load((configs / name).read_text(encoding="utf-8"))

    cfg = load("phase3_refinement.yaml")
    baseline = load("phase3.yaml")
    for key in ("model", "slicing", "tracker", "team"):
        assert cfg[key] == baseline[key]
    ann = load("roi_118575.yaml")["roi"]
    roi = PitchROI.from_config(cfg["roi"])
    assert roi.enabled and roi.source_frame == ann["source_frame"] == 1500
    assert roi.tolerance_px == ann["tolerance_px"] == 12
    assert len(roi.polygon) == 34 and cfg["roi"]["polygon"] == ann["polygon"]
    roi.validate_video("118575.mp4", 4096, 1080)
    with pytest.raises(ValueError):
        roi.validate_video("118578.mp4", 4096, 1080)
    with pytest.raises(ValueError):
        roi.validate_video("118575.mp4", 1024, 270)


def _det(fid: int, x1: float, y1: float, x2: float, y2: float, conf: float = 0.8) -> Detection:
    return Detection(fid, fid / 25.0, 0, "player", conf, x1, y1, x2, y2)


def test_point_inside_outside_polygon_and_bottom_center():
    roi = PitchROI(polygon=SQUARE, tolerance_px=0.0, enabled=True)
    d = _det(1, 190, 50, 210, 200)  # box top outside, foot (200, 200) inside
    assert foot_point(d) == (200.0, 200.0)
    assert roi.contains_foot(200, 200) is True
    assert roi.contains_foot(50, 200) is False
    kept, removed = roi.filter_detections([d, _det(1, 10, 10, 30, 50)])
    assert kept == [d] and removed == 1
    # Curved boundary: concave polygon must not be replaced by bounding rectangle.
    concave = [(0, 0), (400, 0), (400, 400), (250, 400), (250, 150), (150, 150), (150, 400), (0, 400)]
    c = PitchROI(polygon=concave, tolerance_px=0.0, enabled=True)
    assert c.contains_foot(200, 300) is False  # inside rectangle, outside concave cutout
    assert c.contains_foot(50, 300) is True


def test_boundary_tolerance():
    strict = PitchROI(polygon=SQUARE, tolerance_px=0.0, enabled=True)
    tolerant = PitchROI(polygon=SQUARE, tolerance_px=15.0, enabled=True)
    assert strict.contains_foot(100, 250) is True   # exactly on boundary
    assert strict.contains_foot(88, 250) is False   # 12 px outside
    assert tolerant.contains_foot(88, 250) is True  # 12 px outside, within 15 px tolerance
    assert tolerant.contains_foot(80, 250) is False
    assert tolerant.foot_distance(88, 250) == pytest.approx(-12.0, abs=0.5)


def test_roi_disabled_and_empty_detections():
    disabled = PitchROI.disabled()
    dets = [_det(1, 0, 0, 10, 10), _det(1, 5000, 5000, 5010, 5010)]
    assert disabled.filter_detections(dets) == (dets, 0)
    assert disabled.contains_foot(99999, 99999) is True
    enabled = PitchROI(polygon=SQUARE, tolerance_px=12.0, enabled=True)
    assert enabled.filter_detections([]) == ([], 0)
    with pytest.raises(ValueError):
        PitchROI(polygon=[(0, 0), (1, 1)], enabled=True)


def test_config_roundtrip_and_preview(tmp_path):
    roi = PitchROI(polygon=SQUARE, tolerance_px=12.0, enabled=True, name="test", source_frame=1500)
    assert PitchROI.from_config(roi.to_config()) == roi
    frame = np.full((1080, 4096, 3), (40, 160, 60), dtype=np.uint8)
    out = render_roi_preview(frame, roi, tmp_path / "preview.png", [_det(0, 190, 50, 210, 200)])
    assert out.exists() and out.stat().st_size > 0


def test_cache_roi_filtering_and_tracker_update():
    cache = DetectionCache(
        meta=VideoMetadata("dummy.mp4", 25.0, 4096, 1080, 100, 4.0),
        frame_ids=[0, 1, 2, 3],
        detections_by_frame={
            fid: [_det(fid, 190 + 2 * fid, 50, 210 + 2 * fid, 200), _det(fid, 2400, 800, 2410, 880)]
            for fid in range(4)
        },
        features_by_frame={
            fid: [TorsoFeature(120, 140, 90, 0.8, True), TorsoFeature(0, 0, 0, 0, False)] for fid in range(4)
        },
        detection_time_sec=0.1,
        detector_config={},
    )
    roi = PitchROI(polygon=SQUARE, tolerance_px=5.0, enabled=True)
    filtered = cache.with_roi(roi)
    assert filtered.detections_before_roi == 8
    assert filtered.removed_by_roi == 4
    assert all(len(v) == 1 for v in filtered.detections_by_frame.values())
    assert all(len(v) == 1 for v in filtered.features_by_frame.values())

    rows, stats = run_tracker_on_cache(filtered, ByteTrackWrapper())
    assert stats["removed_by_roi"] == 4 and stats["detections_before_roi"] == 8
    assert stats["frame_continuity_ok"] is True
    assert all(set(TRACKING_CSV_FIELDS).issubset(r) for r in rows)
    assert all(r["pitch_x"] is None and not r["calibration_valid"] for r in rows)
    assert stats["unique_track_ids"] >= 1

    rows0, stats0 = run_tracker_on_cache(cache, ByteTrackWrapper())
    assert stats0["removed_by_roi"] == 0 and len(rows0) > len(rows)


def test_calibration_invalid_until_verified():
    mapper = PitchMapper.uncalibrated("pending_official_calibration")
    assert mapper.calibration_valid is False and mapper.coordinate_mode == "image_space"
    assert mapper.map_foot(2461, 879, 4096, 1080)[:2] == (None, None)

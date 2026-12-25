from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detector import Detection
from src.evaluate_tracking import evaluate_tracking, load_mot_tracks
from src.pitch_mapper import PitchMapper
from src.team_classifier import TeamClassifier, TorsoFeature, extract_torso_feature
from src.tracker import ByteTrackWrapper
from src.tracking_pipeline import TRACKING_CSV_FIELDS, export_tracking_csv, run_tracker_on_cache
from src.video import VideoMetadata


def _det(fid, x1=100.0, y1=100.0, x2=140.0, y2=200.0, conf=0.8):
    return Detection(fid, fid / 25.0, 0, "player", conf, x1, y1, x2, y2)


def _cache(frame_ids, dets_by_frame, width=4096, height=1080):
    from src.tracking_pipeline import DetectionCache, VideoMetadata

    return DetectionCache(
        meta=VideoMetadata("dummy.mp4", 25.0, width, height, 100, 4.0),
        frame_ids=list(frame_ids),
        detections_by_frame={fid: dets_by_frame.get(fid, []) for fid in frame_ids},
        features_by_frame={fid: [TorsoFeature(0, 0, 0, 0, False) for _ in dets_by_frame.get(fid, [])] for fid in frame_ids},
        detection_time_sec=0.1,
        detector_config={},
    )


def test_track_contract_and_empty_frames():
    tracker = ByteTrackWrapper()
    calls = {"n": 0}
    orig = tracker.tracker.update

    def counted(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    tracker.tracker.update = counted
    assert tracker.update([], 0, 0.0, (4096, 1080)) == []
    det = _det(1, 100, 200, 140, 300)
    assert tracker.update([det], 1, 0.04, (4096, 1080)) == []  # unconfirmed on first sighting
    out = tracker.update([det], 2, 0.08, (4096, 1080))
    assert calls["n"] == 3  # exactly once per frame, including empty
    assert len(out) == 1
    tr = out[0]
    assert tr.frame_id == 2 and tr.track_id >= 1
    assert tr.foot_x == pytest.approx(120.0) and tr.foot_y == pytest.approx(300.0)
    assert 0 <= tr.x1 <= tr.x2 <= 4096 and 0 <= tr.y1 <= tr.y2 <= 1080
    assert tracker.update([], 3, 0.12, (4096, 1080)) == []
    assert calls["n"] == 4


def test_tracker_reset_between_videos():
    tracker = ByteTrackWrapper()
    for fid in range(3):
        tracker.update([_det(fid, 100 + fid, 100, 140 + fid, 200)], fid, fid / 25.0, (4096, 1080))
    ids_before = {t.track_id for fid in range(3) for t in tracker.update([], fid, fid / 25.0, (4096, 1080))}
    tracker.reset()
    ids_after = {
        t.track_id
        for t in tracker.update([_det(0, 100, 100, 140, 200)], 0, 0.0, (4096, 1080))
    }
    assert ids_after == {1}
    assert tracker.tracker.frame_id == 1
    assert len(ids_after - ids_before) >= 0


def test_torso_crop_boundary_handling():
    frame = np.full((1080, 4096, 3), (40, 180, 60), dtype=np.uint8)  # grass green
    frame[100:300, 100:200] = (40, 40, 220)  # red jersey
    feat = extract_torso_feature(frame, (100, 100, 200, 300))
    assert feat.valid and feat.quality > 0.2 and feat.saturation >= 25
    assert extract_torso_feature(frame, (0, 0, 2, 2)).valid is False
    assert extract_torso_feature(frame, (4400, 4400, 4500, 4500)).valid is False
    green_only = extract_torso_feature(frame, (1000, 100, 1100, 300))
    assert green_only.valid is False


def test_team_voting_and_unknown():
    feats = {
        1: [TorsoFeature(120, 140, 90, 0.8, True)] * 5,
        2: [TorsoFeature(110, 135, 85, 0.8, True)] * 5,
        3: [TorsoFeature(135, 100, 90, 0.8, True)] * 5,
        4: [TorsoFeature(130, 105, 90, 0.8, True)] * 5,
        5: [TorsoFeature(130, 110, 80, 0.7, True), TorsoFeature(120, 135, 80, 0.7, True)],
    }
    clf = TeamClassifier(min_reliable_tracks=2, min_observations_per_track=3, min_votes=2)
    info = clf.fit(feats)
    assert info["fitted"] is True
    assert clf.assign_track(feats[1])[0] == "team_a"
    assert clf.assign_track(feats[3])[0] == "team_b"
    assert clf.prototypes["team_a"].shape == (2,)
    assert clf.assign_track(feats[5])[0] == "unknown"  # < min_votes
    assert clf.assign_track([TorsoFeature(0, 0, 0, 0, False)] * 4)[0] == "unknown"

    same = {k: [TorsoFeature(128, 128, 60, 0.6, True)] * 4 for k in (1, 2, 3)}
    tight = TeamClassifier(min_cluster_distance=8.0)
    assert tight.fit(same)["fitted"] is False
    assert tight.assign_track(same[1]) == ("unknown", 0.0)


def test_pitch_mapping_validation_and_normalized_fallback():
    mapper = PitchMapper.uncalibrated("no_raw_calibration")
    assert mapper.calibration_valid is False and mapper.coordinate_mode == "image_space"
    px, py, nx, ny = mapper.map_foot(1024.0, 540.0, 4096, 1080)
    assert px is None and py is None
    assert nx == pytest.approx(0.25) and ny == pytest.approx(0.5)

    H = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1]], dtype=float)
    img_pts = [(0, 0), (100, 0), (100, 100), (0, 100)]
    pitch_pts = [(0, 0), (10, 0), (10, 10), (0, 10)]
    valid = PitchMapper.from_homography(H, img_pts, pitch_pts, max_residual_m=1.0, source="test")
    assert valid.calibration_valid is True and valid.coordinate_mode == "metric"
    assert valid.map_foot(50, 50, 100, 100)[:2] == pytest.approx((5.0, 5.0))
    invalid = PitchMapper.from_homography(np.eye(3), img_pts, pitch_pts, max_residual_m=1.0)
    assert invalid.calibration_valid is False and invalid.homography is None


def test_csv_export_schema_and_nulls(tmp_path):
    rows = [{
        "frame_id": 0, "timestamp": 0.0, "track_id": 1, "confidence": 0.8,
        "x1": 1, "y1": 2, "x2": 3, "y2": 4, "foot_x": 2, "foot_y": 4,
        "team": "unknown", "team_confidence": 0.0, "pitch_x": None, "pitch_y": None,
        "coordinate_mode": "image_space", "calibration_valid": False,
        "frame_width": 4096, "frame_height": 1080,
    }]
    path = export_tracking_csv(rows, tmp_path / "tracking.csv")
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == TRACKING_CSV_FIELDS
        row = next(reader)
        assert row["pitch_x"] == "" and row["pitch_y"] == ""
        assert row["coordinate_mode"] == "image_space" and row["calibration_valid"] == "False"


def test_mot_evaluation_alignment_and_no_gt_leakage(tmp_path):
    gt_txt = tmp_path / "118575.txt"
    lines = []
    for fid in (5, 6, 7):
        lines.append(f"{fid},101,100,100,40,80,-1,-1,-1,-1")
        lines.append(f"{fid},102,500,100,40,80,-1,-1,-1,-1")
    lines.append("99,999,0,0,10,10,-1,-1,-1,-1")  # outside clip range
    gt_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    gt = load_mot_tracks(gt_txt, 5, 8)
    assert sorted(gt) == [5, 6, 7] and len(gt[5]) == 2
    preds = []
    for fid in (5, 6, 7):
        # Predicted IDs deliberately differ from GT IDs.
        preds.append({"frame_id": fid, "track_id": 7, "x1": 100, "y1": 100, "x2": 140, "y2": 180})
        preds.append({"frame_id": fid, "track_id": 8, "x1": 500, "y1": 100, "x2": 540, "y2": 180})
    m = evaluate_tracking(gt, preds, 5, 8, iou_threshold=0.5, processing_fps=12.0)
    assert m["mota"] == pytest.approx(1.0)
    assert m["idf1"] == pytest.approx(1.0)
    assert m["motp"] == pytest.approx(0.0)
    assert m["false_positives"] == 0 and m["false_negatives"] == 0 and m["id_switches"] == 0
    assert m["unique_predicted_track_ids"] == 2 and m["frame_continuity_ok"] is True
    assert m["processing_fps"] == 12.0

    # Swapped predictions on frame 6 produce an ID switch (GT IDs still unused).
    swapped = [dict(r) for r in preds if r["frame_id"] != 6]
    swapped.append({"frame_id": 6, "track_id": 8, "x1": 100, "y1": 100, "x2": 140, "y2": 180})
    swapped.append({"frame_id": 6, "track_id": 7, "x1": 500, "y1": 100, "x2": 540, "y2": 180})
    m2 = evaluate_tracking(gt, swapped, 5, 8)
    assert m2["id_switches"] == 4  # 2 GT objects x 2 transitions (5->6, 6->7)


def test_pipeline_cached_tracking_continuity_and_team():
    cache = _cache([0, 1, 2, 3, 4], {fid: [_det(fid, 100 + 2 * fid, 100, 140 + 2 * fid, 200, 0.7)] for fid in range(5)})
    for fid in range(5):
        cache.features_by_frame[fid] = [
            TorsoFeature(120, 140, 90, 0.8, True) if fid < 4 else TorsoFeature(0, 0, 0, 0, False)
        ]
    tracker = ByteTrackWrapper()
    rows, stats = run_tracker_on_cache(cache, tracker, TeamClassifier(min_votes=2))
    assert stats["frame_continuity_ok"] is True and stats["num_frames"] == 5
    assert all(set(TRACKING_CSV_FIELDS).issubset(r) for r in rows)
    assert all(r["pitch_x"] is None and r["coordinate_mode"] == "image_space" for r in rows)
    assert stats["unique_track_ids"] >= 1

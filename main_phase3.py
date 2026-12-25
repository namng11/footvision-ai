from __future__ import annotations

import argparse
from pathlib import Path

from main import load_config
from src.detector import PlayerDetector
from src.pitch_mapper import PitchMapper
from src.pitch_roi import PitchROI
from src.team_classifier import TeamClassifier
from src.tracker import ByteTrackWrapper
from src.tracking_pipeline import (
    detect_and_cache,
    export_tracking_csv,
    render_annotated_video,
    run_tracker_on_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FootVision AI - Phase 3 tracking pipeline")
    parser.add_argument("--config", default="configs/phase3.yaml")
    parser.add_argument("--video", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None, help="Override end_frame = start_frame + max_frames")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--no-team", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    m, s, t_cfg, team_cfg, vid, rt = (
        cfg.get("model", {}),
        cfg.get("slicing", {}),
        cfg.get("tracker", {}),
        cfg.get("team", {}),
        cfg.get("video", {}),
        cfg.get("runtime", {}),
    )
    video_path = args.video or vid.get("input", "data/samples/match.mp4")
    output_video = args.output or vid.get("output", "outputs/phase3_tracking.mp4")
    output_csv = args.csv or vid.get("csv_output", "outputs/phase3_tracking.csv")
    start_frame = args.start_frame if args.start_frame is not None else int(rt.get("start_frame", 0))
    end_frame = args.end_frame if args.end_frame is not None else rt.get("end_frame")
    if args.max_frames is not None:
        end_frame = start_frame + args.max_frames
    end_frame = None if end_frame is None else int(end_frame)

    detector = PlayerDetector(
        weights=m.get("weights", "models/best.pt"),
        confidence=float(m.get("confidence", 0.10)),
        iou=float(m.get("iou", 0.45)),
        image_size=int(m.get("image_size", 640)),
        device=m.get("device", "auto"),
        allowed_classes=m.get("classes", ["player"]),
        tile_width=int(s.get("tile_width", 1024)),
        tile_height=int(s.get("tile_height", 1080)),
        horizontal_overlap=float(s.get("horizontal_overlap", 0.20)),
        nms_iou=float(m.get("nms_iou", m.get("iou", 0.45))),
    )
    tracker = ByteTrackWrapper(
        track_high_thresh=float(t_cfg.get("track_high_thresh", 0.50)),
        track_low_thresh=float(t_cfg.get("track_low_thresh", 0.10)),
        new_track_thresh=float(t_cfg.get("new_track_thresh", 0.55)),
        track_buffer=int(t_cfg.get("track_buffer", 30)),
        match_thresh=float(t_cfg.get("match_thresh", 0.80)),
        fuse_score=bool(t_cfg.get("fuse_score", True)),
    )
    roi = PitchROI.from_config(cfg.get("roi"))
    if roi.enabled and roi.video and Path(video_path).name != roi.video:
        print(f"Skipping ROI restricted to {roi.video}")
        roi = PitchROI.disabled()
    cache = detect_and_cache(detector, video_path, start_frame=start_frame, end_frame=end_frame, roi=roi)
    tracker.frame_rate = cache.meta.fps
    team_clf = None if args.no_team or not team_cfg.get("enabled", True) else TeamClassifier(
        min_reliable_tracks=int(team_cfg.get("min_reliable_tracks", 2)),
        min_observations_per_track=int(team_cfg.get("min_observations_per_track", 3)),
        min_cluster_distance=float(team_cfg.get("min_cluster_distance", 8.0)),
        min_votes=int(team_cfg.get("min_votes", 2)),
        min_vote_fraction=float(team_cfg.get("min_vote_fraction", 0.65)),
        random_state=int(team_cfg.get("random_state", 42)),
    )
    mapper = PitchMapper.uncalibrated()
    rows, stats = run_tracker_on_cache(cache, tracker, team_clf, mapper)

    if not args.no_csv and rt.get("save_csv", True):
        export_tracking_csv(rows, output_csv)
    if not args.no_video and rt.get("save_video", True):
        render_annotated_video(
            video_path,
            rows,
            output_video,
            start_frame=cache.frame_ids[0],
            num_frames=len(cache.frame_ids),
            calibration_valid=mapper.calibration_valid,
        )
    print("[RESULT] Phase 3 tracking completed")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if not args.no_csv and rt.get("save_csv", True):
        print(f"  csv: {output_csv} ({len(rows)} rows)")
    if not args.no_video and rt.get("save_video", True):
        print(f"  annotated_video: {output_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate Phase 4 observation analytics from an existing tracking CSV."""
import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import pandas as pd
import yaml

from src.analytics import TEAMS, prepare_observations, statistics
from src.movement_plots import heatmap, trajectory, length_plot
from src.paths import resolve_drive_root
from src.pitch_roi import PitchROI


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/phase4.yaml"))
    p.add_argument("--csv", type=Path, help="Custom CSV disables default video and ROI")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="Original video with absolute frame IDs")
    source.add_argument("--image", type=Path)
    p.add_argument("--frame", type=int)
    p.add_argument("--fps", type=float)
    p.add_argument("--roi", type=Path, help="Video-scoped YAML; requires original video")
    p.add_argument("--no-roi", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--track-id", type=int)
    p.add_argument("--team", choices=TEAMS)
    p.add_argument("--frames", nargs=2, type=int, metavar=("START", "STOP"))
    p.add_argument("--seconds", nargs=2, type=float, metavar=("START", "STOP"))
    p.add_argument("--sync", action="store_true", help="Publish the default validation run to Drive")
    return p.parse_args()


def background(video, image, index, cfg):
    if video:
        cap = cv2.VideoCapture(str(video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            _, frame = cap.read()
        finally:
            cap.release()
    elif image:
        frame, fps = cv2.imread(str(image)), cfg["fps"]
    else:
        w, h = cfg["frame_size"]
        return np.full((h, w, 3), 40, np.uint8), cfg["fps"]
    if frame is None or fps <= 0:
        raise ValueError(f"Cannot read representative frame {index} from {video or image}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), fps


def roi_mask(path, video, size):
    if not path:
        return None
    config = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    roi = PitchROI.from_config(config["roi"])
    if not roi.enabled:
        return None
    if not video or not roi.video:
        raise ValueError("A scoped ROI requires its matching source video")
    roi.validate_video(video, *size)
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(mask, [roi.contour.astype(np.int32)], 1)
    return mask


def main():
    start = time.perf_counter()
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    root = resolve_drive_root()
    custom = any(v is not None for v in (args.csv, args.video, args.image, args.frame, args.fps,
                                         args.roi, args.track_id, args.team, args.frames, args.seconds)) or args.no_roi
    if args.sync and (custom or args.config != Path("configs/phase4.yaml")):
        raise ValueError("--sync is reserved for the full validation demo")
    if not args.csv and root is None:
        raise FileNotFoundError("Drive unavailable; specify --csv")
    csv = args.csv or root / cfg["tracking_csv"]
    video = args.video
    if not (video or args.csv or args.image):
        video = root / cfg["video"]
    raw = pd.read_csv(csv)
    index = args.frame if args.frame is not None else (cfg["frame"] if not args.csv else 0)
    frame, fps = background(video, args.image, index, cfg)
    if args.fps is not None:
        if video and not np.isclose(args.fps, fps):
            raise ValueError("FPS conflicts with source video")
        fps = args.fps
    size = frame.shape[1], frame.shape[0]
    roi = args.roi or (cfg.get("roi_config") if not (args.csv or args.video or args.image) else None)
    mask = roi_mask(None if args.no_roi else roi, video, size)
    d, audit = prepare_observations(raw, size, fps, cfg["max_step_px"], track_id=args.track_id,
                                    team=args.team, frames=args.frames or (None, None),
                                    seconds=args.seconds or (None, None))
    if d.empty:
        raise ValueError(f"No valid observations in selection: {audit}")
    tracks, teams, summary = statistics(d, fps, cfg["short_track_frames"])
    out = args.out or Path("outputs/phase4_custom" if custom else "outputs/phase4")
    out.mkdir(parents=True, exist_ok=True)
    files = []

    def artifact(name):
        files.append(name)
        return out / name

    tracks.to_csv(artifact("track_statistics.csv"), index=False)
    teams.to_csv(artifact("team_statistics.csv"), index=False)
    d.to_csv(artifact("observations.csv"), index=False)
    length_plot(tracks, cfg["short_track_frames"]).savefig(artifact("track_length_distribution.png"))
    visible = tracks.loc[tracks.observed_frames >= cfg["min_visual_frames"]]
    view = d[d.track_id.isin(visible.track_id)]
    groups = {"all_tracks": view}
    for team in TEAMS:
        if team in view.team.values:
            groups[team] = view[view.team == team]
    # One longest-observed example per team; selection never uses displacement.
    examples = visible.sort_values(["observed_frames", "track_id"], ascending=[False, True])
    for tid in examples.drop_duplicates("team").head(cfg["individual_examples"]).track_id:
        groups[f"track_{tid}"] = view[view.track_id == tid]
    for name, subset in groups.items():
        if subset.empty:
            continue
        label = name.replace("_", " ").title()
        heatmap(frame, subset, label, cfg["heatmap_bins"], cfg["sigma_bins"], mask).savefig(
            artifact(name + "_heatmap.png"))
        trajectory(frame, subset, label).savefig(artifact(name + "_trajectory.png"))
    report = artifact("analytics_summary.json")
    summary.update(input_csv=csv.name, background=(video or args.image).name if video or args.image else None,
                   frame_size=size, fps=fps, representative_frame=index if video else None,
                   first_frame=int(d.frame_id.min()), last_frame=int(d.frame_id.max()),
                   calibration_valid=False, coordinate_mode="image_space", path_unit="px",
                   audit=audit, roi_display_mask=mask is not None, artifacts=files,
                   settings={k:cfg[k] for k in ("max_step_px", "short_track_frames", "min_visual_frames",
                                                  "heatmap_bins", "sigma_bins")},
                   selection=dict(track_id=args.track_id, team=args.team, frames=args.frames, seconds=args.seconds),
                   runtime_sec=round(time.perf_counter()-start, 3))
    report.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    if args.sync:
        dest = root / "experiments/phase4"
        dest.mkdir(exist_ok=True, parents=True)
        for name in files:
            shutil.copyfile(out / name, dest / name)
        reports = root / "reports"
        reports.mkdir(exist_ok=True)
        shutil.copyfile(report, reports / "phase4_summary.json")
        status = dict(status="PHASE_4_COMPLETED", coordinate_mode="image_space",
                      calibration_valid=False, artifacts="experiments/phase4", summary="reports/phase4_summary.json")
        (reports / "phase4_status.json").write_text(json.dumps(status, indent=2), encoding="utf8")
    print(report, summary["runtime_sec"], "seconds", audit)


if __name__ == "__main__":
    main()

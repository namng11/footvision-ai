"""Offline observations for one video. Frame and time windows are half-open."""
import numpy as np
import pandas as pd

TEAMS = ("team_a", "team_b", "unknown")
NUMERIC = ["track_id", "frame_id", "timestamp", "confidence", "x1", "y1", "x2", "y2"]


def prepare_observations(raw, size, fps, max_step_px, *, track_id=None, team=None,
                         frames=(None, None), seconds=(None, None)):
    """Return a copy with processed feet, incoming steps, and contiguous run IDs."""
    width, height = size
    if min(width, height, fps, max_step_px) <= 0:
        raise ValueError("Positive dimensions, FPS and step limit required")
    required = {*NUMERIC, "team", "coordinate_mode", "calibration_valid", "pitch_x", "pitch_y"}
    if missing := required.difference(raw.columns):
        raise ValueError(f"Missing tracking columns: {sorted(missing)}")
    if (not raw.coordinate_mode.isin(["image_space"]).all()
            or not raw.calibration_valid.astype(str).str.lower().isin(["false", "0"]).all()
            or raw[["pitch_x", "pitch_y"]].notna().any().any()):
        raise ValueError("Expected uncalibrated image_space observations with null pitch fields")
    d = raw.copy()
    d[NUMERIC] = d[NUMERIC].apply(pd.to_numeric, errors="coerce").astype(float)
    d["team"] = d.team.where(d.team.isin(TEAMS), "unknown")
    valid = (np.isfinite(d[NUMERIC]).all(axis=1)
             & (d.track_id >= 0) & (d.track_id % 1 == 0)
             & (d.frame_id >= 0) & (d.frame_id % 1 == 0)
             & (d.timestamp >= 0) & d.confidence.between(0, 1)
             & (d.x1 >= 0) & (d.x2 <= width) & (d.x2 > d.x1)
             & (d.y1 >= 0) & (d.y2 <= height) & (d.y2 > d.y1))
    audit = {"input_rows": len(raw), "invalid_rows": int((~valid).sum())}
    d = d.loc[valid].sort_values(["track_id", "frame_id", "confidence"], ascending=[True, True, False])
    d = d.astype({"track_id": int, "frame_id": int})
    for col in ("frame_id", "timestamp"):
        duplicates = d.duplicated(["track_id", col])
        audit[f"duplicate_{col}"] = int(duplicates.sum())
        d = d.loc[~duplicates]
    if track_id is not None:
        d = d.loc[d.track_id == track_id]
    if team is not None:
        d = d.loc[d.team == team]
    for col, (lo, hi) in (("frame_id", frames), ("timestamp", seconds)):
        if lo is not None:
            d = d.loc[d[col] >= lo]
        if hi is not None:
            d = d.loc[d[col] < hi]
    d = d.reset_index(drop=True)
    d["image_x"] = (d.x1 + d.x2) / 2
    d["image_y"] = d.y2
    delta = d.groupby("track_id")[["frame_id", "timestamp", "image_x", "image_y"]].diff()
    consecutive = delta.frame_id.eq(1)
    timed = np.isclose(delta.timestamp, 1 / fps, atol=0.00011, rtol=0) & (delta.timestamp > 0)
    step = np.hypot(delta.image_x, delta.image_y)
    accepted = consecutive & timed & (step <= max_step_px)
    d["step_px"] = step.where(accepted)
    d["run_id"] = (~accepted).cumsum()
    audit.update(selected_rows=len(d), gaps=int((delta.frame_id > 1).sum()),
                 timestamp_breaks=int((consecutive & ~timed).sum()),
                 jump_breaks=int((consecutive & timed & (step > max_step_px)).sum()))
    return d, audit


def statistics(d, fps, short_frames):
    """One row per temporary ID; aggregate observations separately by team."""
    g = d.groupby("track_id")
    tracks = g.agg(
        team=("team", "first"), first_observed_frame=("frame_id", "min"),
        last_observed_frame=("frame_id", "max"), first_observed_timestamp=("timestamp", "first"),
        last_observed_timestamp=("timestamp", "last"), observed_frames=("frame_id", "size"),
        mean_detection_confidence=("confidence", "mean"), observation_runs=("run_id", "nunique"),
        valid_motion_segments=("step_px", "count"), image_path_length_px=("step_px", "sum"),
    )
    tracks.loc[g.team.nunique() > 1, "team"] = "unknown"
    span = tracks.last_observed_frame - tracks.first_observed_frame + 1
    tracks["observed_duration_sec"] = tracks.observed_frames / fps
    tracks["track_span_sec"] = span / fps
    tracks["observation_coverage"] = tracks.observed_frames / span
    teams = d.groupby("team").agg(
        temporary_ids=("track_id", "nunique"), observed_samples=("frame_id", "size"),
        frames_present=("frame_id", "nunique"), mean_detection_confidence=("confidence", "mean"),
    ).reindex(TEAMS)
    for col in ("temporary_ids", "observed_samples", "frames_present"):
        teams[col] = teams[col].fillna(0).astype(int)
    teams["observed_track_seconds"] = teams.observed_samples / fps
    summary = {
        "temporary_ids": len(tracks), "observed_samples": len(d), "frames_present": d.frame_id.nunique(),
        "short_tracks": int((tracks.observed_frames < short_frames).sum()),
        "fragmented_tracks": int((tracks.observation_runs > 1).sum()),
        "observation_runs": int(tracks.observation_runs.sum()),
        "valid_motion_segments": int(tracks.valid_motion_segments.sum()),
        "unknown_sample_fraction": float((d.team == "unknown").mean()) if len(d) else None,
        "team_samples": teams.observed_samples.to_dict(),
        "track_distributions": {
            col: tracks[col].describe().to_dict() if len(tracks) > 1 else
            ({"value": float(tracks[col].iloc[0])} if len(tracks) else {})
            for col in ("observed_frames", "observation_coverage", "mean_detection_confidence")
        },
    }
    return tracks.reset_index(), teams.reset_index(), summary

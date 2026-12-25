import numpy as np
import pandas as pd
import pytest

from main_phase4 import roi_mask
from src.analytics import prepare_observations, statistics
from src.movement_plots import density, heatmap, trajectory


def row(frame, x=10, y=20, tid=1, **extra):
    return {**dict(track_id=tid, frame_id=frame, timestamp=frame/25, confidence=.8,
                   x1=x-2, x2=x+2, y1=y-8, y2=y, foot_x=x, foot_y=y,
                   team="team_a", pitch_x=None, pitch_y=None,
                   calibration_valid=False, coordinate_mode="image_space"), **extra}


def prepare(rows, **kwargs):
    return prepare_observations(pd.DataFrame(rows), (100, 50), 25, 15, **kwargs)


def test_empty():
    d, _ = prepare([row(0)], track_id=2)
    empty, _ = prepare_observations(d, (100, 50), 25, 15)
    tracks, teams, summary = statistics(empty, 25, 25)
    assert tracks.empty and teams.observed_samples.sum() == 0
    assert summary["temporary_ids"] == 0


def test_single_observation():
    d, _ = prepare([row(4)])
    t = statistics(d, 25, 25)[0].iloc[0]
    assert t.observed_duration_sec == t.track_span_sec == .04
    assert t.observation_coverage == 1 and t.valid_motion_segments == t.image_path_length_px == 0


def test_pixel_displacement_and_gap():
    d, audit = prepare([row(4, 20), row(1, 13, 24), row(0, foot_x=77)])
    t = statistics(d, 25, 25)[0].iloc[0]
    assert d.foot_x.iloc[0] == 77 and d.image_x.iloc[0] == 10
    assert t.image_path_length_px == 5 and t.valid_motion_segments == 1
    assert t.observed_duration_sec == .12 and t.track_span_sec == .2
    assert t.observation_coverage == .6 and audit["gaps"] == 1
    assert t.observation_runs == 2


def test_duplicate_frames_and_timestamps():
    d, audit = prepare([row(0, confidence=.6), row(0, 12), row(1, timestamp=0), row(2)])
    assert d.image_x.tolist() == [12, 10] and d.step_px.isna().all()
    assert audit["duplicate_frame_id"] == audit["duplicate_timestamp"] == 1


def test_invalid_coordinates_jump_and_time_break():
    d, audit = prepare([row(0), row(1, -3), row(2), row(3, 50), row(4, 51, timestamp=.3),
                        row(5, np.nan)])
    assert audit["invalid_rows"] == 2 and audit["jump_breaks"] == audit["timestamp_breaks"] == 1
    assert d.step_px.isna().all()


def test_track_isolation_and_team_totals():
    d, _ = prepare([row(0), row(1, 15), row(0, 80, tid=2, team="team_b"),
                    row(1, tid=3, team=None)])
    tracks, teams, summary = statistics(d, 25, 2)
    assert tracks.image_path_length_px.tolist() == [5, 0, 0]
    assert teams.observed_samples.tolist() == [2, 1, 1]
    assert summary["unknown_sample_fraction"] == .25 and summary["short_tracks"] == 2


def test_selection_resets_first_step():
    d, _ = prepare([row(i, 10+i) for i in range(6)], frames=(1, 5), seconds=(.08, .16))
    assert d.frame_id.tolist() == [2, 3] and d.step_px.sum() == 1
    assert np.isnan(d.step_px.iloc[0])


def test_heatmap_and_trajectory():
    d, _ = prepare([row(0), row(1), row(3,70)])
    frame = np.zeros((50,100,3), np.uint8)
    mask = np.zeros((50,100), np.uint8)
    mask[:, :50] = 1
    grid = density(d, (100,50), (10,5), 0, mask)
    assert grid.shape == (5,10) and grid[2,1] == grid.sum() == 2
    assert len(heatmap(frame, d, "Test", (10,5), 1, mask).axes) == 2
    lines = trajectory(frame, d, "Test").axes[0].lines
    assert all(len(line.get_xdata()) <= 2 for line in lines)


def test_wrong_video_roi_rejected():
    with pytest.raises(ValueError, match="restricted"):
        roi_mask("configs/phase3_refinement.yaml", "118578.mp4", (4096,1080))


@pytest.mark.parametrize("changes", [{"pitch_x":1}, {"coordinate_mode":"metric"}, {"calibration_valid":True}])
def test_image_space_only(changes):
    with pytest.raises(ValueError, match="image_space"):
        prepare([row(1, **changes)])

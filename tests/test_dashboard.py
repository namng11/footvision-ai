from io import StringIO
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics import prepare_observations
from src.dashboard import ROOT, demo_dir, load_demo, read_tracks


def demo(path):
    meta = dict(calibration_valid=False, coordinate_mode="image_space", background="118575.mp4",
                frame_size=[4096, 1080], fps=25, roi_display_mask=True, settings={"max_step_px": 25},
                observed_samples=2, temporary_ids=1, frames_present=2, unknown_sample_fraction=0,
                team_samples={"team_a": 2})
    (path / "analytics_summary.json").write_text(json.dumps(meta))
    pd.DataFrame([dict(frame_id=f, track_id=3, timestamp=f/25, team="team_a", confidence=.8,
                       x1=0, x2=10, y1=0, y2=20, calibration_valid=False, coordinate_mode="image_space",
                       pitch_x=None, pitch_y=None) for f in [1500, 1749]]).to_csv(path/"observations.csv", index=False)


def test_relative_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert demo_dir("demo") == ROOT / "demo"
    assert demo_dir(tmp_path) == tmp_path


def test_missing_demo_guidance(tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTVISION_DEMO_DIR", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and len(app.tabs) == 5
    assert "prepare_demo" in app.info[0].value


def test_dashboard_calibration_and_no_video(tmp_path, monkeypatch):
    demo(tmp_path)
    monkeypatch.setenv("FOOTVISION_DEMO_DIR", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and app.metric[0].value == "2"
    assert any("Calibration: disabled" in item.value for item in app.caption)
    assert "Video unavailable" in app.info[0].value


def test_invalid_upload():
    with pytest.raises(ValueError, match="Missing tracking columns"):
        read_tracks(StringIO("x,y\n1,2"), (1280, 720), 25)


def test_extended_timeline(tmp_path):
    demo(tmp_path)
    path = tmp_path / "analytics_summary.json"
    meta = json.loads(path.read_text())
    meta.update(last_frame=4499, selection={"frames": [1500, 4500]}, frames_present=3000,
                observed_samples=3000, team_samples={"team_a": 3000})
    path.write_text(json.dumps(meta))
    csv = tmp_path / "observations.csv"
    data = pd.read_csv(csv).iloc[[0] * 3000].reset_index(drop=True)
    data["frame_id"] = range(1500, 4500)
    data["timestamp"] = data.frame_id / 25
    data.to_csv(csv, index=False)
    loaded, _ = load_demo(tmp_path)
    assert loaded.timestamp.iloc[[0, -1]].tolist() == [60., 179.96]
    data["timestamp"] -= 60
    data.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="timeline"):
        load_demo(tmp_path)


def test_demo_priority(tmp_path, monkeypatch):
    monkeypatch.setattr("src.dashboard.ROOT", tmp_path)
    assert demo_dir() == tmp_path / "outputs/demo"
    extended = tmp_path / "outputs/demo_120s"
    extended.mkdir(parents=True)
    (extended / "analytics_summary.json").touch()
    assert demo_dir() == extended
    assert demo_dir("outputs/demo") == tmp_path / "outputs/demo"


def test_demo_loading_empty_filter(tmp_path):
    demo(tmp_path)
    data, meta = load_demo(tmp_path)
    assert len(data) == 2 and data.step_px.isna().all()
    filtered, _ = prepare_observations(data, meta["frame_size"], 25, 25, frames=(1600, 1620))
    assert filtered.empty


def test_benchmark_snapshot():
    b = json.loads((ROOT / "configs/benchmarks.json").read_text(encoding="utf8"))
    assert [x["Test AP50"] for x in b["detection"]] == [.028650, .401478, .722032, .897716]
    assert max(b["confidence"], key=lambda row: row["f1"])["threshold"] == .50
    assert b["tracking"]["Held-out test · 118578"]["false_positives"] == 2138
    assert b["roi"]["R1"]["false_positives"] == 290

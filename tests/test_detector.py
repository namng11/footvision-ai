from __future__ import annotations

import csv
from pathlib import Path

import main
from src.detector import Detection, PlayerDetector
from src.visualizer import draw_detections


def test_detection_output_format():
    det = Detection(
        frame_id=3,
        timestamp=0.12,
        class_id=0,
        class_name="person",
        confidence=0.87,
        x1=10.0,
        y1=20.0,
        x2=50.0,
        y2=100.0,
    )
    rows = PlayerDetector.detections_to_rows([det])
    assert len(rows) == 1
    row = rows[0]
    assert set(row.keys()) == {
        "frame_id",
        "timestamp",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
    }
    assert row["frame_id"] == 3
    assert row["class_name"] == "person"
    assert row["confidence"] == 0.87
    assert (row["x1"], row["y1"], row["x2"], row["y2"]) == (10.0, 20.0, 50.0, 100.0)


def test_detection_csv_roundtrip(tmp_path: Path):
    det = Detection(0, 0.0, 0, "person", 0.75, 1, 2, 3, 4)
    fieldnames = ["frame_id", "timestamp", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
    path = tmp_path / "det.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(PlayerDetector.detections_to_rows([det]))
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["class_name"] == "person"


def test_config_loading():
    cfg = main.load_config("configs/settings.yaml")
    assert cfg["model"]["weights"] == "yolo11n.pt"
    assert cfg["model"]["image_size"] == 640
    assert cfg["video"]["input"] == "data/samples/match.mp4"
    assert "person" in cfg["model"]["classes"]


def test_config_missing_returns_empty(tmp_path: Path):
    assert main.load_config(tmp_path / "missing.yaml") == {}


def test_visualization_draws_without_mutating_input():
    import numpy as np

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    det = Detection(1, 0.04, 0, "person", 0.9, 10, 10, 60, 90)
    out = draw_detections(frame, [det], frame_id=1)
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)

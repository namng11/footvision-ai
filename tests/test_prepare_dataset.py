from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml


def _make_source(root: Path, sources: list[str], frames_per_source: int = 4) -> tuple[Path, Path]:
    img_dir = root / "images_in"
    lbl_dir = root / "labels_in"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for src in sources:
        for i in range(frames_per_source):
            stem = f"{src}_{i:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), np.zeros((32, 32, 3), np.uint8))
            (lbl_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
    return img_dir, lbl_dir


def test_prepare_dataset_single_source_contiguous_split(tmp_path: Path):
    img_dir, lbl_dir = _make_source(tmp_path, ["matchA"])
    out = tmp_path / "dataset"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_dataset.py",
            "--source-images", str(img_dir),
            "--source-labels", str(lbl_dir),
            "--output", str(out),
            "--names", "player", "ball",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    report = json.loads((out / "prepare_report.json").read_text(encoding="utf-8"))
    assert report["split_strategy"] == "single_or_two_source_contiguous_block_split"
    assert sum(report["split_counts"].values()) == report["valid_pairs"]
    assert all(c > 0 for c in report["split_counts"].values())
    cfg = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert cfg["names"] == ["player", "ball"]
    assert cfg["nc"] == 2


def test_prepare_dataset_invalid_annotation_reported(tmp_path: Path):
    img_dir, lbl_dir = _make_source(tmp_path, ["matchA", "matchB", "matchC"], frames_per_source=3)
    (lbl_dir / "matchB_0000.txt").write_text("0 1.5 0.5 0.2 0.3\n", encoding="utf-8")
    out = tmp_path / "dataset"
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_dataset.py",
            "--source-images", str(img_dir),
            "--source-labels", str(lbl_dir),
            "--output", str(out),
            "--names", "player",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads((out / "prepare_report.json").read_text(encoding="utf-8"))
    assert report["split_strategy"] == "group_by_source_prefix"
    assert report["errors_count"] >= 1
    assert any("x_out_of_range" in e for e in report["errors_sample"])

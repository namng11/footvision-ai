from __future__ import annotations

import cv2
import numpy as np

from src.evaluate_sliced import (
    build_sliced_dataset,
    compute_detection_metrics,
    evaluate_detector_on_frames,
    make_split_plan,
    parse_mot_annotations,
    uniform_frame_ids,
)


def _make_mot_txt(path, frame_count: int, box=(100, 100, 50, 80)):
    lines = []
    for fid in range(frame_count):
        x, y, w, h = box
        lines.append(f"{fid},1,{x},{y},{w},{h},1,-1,-1,-1")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_uniform_frame_ids():
    assert uniform_frame_ids(6000, 300)[0] == 0
    assert uniform_frame_ids(6000, 300)[-1] == 5999
    assert len(set(uniform_frame_ids(6000, 300))) == 300
    assert uniform_frame_ids(6000, 100) == uniform_frame_ids(6000, 100)
    ids = uniform_frame_ids(6000, 100)
    diffs = np.diff(ids)
    assert diffs.min() >= 59 and diffs.max() <= 61  # evenly spaced in time


def test_split_integrity(tmp_path):
    mot = tmp_path / "mot"
    mot.mkdir()
    specs = {
        "117093": ("117093", "train", 5976),
        "118575": ("118575", "val", 6000),
        "118578": ("118578", "test", 6000),
    }
    for mid, _, n in specs.values():
        _make_mot_txt(mot / f"{mid}.txt", n)
    plan = make_split_plan(specs, mot)
    assert plan["117093"]["split"] == "train" and plan["117093"]["selected_frame_ids"][0] == 0
    assert len(plan["117093"]["selected_frame_ids"]) == 300
    assert len(plan["118575"]["selected_frame_ids"]) == 100
    assert len(plan["118578"]["selected_frame_ids"]) == 100
    assert all(not p["missing_annotations"] for p in plan.values())
    # split integrity: one match belongs to exactly one split; test match never trained/tuned
    assert {m: p["split"] for m, p in plan.items()} == {
        "117093": "train", "118575": "val", "118578": "test"
    }
    assert "118578" not in [m for m, (_, split, _) in specs.items() if split in ("train", "val")]


def test_parse_mot_annotations_filters_invalid(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text(
        "0,1,10,20,30,40,-1,-1,-1,-1\n"
        "1,2,10,20,30,40,0,-1,-1,-1\n"
        "2,3,0,0,0,0,-1,-1,-1,-1\n",
        encoding="utf-8",
    )
    gt = parse_mot_annotations(p)
    assert gt == {0: [(10.0, 20.0, 40.0, 60.0)]}


def test_metrics_perfect_and_duplicate():
    gt = {0: [(100, 100, 200, 200)], 1: [(400, 300, 500, 400)]}
    perfect = {0: [(100, 100, 200, 200, 0.9)], 1: [(400, 300, 500, 400, 0.8)]}
    m = compute_detection_metrics(gt, perfect)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["mAP50"] == 1.0 and m["mAP50_95"] == 1.0
    dup = {0: [(100, 100, 200, 200, 0.9), (102, 101, 199, 201, 0.8)], 1: []}
    m2 = compute_detection_metrics(gt, dup)
    assert m2["precision"] == 0.5 and m2["recall"] == 0.5
    assert m2["mAP50"] < 1.0


def test_build_sliced_dataset_clipping_and_normalization(tmp_path):
    video = tmp_path / "clip.mp4"
    cap = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (4096, 1080))
    frame = np.zeros((1080, 4096, 3), np.uint8)
    cap.write(frame)
    cap.release()
    ann = tmp_path / "clip.txt"
    ann.write_text("0,1,900,100,200,100,1,-1,-1,-1\n", encoding="utf-8")  # straddles tile boundary
    imgs, lbls = tmp_path / "images", tmp_path / "labels"
    stats = build_sliced_dataset(video, ann, [0], imgs, lbls)
    assert stats["saved_tiles"] == 2  # tiles 0 and 1 both contain clipped box
    labels = sorted(lbls.glob("*.txt"))
    assert len(labels) == 2
    for lp in labels:
        parts = list(map(float, lp.read_text(encoding="utf-8").strip().split()))
        assert parts[0] == 0
        assert all(0.0 <= v <= 1.0 for v in parts[1:])


def test_evaluate_detector_on_frames_uses_full_frame_gt(tmp_path):
    video = tmp_path / "clip.mp4"
    cap = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    for _ in range(3):
        cap.write(np.zeros((360, 640, 3), np.uint8))
    cap.release()
    ann = tmp_path / "clip.txt"
    ann.write_text("0,1,100,100,50,80,1,-1,-1,-1\n1,1,100,100,50,80,1,-1,-1,-1\n", encoding="utf-8")
    from src.detector import Detection

    def fake_detector(frame, fid, ts):
        return [Detection(fid, ts, 0, "player", 0.9, 100, 100, 150, 180)]

    m = evaluate_detector_on_frames(fake_detector, video, ann, [0, 1])
    assert m["frames_evaluated"] == 2
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["mAP50"] == 1.0 and m["latency_ms"] >= 0 and m["fps"] >= 0
    # COCO pretrained class name is accepted explicitly (no fake relabeling)
    m_coco = evaluate_detector_on_frames(
        fake_detector, video, ann, [0, 1], class_names=("person",)
    )
    assert m_coco["recall"] == 0.0  # detector emitted 'player' which is filtered out

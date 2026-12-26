from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from src.tiling import box_iou

MOTMETRICS_FIELDS = [
    "num_frames",
    "mota",
    "motp",
    "idf1",
    "num_switches",
    "num_false_positives",
    "num_misses",
    "num_unique_objects",
    "num_predictions",
    "recall",
    "precision",
]


def load_mot_tracks(
    txt_path: str | Path, start_frame: int, end_frame_exclusive: int
) -> dict[int, list[tuple[int, tuple[float, float, float, float]]]]:
    """Load 0-based MOTChallenge GT track IDs + xyxy boxes for [start, end)."""
    by_frame: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
    with Path(txt_path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            try:
                frame = int(float(parts[0]))
                track_id = int(float(parts[1]))
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6]) if len(parts) > 6 else -1.0
            except ValueError:
                continue
            if conf == 0 or w <= 0 or h <= 0 or not (start_frame <= frame < end_frame_exclusive):
                continue
            by_frame.setdefault(frame, []).append((track_id, (x, y, x + w, y + h)))
    return by_frame


def accumulate_frames(gt_by_frame, pred_rows, start_frame, end_frame_exclusive,
                      iou_threshold=0.50, on_frame=None):
    """Accumulate every frame; optionally expose ungated similarities for HOTA."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=True)
    pred_by_frame = {}
    for row in pred_rows:
        pred_by_frame.setdefault(int(row["frame_id"]), []).append(row)
    for fid in range(start_frame, end_frame_exclusive):
        gt = gt_by_frame.get(fid, [])
        pred = pred_by_frame.get(fid, [])
        gids = [int(item[0]) for item in gt]
        pids = [int(r["track_id"]) for r in pred]
        if len(set(gids)) != len(gids) or len(set(pids)) != len(pids):
            raise ValueError(f"Duplicate identity in frame {fid}")
        boxes = [(r["x1"], r["y1"], r["x2"], r["y2"]) for r in pred]
        sim = np.array([[box_iou(box, other) for other in boxes] for _, box in gt],
                       dtype=float).reshape(len(gt), len(pred))
        if on_frame is not None:
            on_frame(gids, pids, sim)
        acc.update(gids, pids, np.where(sim >= iou_threshold, 1.0 - sim, np.nan))
    return acc, pred_by_frame


def evaluate_tracking(
    gt_by_frame: Mapping[int, Sequence[tuple[int, Iterable[float]]]],
    pred_rows: Sequence[Mapping],
    start_frame: int,
    end_frame_exclusive: int,
    iou_threshold: float = 0.50,
    processing_fps: float | None = None,
) -> dict:
    """Evaluate tracking with motmetrics CLEAR MOT + IDF1 on contiguous frames.

    Cost matrix uses `1 - IoU`, with pairs below `iou_threshold` marked NaN so
    they cannot match. `motp` follows motmetrics convention: mean(1 - IoU) over
    matched pairs (lower is better), NOT the original Euclidean distance MOTP.
    Predicted track IDs are used as-is; GT IDs never influence predictions.
    """
    import motmetrics as mm

    acc, pred_by_frame = accumulate_frames(gt_by_frame, pred_rows, start_frame,
                                          end_frame_exclusive, iou_threshold)

    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=MOTMETRICS_FIELDS, name="clip").iloc[0]
    metrics = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in summary.items()}
    metrics["id_switches"] = int(metrics.pop("num_switches"))
    metrics["false_positives"] = int(metrics.pop("num_false_positives"))
    metrics["false_negatives"] = int(metrics.pop("num_misses"))
    metrics["unique_gt_ids"] = int(metrics.pop("num_unique_objects"))
    metrics["num_predictions"] = int(metrics["num_predictions"])
    metrics["unique_predicted_track_ids"] = len({int(r["track_id"]) for r in pred_rows})
    metrics["frame_continuity_ok"] = all(fid in pred_by_frame for fid in range(start_frame, end_frame_exclusive))
    metrics["processing_fps"] = None if processing_fps is None else round(float(processing_fps), 3)
    metrics["frame_range"] = {"start_frame": start_frame, "end_frame_exclusive": end_frame_exclusive}
    metrics["iou_matching_threshold"] = iou_threshold
    metrics["evaluator"] = "motmetrics 1.4 (CLEAR MOT + IDF1)"
    metrics["motp_convention"] = "motmetrics mean(1 - IoU) over matched pairs; lower is better"
    return metrics

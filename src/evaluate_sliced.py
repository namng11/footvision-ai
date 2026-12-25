from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from src.detector import Detection, PlayerDetector
from src.tiling import Tile, clip_boxes_to_tile, generate_tiles, xyxy_to_yolo


def parse_mot_annotations(txt_path: str | Path) -> dict[int, list[tuple[float, float, float, float]]]:
    """Parse MOTChallenge txt (frame,id,x,y,w,h,conf,...) into per-frame xyxy boxes."""
    by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
    with Path(txt_path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            try:
                frame = int(float(parts[0]))
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6]) if len(parts) > 6 else -1.0
            except ValueError:
                continue
            # MOTChallenge uses -1 for "confidence not provided"; 0 means ignore region.
            if conf == 0 or w <= 0 or h <= 0:
                continue
            by_frame.setdefault(frame, []).append((x, y, x + w, y + h))
    return by_frame


def uniform_frame_ids(total_frames: int, count: int) -> list[int]:
    """Deterministic evenly spaced frame IDs in [0, total_frames-1]."""
    if total_frames <= 0 or count <= 0:
        return []
    count = min(count, total_frames)
    if count == 1:
        return [0]
    if count == total_frames:
        return list(range(total_frames))
    return [int(round(i * (total_frames - 1) / (count - 1))) for i in range(count)]


def make_split_plan(
    match_specs: dict[str, tuple[str, str, int]],
    mot_root: str | Path,
) -> dict[str, dict]:
    """Build deterministic split plan from (match_id, split, frame_count) specs.

    No frame from a match appears in more than one split, and frame IDs are sampled
    uniformly in time without randomness.
    """
    mot_root = Path(mot_root)
    used: dict[str, str] = {}
    plan: dict[str, dict] = {}
    for match_id, split, frame_count in match_specs.values():
        if match_id in used:
            raise ValueError(f"Match {match_id} appears in multiple splits: {used[match_id]}, {split}")
        used[match_id] = split
        txt = mot_root / f"{match_id}.txt"
        by_frame = parse_mot_annotations(txt)
        selected = uniform_frame_ids(frame_count, {"train": 300, "val": 100, "test": 100}[split])
        # Keep only frames that actually have annotations; report missing ones honestly.
        annotated = [fid for fid in selected if fid in by_frame]
        plan[match_id] = {
            "split": split,
            "frame_count": frame_count,
            "requested_frames": len(selected),
            "annotated_frames": annotated,
            "selected_frame_ids": selected,
            "missing_annotations": sorted(set(selected) - set(annotated)),
            "annotation_path": str(txt),
        }
    return plan


def _frame_boxes(boxes: Iterable[Iterable[float]], width: int, height: int) -> list[tuple[float, float, float, float]]:
    out = []
    for b in boxes:
        x1, y1, x2, y2 = map(float, b)
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(width), x2), min(float(height), y2)
        if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
            out.append((x1, y1, x2, y2))
    return out


def build_sliced_dataset(
    video_path: str | Path,
    annotation_path: str | Path,
    frame_ids: Iterable[int],
    images_dir: str | Path,
    labels_dir: str | Path,
    tile_width: int = 1024,
    tile_height: int = 1080,
    horizontal_overlap: float = 0.20,
    class_id: int = 0,
) -> dict:
    """Write sliced tiles + normalized YOLO labels, handling clipping and boundaries."""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    gt = parse_mot_annotations(annotation_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tiles = generate_tiles(width, height, tile_width, tile_height, horizontal_overlap)
    saved_tiles = 0
    saved_labels = 0
    for fid in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
        ok, frame = cap.read()
        if not ok:
            continue
        boxes = _frame_boxes(gt.get(int(fid), []), width, height)
        for tile in tiles:
            clipped = clip_boxes_to_tile(boxes, tile, min_size=2.0)
            if not clipped:
                continue
            stem = f"{Path(video_path).stem}_{int(fid):06d}_r{tile.row}c{tile.col}"
            cv2.imwrite(str(images_dir / f"{stem}.jpg"), frame[tile.y1 : tile.y2, tile.x1 : tile.x2])
            lines = [xyxy_to_yolo(b, tile.width, tile.height, class_id=class_id) for b in clipped]
            (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            saved_tiles += 1
            saved_labels += len(lines)
    cap.release()
    return {
        "source_frames": len(list(frame_ids)),
        "tiles_per_frame": len(tiles),
        "saved_tiles": saved_tiles,
        "saved_labels": saved_labels,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "horizontal_overlap": horizontal_overlap,
        "frame_width": width,
        "frame_height": height,
    }


def compute_detection_metrics(
    gt_by_frame: dict[int, list[tuple[float, float, float, float]]],
    pred_by_frame: dict[int, list[tuple[float, float, float, float, float]]],
    iou_thresholds: int = 10,
    matched_iou: float = 0.50,
) -> dict[str, float]:
    """Compute single-class Precision, Recall, mAP50, mAP50-95 against full-frame GT.

    `pred_by_frame` maps frame_id -> (x1, y1, x2, y2, confidence).
    Matching is greedy one-to-one by descending confidence for each IoU threshold.
    AP uses 101-point interpolation over all predictions (COCO-style).
    """
    thresholds = np.linspace(0.50, 0.95, iou_thresholds)
    all_gt = sum(len(v) for v in gt_by_frame.values())
    all_pred = sum(len(v) for v in pred_by_frame.values())
    aps: list[float] = []
    tp50 = fp50 = fn50 = 0

    for t_idx, thr in enumerate(thresholds):
        matches: list[tuple[int, float]] = []  # (1 if TP else 0, confidence)
        used_gt: dict[int, set[int]] = {}
        for fid in sorted(set(gt_by_frame) | set(pred_by_frame)):
            gts = list(gt_by_frame.get(fid, []))
            preds = sorted(pred_by_frame.get(fid, []), key=lambda p: p[4], reverse=True)
            taken: set[int] = set()
            for p in preds:
                best_iou, best_j = 0.0, -1
                for j, g in enumerate(gts):
                    if j in taken:
                        continue
                    iou = _box_iou(p[:4], g)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= thr and best_j >= 0:
                    taken.add(best_j)
                    matches.append((1, p[4]))
                else:
                    matches.append((0, p[4]))
            used_gt[fid] = taken
            if abs(thr - 0.50) < 1e-9:
                tp50 += len(taken)
                fp50 += len(preds) - len(taken)
                fn50 += len(gts) - len(taken)
        if not matches or all_gt == 0:
            aps.append(0.0)
            continue
        matches.sort(key=lambda x: x[1], reverse=True)
        cum_tp = np.cumsum([m[0] for m in matches])
        cum_fp = np.cumsum([1 - m[0] for m in matches])
        precision = cum_tp / (cum_tp + cum_fp)
        recall = cum_tp / all_gt
        # 101-point interpolation
        ap = 0.0
        for r in np.linspace(0.0, 1.0, 101):
            idx = np.where(recall >= r)[0]
            ap += float(precision[idx].max()) if len(idx) else 0.0
        aps.append(ap / 101.0)

    return {
        "precision": round(tp50 / (tp50 + fp50), 6) if (tp50 + fp50) else 0.0,
        "recall": round(tp50 / all_gt, 6) if all_gt else 0.0,
        "mAP50": round(aps[0], 6),
        "mAP50_95": round(float(np.mean(aps)), 6),
        "gt_boxes": all_gt,
        "pred_boxes": all_pred,
        "tp50": tp50,
        "fp50": fp50,
        "fn50": fn50,
    }


def _box_iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def evaluate_detector_on_frames(
    detector_fn: Callable[[np.ndarray, int, float], list[Detection]],
    video_path: str | Path,
    annotation_path: str | Path,
    frame_ids: Iterable[int],
    iou_thresholds: int = 10,
    class_names: tuple[str, ...] = ("player",),
) -> dict:
    """Run detector on exact frames and compute P/R/mAP50/mAP50-95 + latency/FPS vs full-frame GT."""
    gt_all = parse_mot_annotations(annotation_path)
    selected = list(frame_ids)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps_video = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    gt_by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
    pred_by_frame: dict[int, list[tuple[float, float, float, float, float]]] = {}
    latency_ms: list[float] = []
    for fid in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
        ok, frame = cap.read()
        if not ok:
            continue
        t0 = time.perf_counter()
        dets = detector_fn(frame, int(fid), int(fid) / fps_video)
        latency_ms.append((time.perf_counter() - t0) * 1000.0)
        gt_by_frame[int(fid)] = _frame_boxes(gt_all.get(int(fid), []), width, height)
        pred_by_frame[int(fid)] = [
            (d.x1, d.y1, d.x2, d.y2, d.confidence) for d in dets if d.class_name in class_names
        ]
    cap.release()
    metrics = compute_detection_metrics(gt_by_frame, pred_by_frame, iou_thresholds=iou_thresholds)
    avg_ms = float(np.mean(latency_ms)) if latency_ms else 0.0
    metrics["frames_evaluated"] = len(latency_ms)
    metrics["latency_ms"] = round(avg_ms, 3)
    metrics["fps"] = round(1000.0 / avg_ms, 3) if avg_ms > 0 else 0.0
    return metrics


def evaluate_player_detector(
    detector: PlayerDetector,
    video_path: str | Path,
    annotation_path: str | Path,
    frame_ids: Iterable[int],
    sliced: bool = False,
    iou_thresholds: int = 10,
    class_names: tuple[str, ...] = ("player",),
) -> dict:
    def infer(frame: np.ndarray, fid: int, ts: float) -> list[Detection]:
        return detector.detect_frame(frame, frame_id=fid, timestamp=ts, sliced=sliced)

    return evaluate_detector_on_frames(
        infer, video_path, annotation_path, frame_ids, iou_thresholds, class_names
    )

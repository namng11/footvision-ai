from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import yaml

from src.detector import PlayerDetector
from src.video import VideoReader
from src.visualizer import draw_detections


def load_config(config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FootVision AI - Phase 1 baseline detection")
    parser.add_argument("--config", default="configs/settings.yaml", help="Path to YAML config")
    parser.add_argument("--video", default=None, help="Input video path")
    parser.add_argument("--output", default=None, help="Output annotated video path")
    parser.add_argument("--csv", default=None, help="Output CSV path")
    parser.add_argument("--weights", default=None, help="Model weights path or name")
    parser.add_argument("--device", default=None, help="Device: auto/cpu/0")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=None, help="IoU threshold")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit frames for smoke test")
    parser.add_argument("--sliced", action="store_true", help="Enable sliced inference with global NMS")
    parser.add_argument("--tile-width", type=int, default=None, help="Tile width for sliced inference")
    parser.add_argument("--tile-height", type=int, default=None, help="Tile height for sliced inference")
    parser.add_argument("--horizontal-overlap", type=float, default=None, help="Horizontal tile overlap ratio")
    parser.add_argument("--no-video", action="store_true", help="Do not write annotated video")
    parser.add_argument("--no-csv", action="store_true", help="Do not write CSV")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    video_cfg = cfg.get("video", {})
    runtime_cfg = cfg.get("runtime", {})

    video_path = args.video or video_cfg.get("input", "data/samples/match.mp4")
    output_video = args.output or video_cfg.get("output", "outputs/baseline_detection.mp4")
    output_csv = args.csv or video_cfg.get("csv_output", "outputs/baseline_detections.csv")
    weights = args.weights or model_cfg.get("weights", "yolo11n.pt")
    device = args.device or model_cfg.get("device", "auto")
    imgsz = args.imgsz or int(model_cfg.get("image_size", 640))
    conf = args.conf if args.conf is not None else float(model_cfg.get("confidence", 0.25))
    iou = args.iou if args.iou is not None else float(model_cfg.get("iou", 0.45))
    allowed_classes = model_cfg.get("classes", ["person", "sports ball"])
    max_frames = args.max_frames if args.max_frames is not None else runtime_cfg.get("max_frames")
    save_video = (not args.no_video) and bool(runtime_cfg.get("save_video", True))
    save_csv = (not args.no_csv) and bool(runtime_cfg.get("save_csv", True))
    sliced_cfg = cfg.get("slicing", {})
    sliced = args.sliced or bool(sliced_cfg.get("enabled", False))
    tile_width = args.tile_width or int(sliced_cfg.get("tile_width", 1024))
    tile_height = args.tile_height or int(sliced_cfg.get("tile_height", 1080))
    horizontal_overlap = (
        args.horizontal_overlap
        if args.horizontal_overlap is not None
        else float(sliced_cfg.get("horizontal_overlap", 0.20))
    )

    output_video_path = Path(output_video)
    output_csv_path = Path(output_csv)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Input video: {video_path}")
    print(f"[INFO] Weights: {weights}")
    print(f"[INFO] Device: {device} | imgsz={imgsz} conf={conf} iou={iou}")
    print(f"[INFO] Allowed classes: {allowed_classes}")
    print(
        f"[INFO] Sliced inference: {sliced} "
        f"(tile={tile_width}x{tile_height}, overlap={horizontal_overlap})"
    )

    detector = PlayerDetector(
        weights=weights,
        confidence=conf,
        iou=iou,
        image_size=imgsz,
        device=device,
        allowed_classes=allowed_classes,
        tile_width=tile_width,
        tile_height=tile_height,
        horizontal_overlap=horizontal_overlap,
    )

    rows: list[dict] = []
    processed = 0
    total_detections = 0
    t0 = time.perf_counter()

    writer: cv2.VideoWriter | None = None
    try:
        with VideoReader(video_path) as reader:
            meta = reader.get_metadata()
            print(
                f"[INFO] Video meta: {meta.width}x{meta.height} @ {meta.fps:.2f} FPS, "
                f"frames={meta.frame_count}, duration={meta.duration_seconds:.2f}s"
            )

            if save_video:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_video_path), fourcc, meta.fps or 25.0, (meta.width, meta.height))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {output_video_path}")

            for frame_id, timestamp, frame in reader.frames(max_frames=max_frames):
                detections = detector.detect_frame(
                    frame, frame_id=frame_id, timestamp=timestamp, sliced=sliced
                )
                processed += 1
                total_detections += len(detections)
                rows.extend(PlayerDetector.detections_to_rows(detections))

                if writer is not None:
                    annotated = draw_detections(frame, detections, frame_id=frame_id)
                    writer.write(annotated)

                if processed % 50 == 0:
                    elapsed = time.perf_counter() - t0
                    fps_now = processed / elapsed if elapsed > 0 else 0.0
                    print(f"[PROGRESS] frames={processed} avg_fps={fps_now:.2f} det/frame={total_detections/processed:.2f}")

    finally:
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - t0
    avg_fps = processed / elapsed if elapsed > 0 else 0.0
    avg_det = total_detections / processed if processed > 0 else 0.0

    if save_csv:
        fieldnames = ["frame_id", "timestamp", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
        with output_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
            writer_csv.writeheader()
            writer_csv.writerows(rows)

    print("[RESULT] Baseline inference completed")
    print(f"  model_weights: {weights}")
    print(f"  device: {detector.device}")
    print(f"  input_resolution: {meta.width}x{meta.height}")
    print(f"  processed_frames: {processed}")
    print(f"  total_processing_time_sec: {elapsed:.2f}")
    print(f"  avg_processing_fps: {avg_fps:.2f}")
    print(f"  avg_detections_per_frame: {avg_det:.2f}")
    if save_video:
        print(f"  annotated_video: {output_video_path}")
    if save_csv:
        print(f"  detection_csv: {output_csv_path} ({len(rows)} rows)")

    if processed == 0:
        print("[WARN] No frames processed. Check input video.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from ultralytics import YOLO


def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate YOLO detector on a YOLO-format dataset (validation/test split).")
    p.add_argument("--config", default="configs/settings.yaml")
    p.add_argument("--weights", default=None, help="Model weights (pt). Defaults to config model.weights")
    p.add_argument("--data", default="data/dataset/data.yaml", help="YOLO dataset yaml")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--device", default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--iou", type=float, default=None)
    p.add_argument("--output", default="outputs/evaluation_report.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})

    weights = args.weights or model_cfg.get("weights", "yolo11n.pt")
    device = args.device or model_cfg.get("device", "auto")
    imgsz = args.imgsz or int(model_cfg.get("image_size", 640))
    conf = args.conf if args.conf is not None else float(model_cfg.get("confidence", 0.25))
    iou = args.iou if args.iou is not None else float(model_cfg.get("iou", 0.45))

    data_path = Path(args.data)
    if not data_path.exists():
        msg = {
            "status": "skipped",
            "reason": f"Dataset config not found: {data_path}",
            "note": "No ground-truth evaluation performed. Provide a YOLO-format dataset with data.yaml to run metrics.",
        }
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(msg, indent=2), encoding="utf-8")
        print(json.dumps(msg, indent=2))
        return 0

    model = YOLO(weights)
    t0 = time.perf_counter()
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        device=device,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        plots=False,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0

    # Ultralytics metrics object
    results = {
        "status": "ok",
        "weights": weights,
        "data": str(data_path),
        "split": args.split,
        "device": str(device),
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "evaluation_time_sec": round(elapsed, 3),
        "metrics": {
            "precision": float(getattr(metrics.box, "mp", 0.0)),
            "recall": float(getattr(metrics.box, "mr", 0.0)),
            "mAP50": float(getattr(metrics.box, "map50", 0.0)),
            "mAP50_95": float(getattr(metrics.box, "map", 0.0)),
        },
        "speed_ms_per_image": {k: float(v) for k, v in (getattr(metrics, "speed", {}) or {}).items()},
        "notes": [
            "Metrics are only meaningful when dataset class schema matches the evaluated model classes.",
            "For COCO-pretrained model vs football-specific labels, class mapping/alignment is required before comparison.",
        ],
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

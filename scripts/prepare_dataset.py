from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare/validate a YOLO detection dataset for FootVision AI.")
    p.add_argument("--source-images", required=True, help="Directory containing images")
    p.add_argument("--source-labels", required=True, help="Directory containing YOLO txt labels")
    p.add_argument("--output", default="data/dataset", help="Output dataset root")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--names", nargs="+", default=None, help="Class names in class-id order")
    p.add_argument("--copy", action="store_true", help="Copy files instead of moving (default: copy)")
    args = p.parse_args()
    return args


def read_label_file(path: Path) -> tuple[list[list[float]], list[str]]:
    rows: list[list[float]] = []
    errors: list[str] = []
    if not path.exists():
        return rows, [f"missing_label:{path.name}"]
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return rows, []  # empty label file allowed (no objects)
    for i, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            errors.append(f"{path.name}:line{i}:expected_5_fields")
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"{path.name}:line{i}:parse_error")
            continue
        if cls < 0:
            errors.append(f"{path.name}:line{i}:negative_class")
        for name, val in [("x", x), ("y", y), ("w", w), ("h", h)]:
            if not (0.0 <= val <= 1.0):
                errors.append(f"{path.name}:line{i}:{name}_out_of_range:{val}")
        if w <= 0 or h <= 0:
            errors.append(f"{path.name}:line{i}:non_positive_wh")
        rows.append([cls, x, y, w, h])
    return rows, errors


def group_key(stem: str) -> str:
    # Heuristic to avoid leakage: group by prefix before last frame-like number token.
    # e.g. match1_000123 -> match1 ; camA_frame_45 -> camA_frame
    import re

    m = re.match(r"^(.*?)[_\-]?(\d+)$", stem)
    if m and m.group(1):
        return m.group(1).rstrip("_-")
    return stem


def split_items(
    items: list[Path], train_r: float, val_r: float, test_r: float, seed: int
) -> tuple[dict[str, list[Path]], str]:
    """Split by source/match group when possible; contiguous-block fallback for a single source."""
    groups: dict[str, list[Path]] = {}
    for p in items:
        groups.setdefault(group_key(p.stem), []).append(p)
    keys = list(groups.keys())
    items = sorted(items)

    total = len(items)
    n_train = int(total * train_r)
    n_val = int(total * val_r)
    n_test = total - n_train - n_val
    if total >= 3:
        n_val = max(1, n_val)
        n_test = max(1, n_test)
        n_train = total - n_val - n_test

    if len(keys) < 3:
        # Fallback: contiguous temporal blocks (no random interleaving of adjacent frames).
        return {
            "train": items[:n_train],
            "val": items[n_train : n_train + n_val],
            "test": items[n_train + n_val :],
        }, "single_or_two_source_contiguous_block_split"

    rnd = random.Random(seed)
    rnd.shuffle(keys)
    splits = {"train": [], "val": [], "test": []}
    target = {"train": n_train, "val": n_val, "test": n_test}
    for k in keys:
        g = sorted(groups[k])
        remaining = {s: target[s] - len(splits[s]) for s in splits}

        def score(name: str) -> float:
            t = target[name]
            return (remaining[name] / t) if t > 0 else -1.0

        chosen = max(splits, key=score)
        if remaining[chosen] <= 0:
            chosen = max(remaining, key=lambda x: remaining[x])
        splits[chosen].extend(g)

    for s in splits:
        splits[s].sort()
    return splits, "group_by_source_prefix"


def ensure_dirs(root: Path) -> None:
    for split in ["train", "val", "test"]:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    src_images = Path(args.source_images)
    src_labels = Path(args.source_labels)
    out_root = Path(args.output)

    if not src_images.exists():
        raise SystemExit(f"Source images not found: {src_images}")
    if not src_labels.exists():
        raise SystemExit(f"Source labels not found: {src_labels}")

    ratios = [args.train_ratio, args.val_ratio, args.test_ratio]
    if any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit("train/val/test ratios must sum to 1.0")

    images = sorted([p for p in src_images.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    if not images:
        raise SystemExit(f"No images found in {src_images}")

    ensure_dirs(out_root)

    errors: list[str] = []
    class_counts: Counter[int] = Counter()
    valid_items: list[Path] = []
    missing_labels = 0

    for img in images:
        label_path = src_labels / f"{img.stem}.txt"
        rows, row_errors = read_label_file(label_path)
        if row_errors:
            # missing label is recorded but image can still be included as empty? keep as missing.
            for e in row_errors:
                if e.startswith("missing_label:"):
                    missing_labels += 1
                errors.append(e)
        if not any(e.startswith("missing_label:") for e in row_errors):
            valid_items.append(img)
            for r in rows:
                class_counts[int(r[0])] += 1

    if not valid_items:
        raise SystemExit("No valid image-label pairs found.")

    splits, split_strategy = split_items(valid_items, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)

    for split, items in splits.items():
        for img in items:
            lbl = src_labels / f"{img.stem}.txt"
            dst_img = out_root / "images" / split / img.name
            dst_lbl = out_root / "labels" / split / lbl.name
            shutil.copy2(img, dst_img)
            if lbl.exists():
                shutil.copy2(lbl, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

    # Determine class names
    max_class = max(class_counts.keys()) if class_counts else -1
    if args.names:
        names = list(args.names)
    else:
        # generic fallback
        names = [f"class_{i}" for i in range(max_class + 1)]

    data_yaml = {
        "path": str(out_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(names),
        "names": names,
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    report = {
        "source_images": str(src_images),
        "source_labels": str(src_labels),
        "output": str(out_root),
        "total_images_found": len(images),
        "valid_pairs": len(valid_items),
        "missing_labels": missing_labels,
        "errors_count": len(errors),
        "errors_sample": errors[:50],
        "class_counts": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_strategy": split_strategy,
        "names": names,
    }
    report_path = out_root / "prepare_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nSaved data config: {out_root / 'data.yaml'}")
    print(f"Saved report: {report_path}")
    if errors:
        print(f"[WARN] Found {len(errors)} issues. See prepare_report.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

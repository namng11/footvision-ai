"""Stage authorized local artifacts. Never publishes data or runs inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import pandas as pd

from src.dashboard import load_demo
from src.paths import resolve_drive_root


def benchmarks(root):
    def read(name):
        return json.loads((root / "reports" / f"{name}.json").read_text(encoding="utf8"))

    det, cal = read("phase2_evaluation"), read("phase2_calibration")
    mot, roi = read("phase3_tracking_evaluation"), read("phase3_refinement")
    geometry = root / "experiments/phase3_refinement/geometry/verification.json"
    gate = json.loads(geometry.read_text(encoding="utf8"))["rectified_check_gate"]

    def metrics(row):
        return {key: row[key] for key in ("idf1", "mota", "motp", "id_switches",
                                          "false_positives", "false_negatives", "processing_fps")}

    return {
        "detection": [{"ID": k, "Configuration": det["experiment_specs"][k]["label"],
                       "Val AP50": det["val_metrics"][k]["mAP50"], "Test AP50": v["mAP50"],
                       "Test recall": v["recall"]} for k, v in det["test_metrics"].items()],
        "confidence": [{k: v[k] for k in ("threshold", "precision", "recall", "f1", "fp50")}
                       for v in cal["sweep"]],
        "tracking": {"Validation · 118575": metrics(mot["selected_validation_metrics"]),
                     "Held-out test · 118578": metrics(mot["test_metrics_fixed_config"])},
        "roi": {name: metrics(roi["ablation"][name]["metrics"]) for name in ("R0", "R1")},
        "calibration": {k: gate[k] for k in ("mean_residual_m", "max_residual_m", "threshold_m")},
    }


def browser_video(src, dst):
    cap = cv2.VideoCapture(str(src))
    codec = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little")
    cap.release()
    if codec == b"avc1":
        shutil.copyfile(src, dst)
        return
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError:
            raise SystemExit("Install FFmpeg or run: python -m pip install imageio-ffmpeg") from None
        exe = get_ffmpeg_exe()
    subprocess.run([exe, "-loglevel", "error", "-y", "-i", str(src), "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)


def stage_extended(root):
    base = root / "experiments/demo_120s"
    analytics = base / "analytics"
    reports = root / "reports"
    report = json.loads((reports / "demo_120s_summary.json").read_text())
    status = json.loads((reports / "demo_120s_status.json").read_text())
    data, summary = load_demo(analytics)
    if (status["stage"] != "completed" or report["analytics"] != summary
            or summary["last_frame"] != 4499 or status["demo"] != report["source"]
            or hashlib.sha256((base / "tracking.csv").read_bytes()).hexdigest()
            != report["tracking"]["csv_sha256"]):
        raise ValueError("Incomplete or inconsistent extended demo")
    raw = pd.read_csv(base / "tracking.csv").sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw, data[raw.columns], check_dtype=False)
    cap = cv2.VideoCapture(str(base / "demo.mp4"))
    meta = [cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                 cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)]
    cap.release()
    if meta != [4096, 1080, 25, 3000]:
        raise ValueError("Unexpected annotated video dimensions, FPS or length")
    out = Path("outputs/demo_120s")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("demo.mp4", "frame.png", "tracking.csv"):
        shutil.copyfile(base / name, out / name)
    for name in summary["artifacts"]:
        if Path(name).name != name:
            raise ValueError("Expected a plain artifact filename")
        if name != "analytics_summary.json":
            shutil.copyfile(analytics / name, out / name)
    shutil.copyfile(analytics / "analytics_summary.json", out / "analytics_summary.json")
    print("Private extended demo ready:", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--refresh-benchmarks", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="Stage the original short demo")
    args = parser.parse_args()
    root = args.root or resolve_drive_root()
    if not root:
        raise SystemExit("Set FOOTVISION_DRIVE_ROOT or pass --root pointing to FootVisionAI.")
    if args.refresh_benchmarks:
        Path("configs/benchmarks.json").write_text(
            json.dumps(benchmarks(root), indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    if not args.legacy and (root / "reports/demo_120s_status.json").exists():
        return stage_extended(root)
    base = root / "experiments/phase3_refinement"
    out = Path("outputs/demo")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("observations.csv", "track_statistics.csv", "team_statistics.csv", "analytics_summary.json"):
        shutil.copyfile(root / "experiments/phase4" / name, out / name)
    for image in (root / "experiments/phase4").glob("*.png"):
        shutil.copyfile(image, out / image.name)
    cap = cv2.VideoCapture(str(root / "datasets/mot/clips/118575.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1500)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame.shape[:2] != (1080, 4096) or not cv2.imwrite(str(out / "frame.png"), frame):
        raise SystemExit("Expected frame 1500 of datasets/mot/clips/118575.mp4")
    browser_video(base / "validation_tracking_demo.mp4", out / "demo.mp4")
    print("Private demo ready:", out)


if __name__ == "__main__":
    main()

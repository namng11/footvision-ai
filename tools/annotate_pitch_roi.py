"""Simple manual pitch ROI polygon annotator (OpenCV GUI, no GT used).

Usage (local machine with a display):
  python tools/annotate_pitch_roi.py \
      --video "G:\\My Drive\\FootVisionAI\\datasets\\mot\\clips\\118575.mp4" \
      --frame 1500 --out configs/roi_118575.yaml

Controls:
  Left click .... add polygon vertex (follow the visible pitch boundary clockwise)
  'z' ........... undo last vertex
  'r' ........... reset vertices
  's' ........... save YAML config + ROI preview PNG and exit
  'q' ........... quit without saving

Non-interactive preview from an existing config:
  python tools/annotate_pitch_roi.py --video <mp4> --frame 1500 \
      --config configs/roi_118575.yaml --preview-only --out outputs/roi_preview.png

The output YAML has the schema expected by configs/phase3_refinement.yaml:
  roi:
    enabled: true
    name: 118575_pitch
    tolerance_px: 12.0
    source_frame: 1500
    source_note: manual annotation from visible pitch boundary
    polygon: [[x0, y0], [x1, y1], ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.pitch_roi import PitchROI, render_roi_preview, save_roi_config


def read_frame(video_path: str | Path, frame_id: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_id} from {video_path}")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Manual pitch ROI polygon annotator")
    parser.add_argument("--video", required=True)
    parser.add_argument("--frame", type=int, default=1500)
    parser.add_argument("--out", default="configs/roi_annotation.yaml")
    parser.add_argument("--name", default="pitch_roi")
    parser.add_argument("--tolerance", type=float, default=12.0)
    parser.add_argument("--config", default=None, help="Existing ROI JSON/YAML config for preview-only")
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()

    frame = read_frame(args.video, args.frame)
    if args.preview_only:
        if not args.config:
            raise ValueError("--config is required with --preview-only")
        raw = Path(args.config).read_text(encoding="utf-8")
        try:
            cfg = json.loads(raw)
        except json.JSONDecodeError:
            import yaml

            cfg = yaml.safe_load(raw)
        roi = PitchROI.from_config(cfg.get("roi", cfg))
        out = render_roi_preview(frame, roi, args.out, title=f"source=frame {args.frame}")
        print(f"Preview saved: {out}")
        return 0

    display = cv2.resize(frame, (1024, 270))
    scale_x = frame.shape[1] / display.shape[1]
    scale_y = frame.shape[0] / display.shape[0]
    points: list[tuple[float, float]] = []
    tolerance = args.tolerance

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((round(x * scale_x, 1), round(y * scale_y, 1)))

    cv2.namedWindow("Pitch ROI annotation")
    cv2.setMouseCallback("Pitch ROI annotation", on_mouse)
    print("Click pitch boundary vertices; z=undo, r=reset, s=save, q=quit")
    while True:
        img = display.copy()
        pts_small = np.asarray([(int(round(x / scale_x)), int(round(y / scale_y))) for x, y in points], dtype=np.int32)
        if len(points) >= 2:
            cv2.polylines(img, [pts_small], len(points) >= 3, (0, 0, 255), 2)
        for i, (x, y) in enumerate(points):
            sx, sy = int(round(x / scale_x)), int(round(y / scale_y))
            cv2.circle(img, (sx, sy), 4, (0, 255, 255), -1)
            cv2.putText(img, str(i), (sx + 6, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(img, f"points={len(points)} tol={tolerance:g}px  z:undo r:reset s:save q:quit", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Pitch ROI annotation", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("z") and points:
            points.pop()
        elif key == ord("r"):
            points.clear()
        elif key == ord("q"):
            break
        elif key == ord("s"):
            roi = PitchROI(
                polygon=points,
                tolerance_px=tolerance,
                enabled=len(points) >= 3,
                name=args.name,
                source_frame=args.frame,
                source_note="manual annotation from visible pitch boundary",
            )
            cfg = {"roi": roi.to_config()}
            out_cfg = Path(args.out)
            out_cfg.parent.mkdir(parents=True, exist_ok=True)
            if out_cfg.suffix.lower() == ".json":
                out_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            else:
                import yaml

                out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            preview = out_cfg.with_name(out_cfg.stem + "_preview.png")
            render_roi_preview(frame, roi, preview, title=f"source=frame {args.frame}")
            print(f"Saved config: {out_cfg}\nSaved preview: {preview}")
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

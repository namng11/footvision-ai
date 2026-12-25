# Baseline Results — Phase 1

All numbers below are measured on this machine (`outputs/environment_report.json` and CLI logs), not estimates.

## Environment

| Item | Verified value |
| --- | --- |
| OS | Windows 11 (`Windows-10-10.0.26200-SP0`) |
| Python | 3.11.9 |
| PyTorch | 2.16.0+cpu (official CPU wheel) |
| CUDA available | No (`torch.cuda.is_available() == False`) |
| GPU | No NVIDIA GPU found (`nvidia-smi` unavailable; only `Intel(R) Iris(R) Xe Graphics` reported) |
| VRAM | N/A (no discrete GPU) |
| RAM | 15.71 GB |
| Disk free (D:) | 127.3 GB |
| NVIDIA driver | Not installed / not detectable |
| OpenCV | 5.1.0 |
| Ultralytics | 8.4.255 |
| CPU tensor op | 6.5 ms (512x512 matmul smoke test) |

## Baseline Configuration

| Parameter | Value |
| --- | --- |
| Weights | `yolo11n.pt` (COCO pretrained, auto-downloaded from Ultralytics releases, 5.4 MB) |
| Allowed classes | `person`, `sports ball` (COCO class names, no relabeling to `player`) |
| Confidence | 0.25 |
| IoU | 0.45 |
| imgsz | 640 |
| Device | `cpu` (resolved from `auto`) |
| Input video | `data/samples/match.mp4` (official SoccerTrack v2 demo clip, 4096x1080, 25 FPS, 750 frames, 30.0 s) |

## Processing Performance (Measured)

| Metric | Value |
| --- | --- |
| Processed frames | 750 |
| Total processing time | 114.90 s |
| Average processing FPS | 6.53 |
| Average time per frame (incl. one-time model init) | 153.2 ms |
| Total detections written | 863 (CSV rows) |
| Average detections per frame | 1.15 |
| Detected classes | `person`: 863, `sports ball`: 0 |
| Frames with zero detections | 297 / 750 (39.6%) |
| Confidence mean / median / max | 0.332 / 0.318 / 0.611 |
| Median bbox (w x h, original pixel scale) | 44.9 x 85.6 px |

Smoke test (`--max-frames 10`): 10 frames in 2.30 s (4.36 FPS incl. model load), 13 CSV rows. Outputs verified: `outputs/baseline_detection.mp4` (4096x1080, 25.0 FPS, 750 frames, same resolution/FPS as input) and `outputs/baseline_detections.csv` with the required 9-column schema.

## Ground-Truth Evaluation Metrics

**Not computed.** No labelled YOLO-format dataset is available in Phase 1: SoccerTrack v2 is gated behind Hugging Face authentication and the full download is ~145 GB. `scripts/evaluate_detector.py` ran and wrote `outputs/evaluation_report.json` with `"status": "skipped"`.

No Precision / Recall / mAP50 / mAP50-95 values are fabricated. These will be measured in Phase 2 against a fixed held-out split derived from SoccerTrack v2 `mot/<match_id>.txt` boxes (after forbidden COCO `person` → GT `player` mapping is avoided by using compatible classes only, or by mapping explicitly to COCO `person` for evaluation).

## Qualitative Error Analysis

1. **Small objects / full-pitch scale (dominant failure):** Panoramic 4096x1080 footage downscaled to 640 px for YOLO11n shrinks distant players to only a few pixels. The detector averages ~1.15 detections/frame while a full-pitch match typically shows 20+ players, and 39.6% of frames have no detections at all. Detected boxes are relatively large (median height 85.6 px), confirming that mostly near-camera or large figures are found.
2. **Missed ball:** 0 `sports ball` detections across 750 frames; the ball is sub-pixel/tiny at 640 px inference scale.
3. **Low confidence:** Maximum person confidence is 0.611; mean 0.332, close to the 0.25 threshold, so detections are unstable across frames.
4. **Overlay artifacts / false positive risk:** The official demo clip contains rendered GSR/BAS overlay graphics (minimap, labels, text) on top of panoramic footage. Some `person` detections may correspond to drawn elements or non-player people (staff/spectators), since COCO `person` does not distinguish players, goalkeepers and referees.
5. **Occlusion and overlapping players:** Dense clusters near the ball are not resolved at this resolution; no tracking is applied in Phase 1 to stabilize detections temporally.
6. **Motion blur:** Fast player movement in panoramic footage further reduces apparent detail at imgsz=640.

## Baseline to Preserve for Phase 2 Comparison

- `outputs/baseline_detection.mp4`, `outputs/baseline_detections.csv`
- 6.53 processing FPS (CPU, 4096x1080 input, imgsz=640), 1.15 det/frame, 863 total detections, 0 ball detections.
- Fine-tuned models should be evaluated on the same clip and on a held-out labelled split using the same `conf`, `iou`, `imgsz` settings for a fair comparison.

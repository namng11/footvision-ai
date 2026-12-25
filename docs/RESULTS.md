# Results

## Phase 1 Baseline (CPU, COCO YOLO11n)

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

---

## Phase 2 — Sliced Detection (Colab T4 GPU)

Measured from Drive artifacts: `reports/phase2_metrics.json`, `reports/phase2_evaluation.json`, `experiments/phase2_experiments.md`, `experiments/footvision_phase2/results.csv`, `experiments/footvision_phase2/args.yaml`.

### Training (actual, not configured)

| Item | Value |
| --- | --- |
| Configured epochs | 20 |
| **Actual epochs** | **6** (early stopping, patience=5) |
| Best epoch | **1** (`metrics/mAP50-95(B)=0.48157`, highest in `results.csv`) |
| Early stopping patience | 5 |
| Train / val sliced images | 1186 / 374 |
| Train / val labels | 9034 / 2864 |
| imgsz / batch / AMP / seed | 640 / 8 / true / 42 |
| GPU | Tesla T4 (Colab), `torch 2.14.1+cu130`, `ultralytics 8.4.255` |
| Training duration | 225.698 s total in `results.csv` (~0.063 h) |
| `exported_models/best.pt` | 5,497,498 B (~5.5 MB), SHA-256 matches `checkpoints/footvision_phase2/weights/best.pt`, differs from `last.pt` |

The model was **not** trained for the full 20 configured epochs. Validation mAP50-95 peaked at epoch 1 (0.48157) and declined to 0.37243 by epoch 6 while `train/box_loss` fell from 1.45889 to 1.19822. This is consistent with possible overfitting, but the cause is **not concluded** without further evidence (single training match, augmentation, label noise, and sliced boundary duplicates are all untested hypotheses).

### E01–E04 benchmark (100 val frames `118575`, 100 test frames `118578`, full-frame GT after tile merge)

| Exp | Config | val P | val R | val mAP50 | val mAP50-95 | val FPS | test P | test R | test mAP50 | test mAP50-95 | test FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | Pretrained YOLO11n, full-frame 640 | 0.463 | 0.011 | 0.0093 | 0.0041 | 57.85 | 0.714 | 0.032 | 0.0286 | 0.0109 | 56.59 |
| E02 | Pretrained YOLO11n, full-frame 1280 | 0.804 | 0.443 | 0.3708 | 0.1512 | 50.85 | 0.815 | 0.465 | 0.4015 | 0.1800 | 50.79 |
| E03 | Pretrained YOLO11n, sliced 640 | 0.773 | 0.774 | 0.6701 | 0.3758 | 12.73 | 0.794 | 0.810 | 0.7220 | 0.3954 | 13.66 |
| E04 | Fine-tuned YOLO11n, sliced 640 | 0.512 | 0.886 | 0.8190 | 0.4663 | 13.43 | 0.516 | 0.927 | 0.8977 | 0.5352 | 13.61 |

Key measured effects:
- **Small-object problem:** E01 (full-frame 640) misses 97% of GT players on test (recall 0.032, only 98 predictions vs 2200 GT boxes) because 4K panoramic players shrink to a few pixels.
- **Sliced inference improvement (pretrained):** E03 vs E01 test mAP50 0.7220 vs 0.0286; recall 0.810 vs 0.032; latency rises from 17.67 ms (56.59 FPS) to 73.18 ms (13.66 FPS).
- **Fine-tuning improvement:** E04 vs E03 test mAP50 0.8977 vs 0.7220, mAP50-95 0.5352 vs 0.3954, recall 0.927 vs 0.810, but precision drops 0.794 → 0.516 (3952 predictions vs 2200 GT boxes; TP50=2039, FP50=1913, FN50=161).
- **Precision–Recall trade-off:** E04 favours recall for tracking but produces many false positives; confidence calibration on validation is the next step before ByteTrack (see `docs/EXPERIMENTS.md`).

### Evaluation limitations (important)
- Precision/Recall/mAP are computed on **predictions already filtered at `conf=0.25`** (detector confidence floor) with global NMS IoU=0.45. This is **confidence-filtered AP**, not equivalent to COCO-standard AP (which scores detections down to very low confidence / `max_det` cap). Higher true AP at low confidence is possible; the frozen E01–E04 numbers must be read as operating-point metrics at `conf=0.25`.
- Latency (`time.perf_counter()` around `model.predict()`) has **no `torch.cuda.synchronize()` and no warm-up**, so GPU FPS is indicative rather than precisely synchronized timing.
- Custom single-class evaluator: greedy one-to-one matching by descending confidence, IoU thresholds `0.50:0.05:0.95`, 101-point interpolation; AP computed against full-frame MOT GT after tile coordinate restoration and global NMS. Not cross-checked with `pycocotools` (GT is MOT txt, not COCO JSON).
- **Offline processing scope only** (batch inference on 4K@25fps clips, no real-time requirement).
- **Limited generalization:** only one training match (`117093`), one validation match (`118575`), one test match (`118578`), and 100 sampled frames each; referees, spectators, and sideline people are not separated from players in MOT GT. Results should not be generalized to other leagues/cameras without broader validation.

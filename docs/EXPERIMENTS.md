# Experiments — Phase 2

All values are read from Google Drive artifacts (`G:\My Drive\FootVisionAI\` locally, `/content/drive/MyDrive/FootVisionAI/` on Colab). No benchmark from E01–E04 is overwritten.

## 1. Dataset split (by match, no frame mixing)

| Split | Match ID | Sampled frames | Sampling | Role |
|---|---|---:|---|---|
| Train | 117093 | 300 | `uniform_frame_ids` over 5976 frames (zero-based, evenly spaced) | Sliced training tiles |
| Val | 118575 | 100 | `uniform_frame_ids` over 6000 frames | Configuration selection + confidence calibration |
| Test | 118578 | 100 | `uniform_frame_ids` over 6000 frames | Final one-shot evaluation only |

`experiments/phase2_split_plan.json` records exact frame IDs and `missing_annotations` (0/300, 0/100, 0/100). MOT `.txt` files are zero-based (`frame=0..5975/5999`), aligned with `cv2.CAP_PROP_POS_FRAMES` zero-based seeking. MOT confidence field is `-1` (not provided) in this subset, so `parse_mot_annotations` keeps boxes with `conf != 0`.

Sliced dataset (`1024x1080`, horizontal overlap 20%, class `player`, `imgsz=640`): train 1186 images / 9034 labels; val 374 images / 2864 labels. `build_sliced_dataset` clips boxes to tile boundaries, converts to tile-local normalized YOLO coords, and drops empty tiles.

## 2. Training run (configured vs actual)

`experiments/footvision_phase2/args.yaml` + `results.csv`:
- Configured: `epochs: 20`, `patience: 5`, `batch: 8`, `imgsz: 640`, `amp: true`, `seed: 42`, `device: "0"`, `pretrained: true`, `model: yolo11n.pt`, `val: true`.
- **Actual: 6 epochs**, stopped by early stopping (best mAP50-95 at epoch 1 = 0.48157; final epoch 6 = 0.37243). Total time 225.698 s (~0.063 h) on Tesla T4.
- `exported_models/best.pt` (5,497,498 B) equals `checkpoints/footvision_phase2/weights/best.pt` (same SHA-256) and differs from `last.pt`.

Do **not** describe this as a 20-epoch training run. The observed train-loss decrease + val-mAP decrease is consistent with possible overfitting, but no root cause is asserted without further evidence.

## 3. E01–E04 evaluation audit

Results: `reports/phase2_evaluation.json`, `reports/phase2_metrics.json`, `experiments/phase2_experiments.md`.

| Check | Finding in `src/evaluate_sliced.py` / `src/detector.py` |
|---|---|
| One-to-one GT matching | Yes: per-frame `taken` set, greedy best-IoU assignment per prediction |
| IoU computation | Standard intersection / union in `_box_iou` |
| Confidence sorting | Yes: predictions sorted descending by confidence before matching and AP accumulation |
| 101-point AP interpolation | Yes: `np.linspace(0, 1, 101)`, max precision at recall>=r, averaged |
| IoU thresholds | `np.linspace(0.50, 0.95, 10)` = 0.50, 0.55, ..., 0.95 |
| Duplicate handling | YOLO per-tile NMS + class-agnostic `global_nms` (IoU=0.45) after restoring tile coordinates |
| Zero-based frame alignment | Yes: MOT IDs 0-based, `CAP_PROP_POS_FRAMES` 0-based, verified 300/100/100 annotated frames |
| Full-frame evaluation coordinates | Yes: `restore_box_to_frame` + clamp to `[0, W] x [0, H]` before GT matching |
| GPU sync + warm-up for latency | **Not implemented**: `time.perf_counter()` wraps `model.predict()` without `torch.cuda.synchronize()` or warm-up → FPS is indicative, not synchronized timing |

**Confidence-filtered AP:** `PlayerDetector` calls `model.predict(conf=0.25)`, so predictions below 0.25 never reach the evaluator. Reported Precision/Recall/mAP50/mAP50-95 are therefore **confidence-filtered AP at `conf=0.25`**, not COCO-standard AP over the full score range. `pycocotools` cross-check was not performed (GT is MOT txt, not COCO JSON; tile merging is custom). E01–E04 numbers are preserved unchanged to allow fair comparison.

## 4. Calibration plan (`notebooks/phase2_calibrate_detector.ipynb`)

Goal: reduce E04 false positives (test `FP50=1913` vs `TP50=2039`, `precision=0.516`, `recall=0.927`) before ByteTrack, without retraining or touching the E01–E04 benchmark.

- Weights: existing `exported_models/best.pt` (`{0: 'player'}`), no retraining, no dataset rebuild.
- Data: validation match `118575`, the same 100 frames; slicing `1024x1080`, overlap 20%, initial global NMS IoU 0.45.
- Single inference pass at `conf=0.05`, caching raw global-coordinate predictions with confidence scores; sweep thresholds `0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75` by filtering cached predictions then applying global NMS.
- Metrics: Precision, Recall, F1, TP/FP/FN (IoU=0.50), mAP50/mAP50-95, avg detections/frame; PR curve and F1-confidence curve.
- Selection rule: max validation F1 among thresholds with recall >= 0.85 (tracking-friendly). No forced detection count (not "22"), no test-set tuning.
- Duplicate/NMS evidence: global-NMS suppression ratio and remaining IoU>0.60 pair ratio; alternative NMS IoU 0.55/0.60 tested **only** if duplicate evidence is significant; otherwise NMS stays 0.45.
- Visual checks on 6 validation frames for duplicate boxes, referees, spectators, sideline people, and bad boxes.
- Detector confidence floor (`--conf`) is separate from ByteTrack high/low association thresholds.
- Optional final cell: one fixed-threshold test evaluation (`118578`) written to `reports/phase2_calibrated_test.json` with no further tuning; original `phase2_metrics.json` / `phase2_evaluation.json` untouched.
- Outputs: `reports/phase2_calibration.json`, `experiments/phase2_calibration/` (`threshold_sweep.csv`, `pr_curve.png`, `f1_confidence_curve.png`, `calibration_report.md`, `visual_checks/`).

## 5. Local integration & scope

- `models/best.pt` copied from Drive (not committed; `.gitignore` excludes `models/`, `*.pt`, videos).
- `configs/phase2.yaml` sets `models/best.pt`, `classes: [player]`, `slicing.enabled: true`; default `configs/settings.yaml` (Phase 1) preserved.
- CPU smoke on 3 frames of `data/samples/match.mp4`: 135 `player` detections (45/frame), mean conf 0.583, 2.49 FPS on CPU; no training on CPU.
- `pytest tests/ -q`: 23 passed, 0 failed.
- Scope remains offline batch processing; no Phase 3 implementation, no real-time requirement, no multi-camera. Results are limited to one training / one validation / one test match and should not be generalized without broader data.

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

## 4. Calibration (`notebooks/phase2_calibrate_detector.ipynb`, executed on Colab)

Goal: reduce E04 false positives (test `FP50=1913` vs `TP50=2039`, `precision=0.516`, `recall=0.927`) before ByteTrack, without retraining or touching the E01–E04 benchmark.

- Weights: existing `exported_models/best.pt` (`{0: 'player'}`), no retraining, no dataset rebuild.
- Data: validation match `118575`, the same 100 frames; slicing `1024x1080`, overlap 20%, global NMS IoU 0.45.
- Single inference pass at `conf=0.05`, cached global-coordinate predictions; swept `0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75` by filtering cached predictions then applying global NMS.
- Metrics: Precision, Recall, F1, TP/FP/FN (IoU=0.50), mAP50/mAP50-95, avg detections/frame; PR and F1-confidence curves saved to `experiments/phase2_calibration/`.

### Actual validation results and final decision

| conf | P | R | F1 | TP | FP | FN | avg det/frame |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.5115 | 0.8859 | 0.6486 | 1949 | 1861 | 251 | 38.10 |
| 0.35 | 0.6090 | 0.8418 | 0.7067 | 1852 | 1189 | 348 | 30.41 |
| 0.45 | 0.7722 | 0.7795 | 0.7758 | 1715 | 506 | 485 | 22.21 |
| **0.50** | **0.8908** | **0.7341** | **0.8049** | **1615** | **198** | **585** | **18.13** |
| 0.55 | 0.9317 | 0.6764 | 0.7838 | 1488 | 109 | 712 | 15.97 |
| 0.65 | 0.9704 | 0.5214 | 0.6783 | 1147 | 35 | 1053 | 11.82 |
| 0.75 | 0.9878 | 0.3691 | 0.5374 | 812 | 10 | 1388 | 8.22 |

Notebook's initial selection rule (`max F1 with recall >= 0.85`) chose `0.25` (recorded in `reports/phase2_calibration.json`, **left untouched**). **Final standalone decision overrides that rule to `confidence=0.50`** — highest validation F1 (0.804884), FP50 reduced 1861 → 198 (−89.36%) at the cost of recall 0.8859 → 0.7341. This is a validation-only decision; no tuning on test.

Duplicate/NMS sensitivity (at 0.25): 647 suppressed by global NMS (14.516% of pre-NMS), **0** remaining pairs with IoU>0.60; NMS 0.55/0.60 gave F1 0.647575 / 0.645363 vs 0.648586 at 0.45 → **NMS IoU kept at 0.45**.

Visual checks: 6 validation frames saved at `experiments/phase2_calibration/visual_checks/` (thr=0.25). **Not visually verified** in this session (image input unsupported); no FP cause (referees/spectators/sideline/bad boxes) is asserted.

`reports/phase2_calibrated_test.json` is a single fixed-threshold (`0.25`) test evaluation with no tuning; it belongs to the original operating point, not the final standalone `0.50` configuration.

## 5. Local integration & scope

- `models/best.pt` copied from Drive (not committed; `.gitignore` excludes `models/`, `*.pt`, videos, outputs).
- `configs/phase2.yaml` final standalone config: `models/best.pt`, `classes: [player]`, `slicing.enabled: true`, `1024x1080`/0.20 overlap, `imgsz: 640`, `iou: 0.45`, **`confidence: 0.50`**; default `configs/settings.yaml` (Phase 1) preserved.
- CPU smoke 3 frames with final config: 77 `player` detections (25.67/frame), conf min 0.515 / mean 0.761, 2.50 FPS on CPU; no training on CPU.
- `pytest tests/ -q`: 23 passed, 0 failed. E01–E04 benchmark files untouched.
- **Phase 3 starting recommendations (implemented locally; unvalidated until Colab run):** ByteTrack detector confidence floor `0.10`, `track_high_thresh=0.50`, `track_low_thresh=0.10`, `new_track_thresh=0.55`; evaluate with tracking metrics before adoption. Do not use standalone `0.50` as the tracker's detector floor.
- Scope remains offline batch processing; no real-time requirement, no multi-camera. Results are limited to one training / one validation / one test match and should not be generalized without broader data.

---

## 6. Phase 3 evaluation protocol (`notebooks/phase3_tracking_evaluation.ipynb`, awaiting Colab run)

### Fixed contiguous clips (declared before any run)
| Split | Match | Frame range (zero-based, `[start, end)`) | Duration @25 fps |
|---|---|---|---:|
| Validation (config selection) | 118575 | `[1500, 1750)` | 10 s |
| Held-out test (one-shot) | 118578 | `[3000, 3250)` | 10 s |

Unlike Phase 2's 100 uniformly sampled detection frames, tracking uses **contiguous** frames so Kalman prediction and track continuity are meaningful. MOT GT is 0-based (`0..5999`), aligned to `CAP_PROP_POS_FRAMES`.

### Tracker configurations compared on validation (max 3, cached detections)
| Name | high | low | new | buffer | match_thresh | fuse_score |
|---|---:|---:|---:|---:|---:|---|
| A_recommended | 0.50 | 0.10 | 0.55 | 30 | 0.80 | True |
| B_permissive | 0.40 | 0.10 | 0.45 | 30 | 0.80 | True |
| C_short_buffer | 0.50 | 0.10 | 0.55 | 15 | 0.90 | True |

Detection runs **once per clip** at `conf=0.10` with sliced tiles `1024x1080` / overlap `0.20` / `imgsz=640` / global NMS `0.45`; predictions + torso features are cached, then each tracker config runs on the same cache. Selection rule: **max validation IDF1, tie-break MOTA**. No tuning on test.

### Evaluator conventions (`src/evaluate_tracking.py`)
- `motmetrics 1.4` `MOTAccumulator`: cost = `1 - IoU`; pairs with `IoU < 0.50` set to NaN (cannot match); zero-based frame-by-frame update over the entire contiguous range including empty frames.
- Reported: `IDF1`, `MOTA`, `MOTP` (**motmetrics convention: mean(1 - IoU) over matched pairs, lower is better** — not Euclidean-distance MOTP), `num_switches` (ID switches), false positives (`num_false_positives`), false negatives (`num_misses`), predicted unique track IDs, processing FPS, `frame_continuity_ok`.
- Predicted IDs come solely from ByteTrack; GT IDs are used only for matching metrics (no identity leakage). Short-clip metrics are **not** full-match benchmarks.

### Calibration feasibility & team classification
- Drive `datasets/` contains only `mot/*.txt` + `mot/clips/*.mp4`; no `raw/` (65 keypoints, homography, `mapx/mapy`), no `gsr/`. Full-match panorama calibration is **not** assumed valid for the 4-minute MOT clips or their frame coordinates, and manual landmark calibration is not attempted without verified landmark imagery/GT.
- `PitchMapper.from_homography` validates residuals on independent check points before enabling metric mode; current run uses `PitchMapper.uncalibrated()` → `calibration_valid=false`, `coordinate_mode=image_space`, `pitch_x/y=null`, normalized minimap explicitly labelled "NOT METRIC". No distance/speed/heatmap.
- Team labels from grass-masked LAB torso features + single KMeans(k=2) fit on reliable tracks + temporal voting; `unknown` allowed. MOT txt has 22 player IDs only, no team labels → **qualitative evaluation / annotated demo examples only, no team accuracy claimed**.

### Local verification (before Colab)
`pytest tests/ -q` → **31 passed** (contract, empty frames, reset, torso crop bounds, team voting/unknown, pitch validation, CSV schema, MOT alignment). CPU smoke on 12 frames of `data/samples/match.mp4`: 301 track rows, 26 unique temporary IDs, continuity OK, 0.806 end-to-end FPS. No MOT tracking metrics claimed until the Colab notebook runs.

---

## 7. Phase 3.1 post-benchmark refinement protocol (`notebooks/phase3_refinement.ipynb`)

Post-benchmark because Phase 3 test results were already inspected. **No test-match tuning and no overwrite of Phase 3 reports.** Validation only: `118575` `[1500,1750)`, 250 contiguous frames, 5500 GT boxes.

| Run | Pipeline | Purpose |
|---|---|---|
| R0 | Phase 3 original (sliced detection → global NMS 0.45 → ByteTrack A_recommended) | Baseline reference |
| R1 | R0 + Pitch ROI Filtering (post-NMS, pre-ByteTrack) | Measure impact of removing off-pitch false detections |

Detector weights (`exported_models/best.pt`), conf floor `0.10`, slicing `1024x1080`/0.20/`imgsz=640`, global NMS `0.45`, ByteTrack `A_recommended` (`0.50/0.10/0.55/30/0.80/fuse=True`), GT and evaluator (`motmetrics`, IoU 0.50) are held fixed. Validation detections are cached **once**; R1 uses `DetectionCache.with_roi()` so no repeated YOLO inference occurs. Reported metrics: IDF1, MOTA, MOTP, ID switches, FP, FN, unique track IDs, removed detections, processing FPS, plus FP/FN trade-off. If R1 degrades validation quality significantly, the original pipeline is kept.

### ROI methodology
Manual multi-point polygon annotation of the **visible pitch boundary** on representative validation frame `118575` frame 1500 using `tools/annotate_pitch_roi.py` (OpenCV GUI; left-click vertices, `z` undo, `r` reset, `s` save YAML + preview PNG). Stored per-camera/per-video in `configs/phase3_refinement.yaml` (`roi.enabled`, `polygon`, `tolerance_px`, `source_frame`, `source_note`), toggleable via config and never hardcoded in the detector. Filtering uses bottom-center foot `(x1+x2)/2, y2` and `cv2.pointPolygonTest(contour, foot, True) >= -tolerance_px`, supporting concave boundaries of panoramic projection; no bounding-rectangle shortcut, no forced 22 detections/tracks, no GT/IDs/test metrics used to build the polygon. The number of removed detections is recorded before ByteTrack, and a preview image is exported for user verification.

### Calibration investigation findings (official sources)
- Hugging Face `atomscott/soccertrack-v2` card (`raw/` = 65 hand-annotated pitch keypoints per match, distortion maps, camera intrinsics; `gsr/` = frame-level metric pitch coordinates, jersey numbers, persistent IDs, roles, team sides; 20 panoramic half-match videos; 25 fps; 105 m x 68 m centre-origin pitch).
- Official `AtomScott/SoccerTrack-v2` repo: `docs/calibration.md`, `docs/ground_truth_creation.md`, `docs/format-gsr.md`, `src/calibration/generate_calibration_mappings.py` → `cv2.fisheye.calibrate` on 65 `(x_m, y_m) -> (u, v)` keypoints, `cv2.fisheye.undistortPoints` + `estimateNewCameraMatrixForUndistortRectify` + `initUndistortRectifyMap` (`mapx/mapy`), homography for pitch-plane projection. HF API file listing for `raw/118575` confirms `<match>_keypoints.json` (3.6 KB), `<match>_camera_intrinsics.npz` (2 KB), `<match>_homography.npy` (200 B), `<match>_mapx.npy` (17.7 MB), `<match>_mapy.npy` (8.8 MB).
- **Blockers:** files are gated (401 without `HF_TOKEN`); none exist on Drive; `datasets/mot/README.md` says the 10-minute/4-minute clip window within the full match is undocumented, and MOT clips are 4096x1080 with unverified panorama alignment → crop/scale relationship and clip-to-half frame offset are unverified. Manual landmark calibration / piecewise mapping cannot be validated without verified landmark imagery and independent check points. Therefore `calibration_valid=false`, `coordinate_mode=image_space`, `pitch_x/y=null`. Cell 6 of the notebook accepts `HF_TOKEN` from Colab Secrets and downloads only the small calibration files for verification; no tokens in source/logs.

### Local verification (Phase 3.1)
`pytest tests/ -q` → **37 passed** (adds `tests/test_pitch_roi.py`: concave polygon inside/outside, bottom-center foot, boundary tolerance, disabled behavior, empty detections, ROI cache → tracker continuity, calibration validity). CPU smoke (8 contiguous frames of `data/samples/match.mp4`, synthetic footprint only): R0 744 detections / 197 rows; R1 165 removed / 172 rows; both `frame_continuity_ok=true`. The supplied 34 vertices and 12 px tolerance are frozen for validation match 118575. Processing FPS includes cached ROI filtering time for R1. GPU ablation pending.

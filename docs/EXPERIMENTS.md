# Experiments — Phase 2

All values are read from Google Drive artifacts (`FOOTVISION_DRIVE_ROOT` locally, `/content/drive/MyDrive/FootVisionAI/` on Colab). No benchmark from E01–E04 is overwritten.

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
- **Phase 3 starting recommendations (subsequently selected on validation):** ByteTrack detector confidence floor `0.10`, `track_high_thresh=0.50`, `track_low_thresh=0.10`, `new_track_thresh=0.55`; evaluate with tracking metrics before adoption. Do not use standalone `0.50` as the tracker's detector floor.
- Scope remains offline batch processing; no real-time requirement, no multi-camera. Results are limited to one training / one validation / one test match and should not be generalized without broader data.

---

## 6. Phase 3 evaluation protocol (`notebooks/phase3_tracking_evaluation.ipynb`)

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
`pytest tests/ -q` → **31 passed** (contract, empty frames, reset, torso crop bounds, team voting/unknown, pitch validation, CSV schema, MOT alignment). CPU smoke on 12 frames of `data/samples/match.mp4`: 301 track rows, 26 unique temporary IDs, continuity OK, 0.806 end-to-end FPS.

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

### Phase 3.1 final verification

Use `python main_phase3.py --config configs/phase3_refinement.yaml --video <path-to-118575.mp4>` for the optional validation ROI. The default Phase 3 config remains unfiltered. The CLI skips the scoped polygon for other filenames and rejects mismatched dimensions. Validation R1 reduced FP by 45.90% with unchanged recall; see RESULTS for the full paired comparison.

`python -m tools.verify_calibration` reads existing Drive files and validation CSV on CPU. Outputs in `experiments/phase3_refinement/geometry/`: `verification.json`, `landmarks_118575.png`, `top_down_118575.png`. Green references, red projections and cyan independent checks are diagnostic only. No fit, inference or test tuning.

1. `raw/<match>/<match>_keypoints.json`: 65 entries mapping string `(x,y)` in metres to distorted `[u,v]` pixels. Reference extent 105 × 68 m, origin far left, +x right, +y near. Subtract (52.5,34) for the [release card](https://huggingface.co/datasets/atomscott/soccertrack-v2) centre convention. The older [GSR spec](https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md) differs on y and warns about unreliable size declarations. No GSR frame matching here.
2. Both NPZs have K, D, Knew, rvecs, tvecs and rms, no image size. Object arrays are unnecessary and pickle loading stays off. For 118575/118578, K focal pairs are (1627.58,80777.97)/(1606.03,2137.20), D first two (-0.06417,0.02268)/(-0.06547,0.02653), remaining two zero. Fit RMS 10.04/9.73 px. Following [generation code](https://github.com/AtomScott/SoccerTrack-v2/blob/main/src/calibration/generate_calibration_mappings.py), identity rectification and balance=1 reproduce Knew exactly at 4096×1080 for both. At 4096×1504 max absolute differences are 209.26/107.15. Frame overlay supports native pixels, scale 1, offset (0,0); no 212 px shift. This does not reconstruct the full video editing history.
3. [Half trimming](https://github.com/AtomScott/SoccerTrack-v2/blob/main/src/video_utils/trim_video_into_halves.py) treats padding as milliseconds (8436000/12002000 and 1901000/5516000). MOT-to-half offset remains unknown. Six 64×64 patches from frame 1500 matched within 1 px in ±16 px searches at frames 1562, 1625, 1687 and 1749. Sampled stability supports a static spatial check without time alignment. GSR joins would require synchronization.
4. [Calibration](https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/calibration.md), [H estimation](https://github.com/AtomScott/SoccerTrack-v2/blob/main/scripts/calibration/calculate_homography.py) and [projection](https://github.com/AtomScott/SoccerTrack-v2/blob/main/src/coordinate_conversion/convert_pitch_plane_to_image_plane.py): H maps corner-origin pitch metres to rectified pixels. Forward: H, inverse Knew, fisheye distortion using K,D. Inverse: `fisheye.undistortPoints(K,D,P=Knew)` then inverse H. `PanoramaCandidate` is isolated from production mapping.
5. Four checks read independently after fixing the transform, assuming standard [IFAB Law 1](https://www.theifab.com/laws/latest/the-field-of-play/) markings: x=16.5 or 88.5, y=34 ± sqrt(9.15² − 5.5²). These are manual estimates, not survey measurements. `PitchMapper.from_homography` tested rectified checks only. Left-side errors exceed 2 m. No correction fitted to checks; retain image-space fallback.

## 8. Phase 4 — CPU observation analytics

```bash
python main_phase4.py --sync
python main_phase4.py --track-id 1 --frames 1500 1600 --out outputs/example
python main_phase4.py --csv tracking.csv --video 118575.mp4 --frame 1500 --roi configs/phase3_refinement.yaml --team team_a --seconds 60 65
```

Default inputs resolve via `src.paths`. Custom CSVs disable implicit video and polygon; supply the matching source video or `--image frame.png --fps 25`. With neither, set native dimensions and FPS in `configs/phase4.yaml` for a blank canvas. Use absolute source timestamps and frame IDs, exclusive stops. Optional `--no-roi` disables the display mask. Only the default demo supports `--sync`. Custom selections write to `outputs/phase4_custom/` unless overridden.

- Keep raw CSV files intact. Validate uncalibrated mode and blank pitch fields, finite numeric inputs and in-frame boxes. Sort by ID/frame, keep highest confidence per duplicate frame and earliest frame per repeated timestamp within ID. Unknown labels remain separate. Preserve raw feet alongside recomputed box bottom-centres in `observations.csv`.
- Count one observation as one frame period. Observed seconds = count/FPS; span = (last − first + 1)/FPS. Coverage = observed/span. Team track-seconds sum concurrent observations; they can exceed clip duration.
- Sum Euclidean pixel steps within ID only. Require adjacent frames, positive timestamp increments within 0.00011 s of 1/FPS (CSV rounding), and at most 25 px per step. This configurable image heuristic has no physical interpretation. Each break starts a new run. No position smoothing or interpolation. Short means fewer than 25 observed frames; visualization minimum defaults to 1.
- Heatmaps use a 512×135 histogram and Gaussian σ=1.5 bins, independently scaled colorbars, panoramic RGB background, strict matching polygon display mask after smoothing. The mask does not change statistics. Color measures observed sample density; no possession or tactical inference. Trajectories mark first and last observation. Examples use longest observed IDs per group, capped at two.
- `track_statistics.csv`, `team_statistics.csv`, `observations.csv`, `analytics_summary.json`, `track_length_distribution.png`, plus heatmaps and trajectories for all, A, B, unknown, IDs 1 and 3. The JSON manifest lists files in `outputs/phase4/` and its Drive mirror. Archived test data was checked for schema and metadata only.

## 9. Phase 5 — Report provenance and local smoke test

`python -m tools.prepare_demo --root ./FootVisionAI` stages private files. Maintainers with the original reports may add `--refresh-benchmarks` to regenerate `configs/benchmarks.json`. The snapshot was compared with four JSON reports (`phase2_evaluation`, `phase2_calibration`, `phase3_tracking_evaluation`, `phase3_refinement`) and `experiments/phase3_refinement/geometry/verification.json`. It includes aggregate values only.

Run `python -m streamlit run app.py`. Check all five tabs, video playback, frame limits, unknown and individual selections, image changes and exported row counts. The UI slider includes its last frame; the analytics API receives an exclusive stop. Test the empty state with a missing `FOOTVISION_DEMO_DIR`. Upload one video’s CSV and set its dimensions and FPS. The 20 MB upload limit is intended for short offline clips. Model Evaluation always represents the fixed project experiments, independent of uploaded data.

## 10. Phase 6.1 — Long-sequence development protocol

Run `python -m tools.long_tracking` from the project root with full requirements and Drive mounted. Requires `datasets/mot/118575.txt`, `experiments/demo_120s/{tracking.csv,tracking_checkpoint.json}` and the frozen `configs/phase3_refinement.yaml`. Outputs are private: `reports/phase6_long_tracking_baseline.json` and `experiments/phase6/error_analysis/{B0,O1}/`. The report stores package versions, input fingerprints, configuration and metrics. No detector evaluation or GPU is needed.

- B0 evaluates the unchanged tracking CSV including false outputs. O1 constructs one fresh A_recommended tracker, passes lexicographically sorted xyxy boxes with score 1 and class 0 and exports active Kalman estimates at the same two-decimal precision as B0. GT IDs are excluded from the tracker. O1 is a diagnostic with privileged input; keep it separate from deployment and dashboard results.
- Zero-based [1500,4500), 25 FPS. Keep every GT row, including misses. The dataset's four trailing -1 values are placeholders. Use the original motmetrics accumulator, IoU ≥ 0.50 and carry-over matching. Count MATCH and SWITCH once each; exclude auxiliary TRANSFER, ASCEND and MIGRATE events. Check both sides of one-to-one assignment. MOTP is mean 1 − IoU. ID metrics use global trajectory assignment. TrackEval receives the full ungated IoU matrices, separate dense GT/prediction indices and no distractor filtering. HOTA, DetA and AssA average 19 thresholds from 0.05 to 0.95.
- `players.csv` includes all unmatched run lengths in frames, including leading/trailing misses. `tracks.csv` measures coverage over each inclusive predicted span. `events.csv` uses absolute frames; time bins start at playback zero. Five-second windows advance one second and are indexed by their last included second. No GT matches feed back into predictions.
- Treat 118575 as development and 118578 as previously inspected. Freeze all settings before a new independent evaluation. Verify official split membership, GT availability and permissions for a candidate such as 132877 before use.

## 11. Phase 6.2 — Fixed-cache replay

See [tracking optimization](TRACKING_OPTIMIZATION.md). From the repository root, with the private Drive mounted and the Phase 6.1 outputs available:

```bash
python -m tools.optimize_tracking verify
python -m tools.detection_attribution
python -m tools.optimize_tracking single --workers 4
python -m tools.optimize_tracking combined --workers 4
python -m tools.optimize_tracking midpoint --workers 2
python -m tools.tracking_report
```

Use an empty `outputs/phase6/optimization/` for fresh runs. Individual completed trials are reused by name. `verify` checks the video, model, manifest and chunks and requires exact A replay. Each experiment starts a new tracker and advances it over all frames once. Only evaluation resets at 750-frame boundaries. Tracker runtime sums local CPU wrapper update wall times (including input/output adaptation) and excludes loading, CSV generation, evaluation and rendering. Worker contention varies; these are approximate times. A short ID has fewer than 25 observations within the evaluated interval. A persistent false ID is never matched within that interval and has at least 25 observations.

`python -m tools.compare_tracking NAME [SECOND_NAME]` renders cropped, labeled comparisons beside A. Use `python -m tools.tracking_report --publish NAME` after review to write private Drive reports. This command only writes inside `FootVisionAI/reports/phase6_tracking_optimization.json` and `FootVisionAI/experiments/phase6/optimization/`. No public upload.

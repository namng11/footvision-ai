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

### Confidence calibration (validation only, `118575`, 100 frames)

Source: `reports/phase2_calibration.json`, `experiments/phase2_calibration/threshold_sweep.csv`. Single inference pass at `conf=0.05`, cached predictions, global NMS IoU=0.45, evaluated against full-frame GT.

| conf | Precision | Recall | F1 | TP50 | FP50 | FN50 | Avg det/frame | val mAP50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.5115 | 0.8859 | 0.6486 | 1949 | 1861 | 251 | 38.10 | 0.8190 |
| 0.35 | 0.6090 | 0.8418 | 0.7067 | 1852 | 1189 | 348 | 30.41 | 0.7969 |
| 0.45 | 0.7722 | 0.7795 | 0.7758 | 1715 | 506 | 485 | 22.21 | 0.7493 |
| **0.50** | **0.8908** | **0.7341** | **0.8049** | **1615** | **198** | **585** | **18.13** | **0.7158** |
| 0.55 | 0.9317 | 0.6764 | 0.7838 | 1488 | 109 | 712 | 15.97 | 0.6613 |
| 0.65 | 0.9704 | 0.5214 | 0.6783 | 1147 | 35 | 1053 | 11.82 | 0.5193 |
| 0.75 | 0.9878 | 0.3691 | 0.5374 | 812 | 10 | 1388 | 8.22 | 0.3638 |

**Decision:** notebook's initial rule (`recall >= 0.85`) selected `0.25`; **final standalone operating threshold is `confidence=0.50`** because it achieves the **highest validation F1 (0.804884)** among tested thresholds. This explicitly differs from the notebook's initial selection rule; original `reports/phase2_calibration.json` is preserved unchanged.

vs `0.25` on validation: Precision 51.15% → 89.08%, Recall 88.59% → 73.41%, F1 64.86% → 80.49%, FP50 1861 → 198 (−89.36%). This is the Precision–Recall trade-off chosen for clean standalone detections before tracking. These are **validation** results, not test metrics.

NMS IoU stays `0.45`: duplicate diagnostics at 0.25 showed 14.52% global-NMS suppression and 0 remaining pairs with IoU>0.60; alternative NMS IoU 0.55/0.60 did not improve F1 (0.647575 / 0.645363 vs 0.648586). Visual check images exist at `experiments/phase2_calibration/visual_checks/` (6 validation frames at thr=0.25) but **were not inspected visually** in this session (image input unsupported), so no cause of false positives is asserted.

`reports/phase2_calibrated_test.json` records a single fixed-threshold (`0.25`, the notebook's val-selected threshold) test evaluation; no threshold or NMS tuning was performed on test, and it is not used to select the final `0.50` standalone threshold. E01–E04 benchmark files are unchanged.

### Phase 3 (original protocol) ByteTrack starting recommendations

Detector confidence floor `0.10`, `track_high_thresh=0.50`, `track_low_thresh=0.10`, `new_track_thresh=0.55`. These settings were selected on validation; standalone `0.50` must not be used as the detector confidence floor for ByteTrack (tracker needs low-confidence detections for association).

---

## Phase 3 — Tracking / Team / Pitch Mapping (local implementation only)

Measured results follow the original local smoke test below.

### Architecture
`video frame → sliced E04 detection (conf=0.10, tile 1024x1080, overlap 0.20, imgsz=640) → restore full-frame coords → global NMS IoU=0.45 → one ByteTrack update per frame (single instance per video) → team classification → pitch mapping → CSV + annotated demo`.

- Tracker: Ultralytics `BYTETracker` (existing library, no custom tracking algorithm). Starting config `track_high=0.50`, `track_low=0.10`, `new_track=0.55`, `track_buffer=30`, `match_thresh=0.80`, `fuse_score=True`. Ultralytics' implementation has **no `frame_rate` parameter** (`track_buffer` is frame-based); video FPS is recorded in reports only. Track IDs are temporary within a video, not player identities.
- Team classification: grass-masked LAB torso crop (25–75% x, 15–65% y), one deterministic `KMeans(k=2)` fit on reliable track-level color prototypes, stable per-video cluster → `team_a`/`team_b` mapping, temporal voting per track with `unknown` abstention. No team GT exists in MOT txt → **qualitative only, no accuracy claimed**.
- Pitch mapping: no `datasets/raw/` calibration or `datasets/gsr/` on Drive for the 4-minute MOT clips; full-match panorama calibration is not assumed valid for them. `calibration_valid=false`, `coordinate_mode=image_space`, `pitch_x/y=null`; minimap shows normalized image positions with explicit "NOT METRIC" banner. No distance/speed/heatmap computed.

### Local CPU smoke (not a MOT benchmark)
12 contiguous frames of `data/samples/match.mp4` via `main_phase3.py --config configs/phase3.yaml --max-frames 12`: 1118 raw detections, 301 track rows, 26 unique temporary track IDs, `frame_continuity_ok=true`, team counts `team_a:24 / team_b:246 / unknown:31` (qualitative on overlay demo clip), `pitch_x/y` null, end-to-end `0.806 FPS` on CPU (detection dominates; tracking update 0.133 s for 12 frames). Unit tests: **31 passed** (`pytest tests/ -q`).

---

## Phase 3 — Final measured Colab results (original benchmark, preserved unchanged)

`reports/phase3_tracking_evaluation.json`, selected config `A_recommended`, IoU 0.50, `motmetrics` MOTP convention = mean(1 − IoU) (lower is better). Both clips: 250 contiguous frames, 5500 GT boxes, 22 GT IDs.

| Metric | Validation `118575` `[1500,1750)` | Test `118578` `[3000,3250)` |
|---|---:|---:|
| IDF1 | 0.7259 | 0.5884 |
| MOTA | 0.6753 | 0.4795 |
| MOTP | 0.2467 | 0.2312 |
| ID switches | 29 | 55 |
| False positives | 536 | 2138 |
| False negatives | 1221 | 670 |
| Unique predicted track IDs | 39 | 77 |
| Processing FPS | 8.29 | 6.723 |

Validation sweep (same cached detections): B_permissive IDF1 0.6130 / MOTA 0.3922 / FP 2291; C_short_buffer IDF1 0.7121 / MOTA 0.6687 / FP 539. Short-clip results only, not full-match benchmarks.

### Error analysis (artifact-verified)
From `experiments/phase3/demo/test_tracking.csv` (6968 rows, 77 temporary track IDs):
- **7 persistent near-static tracks** (≥100 frames, centroid std < 5 px) account for **1613 rows (23.1%)**: IDs 19 (foot 2461.7, 879.2; 9.5x55 box; conf 0.65; all 250 frames), 20 (857.0, 248.7), 22 (2848.3, 141.8), 23 (1718.5, 89.2), 24 (1412.9, 135.3), 36 (2496.0, 108.0), 53 (1695.9, 87.1). All 7 are labelled `team_a` (mean team_confidence 0.42–0.63), directly biasing team counts.
- Team distribution `team_a: 4475`, `team_b: 2164`, `unknown: 329`; cluster sizes 45 vs 17 reliable tracks, separation 33.41. Imbalance is consistent with static false tracks being absorbed into the larger cluster.
- Track fragmentation is reflected by 77 predicted IDs over 22 GT IDs and 55 ID switches on the test clip.
- **Visual confirmation not possible in this environment** (no image input); the static-track findings are quantitative from the exported CSV/video metadata only, and no cause beyond "stationary detection not moving like a player" is asserted.

## Phase 3.1 — Post-benchmark refinement (completed with image-space fallback)

`configs/phase3_refinement.yaml` isolates Pitch ROI Filtering (post-NMS, pre-ByteTrack) with detector weights, conf floor 0.10, global NMS 0.45 and ByteTrack A_recommended unchanged. `src/pitch_roi.py` uses a configurable multi-point polygon, bottom-center foot point, `cv2.pointPolygonTest` signed distance with `tolerance_px`, and exports an ROI preview for visual verification. R1 uses the 34 vertices from `configs/roi_118575.yaml` at frame 1500 with a 12 px tolerance, restricted to 118575.mp4 at 4096x1080. R0 uses the unfiltered cache. No polygon or tolerance is derived from GT boxes/IDs or test metrics.

`reports/phase3_refinement.json` agrees with `experiments/phase3_refinement/roi_ablation.csv`. Post-benchmark validation only: 118575 [1500,1750), 250 frames, 5500 GT boxes. No new test evaluation or claim of test improvement.

| Run | IDF1 | MOTA | MOTP ↓ | FP | FN | IDSW | IDs | Precision | Recall | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0.725933 | 0.675273 | 0.246725 | 536 | 1221 | 29 | 39 | 0.88868 | 0.778 | 7.368 |
| R1 | 0.743669 | 0.720000 | 0.246725 | 290 | 1221 | 29 | 38 | 0.93653 | 0.778 | 7.239 |

R1 removed 6629/17067 post-NMS detections (38.84%) before tracking. FP fell 246 (45.90%); IDF1 gained 1.77 and MOTA 4.47 percentage points. Retain the optional ROI for this camera. Identity switches persisted. Original Phase 3 reports remain unchanged.

### Metric verification: rejected for 118575

Manual readings on raw frame 1500 at four penalty arc/area intersections absent from the 65 supplied correspondences. Errors are Euclidean, measured in opposite directions.

| Landmark | Observed pixel | Forward error (px) | Inverse error (m) |
|---|---|---:|---:|
| Left far | 1166,272 | 12.5166 | 3.9124 |
| Left near | 979,345 | 12.9199 | 2.5181 |
| Right far | 2898,252 | 3.8363 | 0.9003 |
| Right near | 3094,322 | 11.6638 | 1.1609 |

Mean 2.1229 m, maximum 3.9124 m exceeds the existing 2 m maximum criterion. Even the best integer perturbation within ±3 px per axis for left far gives 2.8191 m. This sensitivity check does not establish survey accuracy. The 65 calibration references alone give median/max errors of 7.6445/27.8066 px and 1.7726/10.9385 m; they are not independent.

416/4569 candidate foot projections fall outside the pitch. This diagnostic includes boundary tolerance and potential detection errors; it cannot establish calibration quality alone. All 4569 original CSV rows retain `calibration_valid=false`, `coordinate_mode=image_space`, blank `pitch_x/y`. No metric approval for 118578.

## Phase 4 — Observed movement in image space

Validation 118575 R1, frames [1500,1750), timestamps [60,70) s, 4096×1080 at 25 fps. `experiments/phase3_refinement/validation_tracking.csv` provided 4569 observations across 38 temporary IDs. No duplicate ID/frame or ID/time pairs, invalid rows, timestamp breaks or rejected jumps. 19 gaps split observations into 57 runs; 4512 adjacent steps contributed to pixel paths.

| Group | Temporary IDs | Samples | Mean sample confidence |
|---|---:|---:|---:|
| team_a | 14 | 2237 | 0.7302 |
| team_b | 22 | 2180 | 0.6168 |
| unknown | 2 | 152 (3.33%) | 0.6399 |

Median track length 95 frames (range 6–250); 7 IDs below 25 observations, 12 with multiple runs. Mean within-span coverage 96.41%; median 100%. Mean of per-ID mean confidences 0.6361. These describe observation quality; a short track can be valid. Temporary IDs can split or switch and cannot count real players. No team accuracy inferred.

ID 36 illustrates the distinction: 15 observed frames (0.60 s) across 23 frame slots (0.92 s), 65.22% coverage, 2 runs, 13 valid steps, 18.62 px. The missing interval contributes no displacement. Perspective, camera geometry, detection jitter and ID switches limit interpretation. Pixel paths cannot support physical performance rankings.

Local run: 25.163 s from CLI main entry through plot generation, excluding imports, final JSON write and Drive upload. 13 PNGs, three CSVs and one summary JSON. Drive reports: `reports/phase4_summary.json`, `reports/phase4_status.json`.

## Phase 5 — Dashboard verification

The staged 118575 demo displayed 4,569 observations, 38 temporary IDs, 250 observed frames and 3.33% unknown samples. Chrome decoded the 4096 × 1080 H.264 excerpt (4 seconds). Selecting team A, track 1 and frames 1501–1749 inclusive produced one downloaded statistics row with 249 observations and 248 valid steps. The overview video retains its original excerpt when filtering. No benchmark was rerun.

## Extended qualitative validation demo — 118575

`reports/demo_120s_summary.json` records 639.67 s for the Colab session. FFprobe confirmed H.264 yuv420p, 4096 × 1080, 25 FPS, 3,000 frames and 120.000 s. Playback [0,120) s maps to source [60,180) s, frames [1500,4500). The last observation timestamp is 179.96 s. Frame overlays at 1500, 3000 and 4499 showed 14, 21 and 24 tracks respectively, matching the CSV.

- All 64,514 observations passed validation: 29,113 team A, 30,665 team B, 4,736 unknown (7.34%). No invalid rows, duplicate ID/frame or ID/timestamp pairs, or timestamp breaks.
- 354 temporary IDs yielded 674 contiguous runs and 63,840 valid steps. There were 316 gaps and four rejected jumps. 145 IDs (40.96%) contained multiple runs; 143 (40.40%) had fewer than 25 observations, including 24 singletons. These groups can overlap.
- Observed frames per ID: min 1, Q1 6, median 43.5 (1.74 s), Q3 165.5, max 2,975. Mean within-span coverage was 94.88%, median 100%. Even a singleton has full coverage within its own span. High coverage therefore does not establish persistent identity across the clip.

This is a qualitative demonstration of fragmentation and image-space movement. No new held-out score or player count is inferred. Calibration remains disabled and pitch coordinates are null.

## Phase 6.1 — Long development benchmark

118575 [1500,4500), 3,000 frames, 22 GT identities, 66,000 annotations. B0 uses the unmodified saved CSV. O1 uses oracle boxes and the same tracker for diagnosis only. Both use all GT. This is a separate development evaluation of existing footage.

| Metric | B0 | O1 |
|---|---:|---:|
| IDF1 | 0.359318 | 0.934704 |
| ID precision / recall | 0.363456 / 0.355273 | 0.934711 / 0.934697 |
| MOTA | 0.710045 | 0.998924 |
| MOTP (mean 1 − IoU, lower better) | 0.217609 | 0.113904 |
| HOTA / DetA / AssA | 0.359213 / 0.585576 / 0.221696 | 0.833797 / 0.873049 / 0.796395 |
| Output precision / recall @ 0.50 | 0.866091 / 0.846591 | 0.999606 / 0.999591 |
| ID switches | 373 | 18 |
| FP / FN | 8,639 / 10,125 | 26 / 27 |
| Mostly tracked / mostly lost | 16 / 0 | 22 / 0 |
| MOT fragmentations | 998 | 24 |
| Outputs / temporary IDs | 64,514 / 354 | 65,999 / 23 |
| Median observed frames per ID | 43.5 | 3,000 |
| Mean within-span coverage | 94.88% | 99.99% |

MOT fragmentations count interruptions between GT matches. The earlier 145 fragmented predicted IDs count tracks with multiple observation runs. [Error analysis and recommendations](TRACKING_ERROR_ANALYSIS.md).

## Phase 6.2 — Cache replay on development match 118575

The selected M90+N60 trial improved IDF1 .3593 → .4178, HOTA .3592 → .3948 and AssA .2217 → .2528. ID switches fell 373 → 290, MOT fragmentations 998 → 976, FP 8,639 → 4,084 and FN rose 10,125 → 10,240. Recall declined by 0.17 percentage points. IDF1 and HOTA improved in all four 30-second evaluations, with uneven changes in association and fragmentation. [All comparisons and selection rationale](TRACKING_OPTIMIZATION.md).

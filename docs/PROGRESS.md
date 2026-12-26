# Progress Log

| Task | Status | Notes |
| --- | --- | --- |
| 1.1 Workspace initialization | Done | Structure created, `.gitignore`, `requirements.txt`, `configs/settings.yaml`. Git 2.56.1 installed via winget and repo initialized with initial commit `bdd1deb`. |
| 1.2 Environment setup | Done | Python 3.11.9, `.venv`, CPU PyTorch 2.16.0+cpu (no NVIDIA GPU detected), OpenCV 5.1.0, Ultralytics 8.4.255, NumPy 2.4.6, pandas 3.1.2, matplotlib 3.11.2, PyYAML 6.0.5, pytest 9.2.0. `scripts/check_environment.py` → `outputs/environment_report.json`. |
| 1.3 Dataset research | Done | `docs/DATASET.md` from official sources. SoccerTrack v2 primary (CC BY 4.0, gated HF). |
| 1.4 Sample video preparation | Done | `data/samples/match.mp4` (30 MB official demo clip, 4096x1080, 25 FPS, 750 frames, 30 s). `src/video.py` verified via tests + full run. |
| 1.5 Detection dataset preparation | Blocked / ready | Gated HF access needed; no large download without approval. `scripts/prepare_dataset.py` implemented and verified on synthetic YOLO-format input (split, validation, class distribution, `data.yaml`). |
| 1.6 YOLO pretrained baseline | Done | `src/detector.py` with `yolo11n.pt`, COCO `person` + `sports ball` filter, configurable conf/iou/imgsz/device. |
| 1.7 Visualization + CSV | Done | `src/visualizer.py`, `outputs/baseline_detection.mp4` and `outputs/baseline_detections.csv` verified. |
| 1.8 CLI pipeline | Done | `main.py` smoke-tested (10 frames) then full run (750 frames). |
| 1.9 Baseline evaluation | Done (processing + qualitative) | `scripts/evaluate_detector.py` reports skipped GT metrics honestly (`outputs/evaluation_report.json`); processing metrics and error analysis in `docs/RESULTS.md`. |
| 1.10 Testing & documentation | Done | 11 pytest tests passing; README, PLAN, PROGRESS, DATASET, RESULTS updated. |

## Phase 2 — Sliced detection & calibration (Colab GPU)

| Task | Status | Notes |
| --- | --- | --- |
| 2.0 Local–Colab workflow | Done | `configs/paths.yaml` + `src/paths.py`; Drive = artifact exchange; `AGENTS.md`. |
| 2.1 Split by match (300/100/100) | Done | train `117093`, val `118575`, test `118578`; uniform temporal sampling; `experiments/phase2_split_plan.json`. |
| 2.2 Sliced dataset + inference | Done | `src/tiling.py`, `src/detector.py`, `src/evaluate_sliced.py`; tiles `1024x1080`, overlap `20%`, global NMS `0.45`, class `player` only. |
| 2.3 Smoke 1 epoch + full train | Done | Configured 20 epochs, **actual 6 epochs** (early stopping patience=5), best epoch 1, Tesla T4, ~225.7 s. Not 20 epochs trained. |
| 2.4 E01–E04 benchmark | Done | 100 val + 100 test frames, full-frame GT after tile merge; E04 selected on val mAP50; `reports/phase2_evaluation.json`. |
| 2.5 Evaluation audit | Done | One-to-one greedy matching, 101-point AP, IoU 0.50:0.05:0.95, zero-based frame alignment verified; **confidence-filtered AP at 0.25**; no GPU sync/warm-up in latency timing. Details in `docs/EXPERIMENTS.md`. |
| 2.6 Confidence calibration | Done (Colab) | `notebooks/phase2_calibrate_detector.ipynb` on val `118575` (100 frames), single `conf=0.05` cached pass, 7 thresholds. Notebook's initial rule (recall>=0.85) selected 0.25; **final decision overrides to `conf=0.50`** by highest validation F1 (0.804884). Original `reports/phase2_calibration.json` left untouched. NMS kept 0.45. |
| 2.7 Local integration | Done | `models/best.pt` local copy (5.5 MB, `{0: 'player'}`), `configs/phase2.yaml` final `confidence: 0.50`, CPU smoke 3 frames (25.67 det/frame, min conf 0.515), 23/23 tests pass, `.gitignore` verified. |
| 2.8 Docs & Phase 3 recommendations | Done | `AGENTS.md`, `docs/RESULTS.md`, `docs/EXPERIMENTS.md`, `docs/PROGRESS.md`; ByteTrack starting thresholds recorded as unvalidated recommendations. |

## Phase 3 — Tracking, team classification & pitch mapping

| Task | Status | Notes |
| --- | --- | --- |
| 3.1 ByteTrack integration | Done | `src/tracker.py` wraps Ultralytics `BYTETracker` (no custom tracking algorithm): one instance per video, one `update()` per frame incl. empty frames; detector floor 0.10, high 0.50, low 0.10, new 0.55, buffer 30. |
| 3.2 Team classification | Done | `src/team_classifier.py`: grass-masked LAB torso crop, one KMeans(k=2) fit per video on reliable track prototypes, temporal voting, `unknown` abstention. |
| 3.3 Pitch calibration check | Done (infeasible) | Drive has only `datasets/mot/*.txt` + `clips/*.mp4`; no `raw/` calibration or `gsr/`. `src/pitch_mapper.py` supports validated homography but defaults to `calibration_valid=false`, `coordinate_mode=image_space`, `pitch_x/y=null`. |
| 3.4 Pipeline, viz, CLI, CSV | Done | `src/tracking_pipeline.py`, `src/visualizer.py` (team colors, IDs, normalized minimap banner), `src/tracking_pipeline.export_tracking_csv`, `configs/phase3.yaml`, `main_phase3.py`. |
| 3.5 MOT evaluation + tests | Done | `src/evaluate_tracking.py` via `motmetrics` (MOTA/MOTP/IDF1/IDSW/FP/FN), `tests/test_phase3.py`; **31 passed**. |
| 3.6 CPU smoke | Done | 12 contiguous frames on `data/samples/match.mp4`, 301 track rows, 26 unique temporary IDs, continuity OK, 0.806 end-to-end FPS on CPU (not a MOT benchmark). |
| 3.7 Colab notebook | Done | `notebooks/phase3_tracking_evaluation.ipynb` ran on Colab T4; A_recommended selected on val. See `docs/RESULTS.md` Phase 3 section and `reports/phase3_tracking_evaluation.json`. |

## Phase 3.1 — Post-benchmark refinement & calibration investigation

| Task | Status | Notes |
| --- | --- | --- |
| 3.1.1 Review Phase 3 artifacts | Done | Verified quantitative error signals from `reports/phase3_tracking_evaluation.json` and `experiments/phase3/demo/test_tracking.csv`: 7 persistent static tracks (1613 rows, all `team_a`), incl. track 19 static foot (2461.7, 879.2) for 250 frames; team imbalance 4475 `team_a` / 2164 `team_b` / 329 `unknown`. Visual frame/video inspection unavailable in this environment (no image input). |
| 3.1.2 Pitch ROI module + annotation tool | Done | `src/pitch_roi.py` (multi-point polygon, bottom-center foot, `cv2.pointPolygonTest` + tolerance, preview export), `tools/annotate_pitch_roi.py`, `configs/phase3_refinement.yaml` (34 vertices, 12 px tolerance, R1 only), wired post-NMS/pre-ByteTrack in `src/tracking_pipeline.py`. |
| 3.1.3 Tests + CPU smoke | Done | `tests/test_pitch_roi.py`: inside/outside concave polygon, boundary tolerance, bottom-center, disabled, empty, tracker update, calibration validity; **37 passed**. CPU smoke 8 frames: R0 744 dets / 197 rows; synthetic-footprint R1 165 removed / 172 rows; continuity OK (not a benchmark). |
| 3.1.4 Official files | Done | Inspected keypoints, intrinsics, homographies and temporal padding for both matches. |
| 3.1.5 Colab refinement | Done | 118575 validation only. R1 removed 6629/17067 detections, FP fell 45.90%, FN unchanged. Original Phase 3 preserved. |
| 3.1.6 Geometry | Completed with fallback | On 118575 the independent maximum residual was 3.9124 m (limit 2 m). Image-space only. See `docs/RESULTS.md` and `docs/EXPERIMENTS.md`. 40 tests passed. |

## Phase 4 — Completed: image-space movement analytics

- Audited validation and archived test CSVs and demo metadata. Used validation only for analytics. The 100-frame demo covers part of the 250-frame CSV; overlays use original frame 1500.
- Implemented reusable observation processing, statistics, plots and CLI. Generated 17 files under `outputs/phase4/`, verified byte equality with Drive `experiments/phase4/` and checked both Phase 4 reports.
- 52 tests passed. Checked all 38 path sums and segment counts separately against the original CSV. CLI selection of ID 1, team A, frames [1500,1525) and seconds [60,60.4) returned 10 samples.
- No calibration changes, training or tracking rerun.

## Phase 5 — Completed locally

- Five Streamlit sections, private precomputed demo, custom CSV import, filtered statistics and download. H.264 copy staged locally from the MPEG-4 Part 2 excerpt.
- Clean dashboard virtual environment passed AppTest. Existing full environment: 58 tests passed. Chrome headless verified video progression, filters, download, changing plots, all sections and CSV upload handling.
- README, CV material, interview questions and release checklist prepared. Publication, redistribution and license selection await owner review.

## Extended portfolio demo

The completed Colab run produced a 120-second validation clip and matching analytics. The local dashboard prefers the verified extended artifacts and preserves the original short demo as fallback. Filters support source frames and playback seconds. The original model, tracker, ROI and evaluation results remain unchanged. No inference ran during integration.

## Phase 6.1 — Long tracking diagnosis

Reused the 120-second CSV and evaluated all 66,000 development annotations. B0 IDF1 0.3593, O1 oracle-input IDF1 0.9347. Saved the private report and both sets of per-player tables, event logs and plots to Drive. Prepared the cache notebook without running inference. No tracker optimization or new test match evaluation. See [analysis](TRACKING_ERROR_ANALYSIS.md).

## Phase 6.2 — Completed development replays

Verified the Colab detection cache and exact A replay. Evaluated 30 configurations over 120 seconds and four 30-second windows each. Reviewed three short failure clips. Selected opt-in M90+N60; original demo, dashboard and benchmarks are unchanged. [Analysis and limitations](TRACKING_OPTIMIZATION.md). Await approval before Phase 6.3.

# AGENTS.md — FootVision AI

## Objective
- FootVision AI: football player tracking & performance analytics from full-pitch video (detection, tracking, team classification, calibration, pitch mapping, distance/speed, heatmap, 2D minimap, dashboard, evaluation).
- Portfolio project for AI Engineer Intern (VNG/GreenNode). **Deadline: 2 days**. Prioritize working AI pipeline, measured results, demo quality over feature count.

## Stack
- Python 3.11, PyTorch, Ultralytics YOLO11n, ByteTrack, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, Streamlit, Pytest, YAML/JSON.
- No backend/frontend/DB/auth/microservices/Docker/LLM/multi-camera/Jersey OCR/pass/shot/possession/realtime.

## Status / Roadmap
- **Phase 1 DONE**: env checked, SoccerTrack v2 researched, sample video + YOLO11n COCO baseline (`person`,`sports ball` only), annotated video+CSV, tests/docs.
- **Phase 2 COMPLETE** (Colab T4): split by match 300/100/100 (train `117093`, val `118575`, test `118578`), sliced `1024x1080`/20% overlap/`imgsz=640`, class `player`; configured 20 epochs but **actual 6** (early stopping, best epoch 1). E04 selected on val mAP50; original test benchmark at `conf=0.25`: mAP50 0.8977, mAP50-95 0.5352, recall 0.927, precision 0.516, 13.61 FPS (confidence-filtered AP; unsynchronized GPU timing). Calibration on val 100 frames selected **standalone `confidence=0.50`** by highest val F1 (0.8049; P 0.8908, R 0.7341, FP 1861→198 vs 0.25), overriding initial recall>=0.85 rule; NMS IoU kept 0.45. `models/best.pt` local copy, `configs/phase2.yaml` final standalone config. See `docs/RESULTS.md`, `docs/EXPERIMENTS.md`.
- **Phase 3 IMPLEMENTED LOCALLY, AWAITING COLAB EVALUATION**: `src/tracker.py` (Ultralytics ByteTrack, one instance/video, one update/frame), `src/team_classifier.py` (LAB torso + 2-cluster KMeans + temporal voting), `src/pitch_mapper.py` (validated homography path + uncalibrated fallback), `src/tracking_pipeline.py`, `src/evaluate_tracking.py` (motmetrics), `configs/phase3.yaml`, `main_phase3.py`, 31 tests pass, CPU smoke OK. Notebook `notebooks/phase3_tracking_evaluation.ipynb` synced to Drive; **no MOT tracking metrics claimed until notebook runs**.
- **Phase 3 config (unvalidated until Colab):** detector floor `0.10` (NOT standalone `0.50`), `track_high_thresh=0.50`, `track_low_thresh=0.10`, `new_track_thresh=0.55`, `track_buffer=30`; Ultralytics BYTETracker has no `frame_rate` parameter (frame-based buffer).
- **Calibration status:** no `raw/` calibration or `gsr/` data on Drive for the 4-minute MOT clips → `calibration_valid=false`, `coordinate_mode=image_space`, `pitch_x/y=null`, normalized minimap only (not meters); no distance/speed/heatmap.
- **Phase 3 COMPLETE (Colab T4):** val/test 118575/118578 clips `[1500,1750)` / `[3000,3250)` (250 frames, 5500 GT boxes each). A_recommended val IDF1 0.7259, MOTA 0.6753, MOTP 0.2467, IDSW 29, FP 536, FN 1221, 8.29 FPS; test IDF1 0.5884, MOTA 0.4795, MOTP 0.2312, IDSW 55, FP 2138, FN 670, 77 unique IDs, 6.723 FPS. Artifacts: `reports/phase3_tracking_evaluation.json`, `reports/phase3_status.json`, `reports/phase3_calibration.json`, `experiments/phase3/`.
- **Phase 3.1 IN PROGRESS (post-benchmark refinement, `PHASE_3_1_INPUT_REQUIRED`):** error analysis verified static false tracks from `experiments/phase3/demo/test_tracking.csv` (7 persistent static tracks, 1613 rows, all `team_a`; track 19 static at foot (2461.7, 879.2) across 250 frames); `src/pitch_roi.py` polygon + bottom-center foot + tolerance, `tools/annotate_pitch_roi.py`, `configs/phase3_refinement.yaml`, `tests/test_pitch_roi.py` (37 total pass), `notebooks/phase3_refinement.ipynb`. **Blocked on user:** manual ROI polygon on visible pitch boundary of 118575 frame 1500 (no image input in this environment) and gated HF calibration files (`HF_TOKEN` in Colab Secrets). Official SoccerTrack v2 `raw/<match>` has 65 keypoints, fisheye intrinsics/distortion maps and homography; `gsr/` has 105x68 m centre-origin pitch coords, but clip-to-panorama geometry/offset is undocumented → `calibration_valid=false` until verified.
- Phase 4: analytics/evaluation (deferred; metric calibration unverified, fallback image-space only). Phase 5: Streamlit/tests/release (not started).
- All metrics are real; no fake benchmarks. Offline processing only; limited generalization (1 train / 1 val / 1 test match).

## Environment
- **Local (dev/test):** Windows 11, i5-11400H, no NVIDIA GPU detected (Intel Iris Xe only), 15.7 GB RAM, Python 3.11.9 venv `.venv`, PyTorch 2.16.0+cpu.
- **Colab (training):** Google Colab Free + Drive. Save checkpoints/artifacts to Drive.
- Repo root (local source of truth): `D:\playertrackCV` (git). Do not move `.git`/`.venv` to Drive.

## Data & Paths
- **Dataset:** SoccerTrack v2 (CC BY 4.0, gated HF; already downloaded by user to Drive). MOT subset for detection: matches 117093/118575/118578 (`datasets/mot/*.txt` + `datasets/mot/clips/*.mp4`, 4K@25fps, ~4 min each, frame-aligned).
- **Google Drive root (Colab):** `/content/drive/MyDrive/FootVisionAI/`
- **Google Drive root (local, Drive Desktop):** resolve via `FOOTVISION_DRIVE_ROOT` env var or `configs/paths.yaml` candidates (current local mount: `G:\My Drive\FootVisionAI`).
- Drive layout: `datasets/`, `notebooks/`, `checkpoints/`, `experiments/`, `reports/`, `exported_models/`.
- Key artifacts: `exported_models/best.pt`, `reports/phase2_status.json`, `reports/phase2_evaluation.json`, `reports/phase2_metrics.json`, `reports/phase2_calibration.json`, `reports/phase2_calibrated_test.json` (fixed at val-selected 0.25; not retuned on test), `experiments/phase2_experiments.md`, `experiments/phase2_calibration/`; Phase 3: `reports/phase3_tracking_evaluation.json`, `reports/phase3_status.json`, `reports/phase3_calibration.json`, `experiments/phase3/`; pending Phase 3.1: `reports/phase3_refinement.json`, `reports/phase3_calibration_investigation.json`, `reports/phase3_refinement_status.json`, `experiments/phase3_refinement/`.
- Shared path config: `configs/paths.yaml` + `src/paths.py`. Never hardcode machine-specific absolute paths in shared code.

## Workflow
- Local repo = source of truth. Google Drive = exchange for dataset/notebooks/checkpoints/reports/exported models.
- Create notebooks locally, copy to `Drive/FootVisionAI/notebooks/`. Colab reads dataset from Drive, trains on temp storage, saves outputs back to Drive. OpenCode reads artifacts from Drive after user runs notebook.
- Do not copy full dataset to local; check metadata/existence only. Do not install MCP/OAuth/GCP/SSH/complex integrations.

## Working Rules
- Tận dụng Phase 1; no rework/overengineering. Keep changes small and verifiable.
- No fake metrics/benchmarks; report blockers honestly.
- Development & testing local; training on Colab. No paid services.
- Use English for code/names/docs; Vietnamese for chat with user. Save tokens.
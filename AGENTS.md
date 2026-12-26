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
- **Phase 3 config (A_recommended):** detector floor `0.10` (NOT standalone `0.50`), `track_high_thresh=0.50`, `track_low_thresh=0.10`, `new_track_thresh=0.55`, `track_buffer=30`; Ultralytics BYTETracker has no `frame_rate` parameter (frame-based buffer).
- **Calibration rejected for 118575:** eight small official files on Drive under `datasets/raw/{118575,118578}`. Fisheye correction + inverse H failed independent checks (3.9124 m max vs 2 m limit). Keep `calibration_valid=false`, `image_space`, null pitch coordinates. See `python -m tools.verify_calibration` and `experiments/phase3_refinement/geometry/`.
- **Phase 3 COMPLETE (Colab T4):** val/test 118575/118578 clips `[1500,1750)` / `[3000,3250)` (250 frames, 5500 GT boxes each). A_recommended val IDF1 0.7259, MOTA 0.6753, MOTP 0.2467, IDSW 29, FP 536, FN 1221, 8.29 FPS; test IDF1 0.5884, MOTA 0.4795, MOTP 0.2312, IDSW 55, FP 2138, FN 670, 77 unique IDs, 6.723 FPS. Artifacts: `reports/phase3_tracking_evaluation.json`, `reports/phase3_status.json`, `reports/phase3_calibration.json`, `experiments/phase3/`.
- **PHASE_3_1_COMPLETED_FALLBACK**: post-benchmark validation only, 118575 [1500,1750). R0 to R1: FP 536 to 290, IDF1 0.7259 to 0.7437, MOTA 0.6753 to 0.7200. Opt-in `configs/phase3_refinement.yaml`: 34 vertices, 12 px, 118575.mp4 at 4096x1080 only. Original Phase 3 unchanged. 40 tests passed.
- **PHASE_4_COMPLETED**: `python main_phase4.py` uses the 118575 validation CSV and one original frame, CPU only. 4569 observations, 38 temporary IDs, 57 runs, 4512 valid pixel steps. 52 tests passed. Local `outputs/phase4/` mirrored to `experiments/phase4/`, `reports/phase4_summary.json` and `reports/phase4_status.json`. Image-space only; keep physical analytics disabled.
- **PHASE_5_COMPLETED**: local Streamlit dashboard (`python -m streamlit run app.py`), 58 tests, Chrome smoke test and portfolio docs. Private staged demo in ignored `outputs/demo/`; public checkout uses aggregate `configs/benchmarks.json` and supports user CSVs. See `docs/RELEASE.md`. No license selected, public push, upload or tag authorized.
- **Extended demo**: qualitative validation 118575 [1500,4500), 25 FPS, 120 s, 64,514 observations, 354 temporary IDs. `tools.prepare_demo` stages `experiments/demo_120s/` and validates against `reports/demo_120s_{summary,status}.json`. Default `outputs/demo_120s/`, fallback `outputs/demo/`. Playback time = source time minus 60 s. Keep the original 250-frame benchmarks unchanged.
- **Phase 6.1**: `python -m tools.long_tracking` on 118575 development [1500,4500). B0 IDF1 0.3593, 373 switches; diagnostic O1 0.9347, 18 switches. Drive `reports/phase6_long_tracking_baseline.json`, `experiments/phase6/error_analysis/{B0,O1}`. No saved raw detections. `notebooks/phase6_detection_cache.ipynb` prepared only; await approval before 6.2. 118578 already inspected; reserve an independent match after freezing settings. See `docs/TRACKING_ERROR_ANALYSIS.md`.
- **Phase 6.2 completed**: verified Drive cache `experiments/phase6/detection_cache/`, 30 CPU replays on development 118575. Opt-in `configs/phase6_optimized.yaml` (M90+N60) IDF1 .4178 HOTA .3948 IDSW 290. Original A demo unchanged. See `docs/TRACKING_OPTIMIZATION.md`, `reports/phase6_tracking_optimization.json`, `experiments/phase6/optimization/`. Await approval before Phase 6.3.
- All metrics are real; no fake benchmarks. Offline processing only; limited generalization (1 train / 1 val / 1 test match).

## Environment
- **Local (dev/test):** Windows 11, i5-11400H, no NVIDIA GPU detected (Intel Iris Xe only), 15.7 GB RAM, Python 3.11.9 venv `.venv`, PyTorch 2.16.0+cpu.
- **Colab (training):** Google Colab Free + Drive. Save checkpoints/artifacts to Drive.
- Local repository is the source of truth. Do not move `.git`/`.venv` to Drive.

## Data & Paths
- **Dataset:** SoccerTrack v2 (CC BY 4.0, gated HF; already downloaded by user to Drive). MOT subset for detection: matches 117093/118575/118578 (`datasets/mot/*.txt` + `datasets/mot/clips/*.mp4`, 4K@25fps, ~4 min each, frame-aligned).
- **Google Drive root (Colab):** `/content/drive/MyDrive/FootVisionAI/`
- **Google Drive root (local, Drive Desktop):** resolve via `FOOTVISION_DRIVE_ROOT` env var or `configs/paths.yaml` candidates.
- Drive layout: `datasets/`, `notebooks/`, `checkpoints/`, `experiments/`, `reports/`, `exported_models/`.
- Key artifacts: `exported_models/best.pt`, `reports/phase2_status.json`, `reports/phase2_evaluation.json`, `reports/phase2_metrics.json`, `reports/phase2_calibration.json`, `reports/phase2_calibrated_test.json` (fixed at val-selected 0.25; not retuned on test), `experiments/phase2_experiments.md`, `experiments/phase2_calibration/`; Phase 3: `reports/phase3_tracking_evaluation.json`, `reports/phase3_status.json`, `reports/phase3_calibration.json`, `experiments/phase3/`; Phase 3.1: `reports/phase3_refinement.json`, `reports/phase3_calibration_investigation.json`, `reports/phase3_refinement_status.json`, `experiments/phase3_refinement/`.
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

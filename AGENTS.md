# AGENTS.md — FootVision AI

## Objective
- FootVision AI: football player tracking & performance analytics from full-pitch video (detection, tracking, team classification, calibration, pitch mapping, distance/speed, heatmap, 2D minimap, dashboard, evaluation).
- Portfolio project for AI Engineer Intern (VNG/GreenNode). **Deadline: 2 days**. Prioritize working AI pipeline, measured results, demo quality over feature count.

## Stack
- Python 3.11, PyTorch, Ultralytics YOLO11n, ByteTrack, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, Streamlit, Pytest, YAML/JSON.
- No backend/frontend/DB/auth/microservices/Docker/LLM/multi-camera/Jersey OCR/pass/shot/possession/realtime.

## Status / Roadmap
- **Phase 1 DONE** (commit baseline): env checked, SoccerTrack v2 researched, sample video + YOLO11n COCO baseline (`person`,`sports ball` only), annotated video+CSV, tests/docs. See `docs/PROGRESS.md`, `docs/RESULTS.md`.
- Phase 2: YOLO fine-tuning on Colab (SoccerTrack v2 MOT subset). Phase 3: tracking/team/homography. Phase 4: analytics/evaluation. Phase 5: Streamlit/tests/release.
- Baseline metrics are real (CPU 6.53 FPS, 1.15 det/frame, 0 ball det). No fake benchmarks.

## Environment
- **Local (dev/test):** Windows 11, i5-11400H, no NVIDIA GPU detected (Intel Iris Xe only), 15.7 GB RAM, Python 3.11.9 venv `.venv`, PyTorch 2.16.0+cpu.
- **Colab (training):** Google Colab Free + Drive. Save checkpoints/artifacts to Drive.
- Repo root (local source of truth): `D:\playertrackCV` (git). Do not move `.git`/`.venv` to Drive.

## Data & Paths
- **Dataset:** SoccerTrack v2 (CC BY 4.0, gated HF; already downloaded by user to Drive). MOT subset for detection: matches 117093/118575/118578 (`datasets/mot/*.txt` + `datasets/mot/clips/*.mp4`, 4K@25fps, ~4 min each, frame-aligned).
- **Google Drive root (Colab):** `/content/drive/MyDrive/FootVisionAI/`
- **Google Drive root (local, Drive Desktop):** resolve via `FOOTVISION_DRIVE_ROOT` env var or `configs/paths.yaml` candidates (current local mount: `G:\My Drive\FootVisionAI`).
- Drive layout: `datasets/`, `notebooks/`, `checkpoints/`, `experiments/`, `reports/`, `exported_models/`.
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
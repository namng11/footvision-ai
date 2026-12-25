# Progress Log — Phase 1

| Task | Status | Notes |
| --- | --- | --- |
| 1.1 Workspace initialization | Done | Created structure, `.gitignore`, `requirements.txt`, `configs/settings.yaml`. Git CLI not installed on PATH (blocker noted). |
| 1.2 Environment setup | In progress | Python 3.11.9 via `py -3.11`; `.venv` created; CPU PyTorch installed (no NVIDIA GPU detected). Remaining deps pending. |
| 1.3 Dataset research | Done | `docs/DATASET.md` written from official sources. SoccerTrack v2 selected as primary (gated HF). |
| 1.4 Sample video | Done | Downloaded 30 MB official SoccerTrack v2 demo clip to `data/samples/match.mp4`; `src/video.py` implemented. Metadata/sequential read to be verified after deps installed. |
| 1.5 Detection dataset | Blocked (deferred) | Gated HF access required; no large download without approval. `scripts/prepare_dataset.py` implemented and ready for YOLO-format data. |
| 1.6 YOLO pretrained baseline | Implemented, pending run | `src/detector.py` written; weights auto-download on first run. |
| 1.7 Visualization + CSV | Implemented, pending run | `src/visualizer.py` written; CSV schema defined. |
| 1.8 CLI pipeline | Implemented, pending run | `main.py` written. |
| 1.9 Baseline evaluation | Pending | `scripts/evaluate_detector.py` written; no ground truth yet → processing performance + qualitative analysis only. |
| 1.10 Testing & docs | Partially done | Tests and core docs written; pytest to run after deps install. |

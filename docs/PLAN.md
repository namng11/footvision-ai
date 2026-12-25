# Project Plan

## Scope (Phase 1 only)

Environment, dataset research, sample video, YOLO pretrained detection baseline, annotated video + CSV, unit tests, documentation.

Phases 2–5 are planned but not implemented here:
- Phase 2: YOLO fine-tuning on Google Colab with a small SoccerTrack v2 MOT-derived dataset.
- Phase 3: Player tracking (ByteTrack), team classification, camera calibration / homography.
- Phase 4: Distance/speed estimation, heatmap, 2D minimap, evaluation.
- Phase 5: Streamlit dashboard, testing, GitHub release.

## Phase 1 Decisions

1. **CPU PyTorch**: No NVIDIA GPU detected on this machine (`nvidia-smi` not found; `Win32_VideoController` lists Intel Iris Xe only), so the official CPU PyTorch wheel was installed. `device: auto` resolves to `cpu` here and `0` on a CUDA machine.
2. **Allowed classes**: COCO classes `person` and `sports ball` only; no re-labelling of all persons to `player`.
3. **Sample video**: 30 MB official SoccerTrack v2 demo clip from GitHub Pages, avoiding unapproved large dataset downloads.
4. **Evaluation**: No fake metrics. Precision/Recall/mAP deferred until a labelled YOLO-format dataset is prepared.
5. **Dataset split policy**: group by source prefix to avoid putting consecutive frames of one clip across train/test (implemented in `scripts/prepare_dataset.py`).

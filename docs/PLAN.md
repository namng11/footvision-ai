# Project Plan

## Final MVP through Phase 5

Offline detection, tracking and image-space observation analytics. Metric calibration failed independent checks. Exclude physical performance estimates, fitness comparisons and player identity claims.

- Phase 1: Environment, sample video, pretrained detection baseline, annotated video + CSV.
- Phase 2: YOLO fine-tuning on Google Colab with a small SoccerTrack v2 MOT-derived dataset.
- Phase 3: Player tracking (ByteTrack), team classification, camera calibration / homography.
- Phase 4: Pixel paths, observation durations and coverage, gap-aware trajectories, sample-density heatmaps and track quality summaries.
- Phase 5: Local Streamlit dashboard, testing and portfolio preparation completed. Publication requires owner approval.

### Phase 5 integration

`tools.prepare_demo` stages private artifacts. `app.py` reads cached validation data through `src.dashboard`, uses Phase 4 PNGs for complete views and recomputes `prepare_observations`, `statistics` and plots for selections. The first selected point has no incoming step. Unknown labels stay separate. Uploaded observations use their own dimensions, FPS and a blank canvas. Evaluation uses an aggregate report snapshot. No inference is required.

## Phase 1 Decisions

1. **CPU PyTorch**: No NVIDIA GPU detected on this machine (`nvidia-smi` not found; `Win32_VideoController` lists Intel Iris Xe only), so the official CPU PyTorch wheel was installed. `device: auto` resolves to `cpu` here and `0` on a CUDA machine.
2. **Allowed classes**: COCO classes `person` and `sports ball` only; no re-labelling of all persons to `player`.
3. **Sample video**: 30 MB official SoccerTrack v2 demo clip from GitHub Pages, avoiding unapproved large dataset downloads.
4. **Evaluation**: No fake metrics. Precision/Recall/mAP deferred until a labelled YOLO-format dataset is prepared.
5. **Dataset split policy**: group by source prefix to avoid putting consecutive frames of one clip across train/test (implemented in `scripts/prepare_dataset.py`).

# Project Plan

## Revised MVP through Phase 4

Offline detection, tracking and image-space observation analytics. Metric calibration failed independent checks. Exclude physical performance estimates, fitness comparisons and player identity claims.

- Phase 1: Environment, sample video, pretrained detection baseline, annotated video + CSV.
- Phase 2: YOLO fine-tuning on Google Colab with a small SoccerTrack v2 MOT-derived dataset.
- Phase 3: Player tracking (ByteTrack), team classification, camera calibration / homography.
- Phase 4: Pixel paths, observation durations and coverage, gap-aware trajectories, sample-density heatmaps and track quality summaries.
- Phase 5: Streamlit dashboard, testing, GitHub release (awaiting approval).

### Phase 5 integration

Read `outputs/phase4/analytics_summary.json` for the current artifact list and display the two statistics CSVs and PNGs. For interactive selections cache the original tracking CSV and the representative RGB frame, then call `src.analytics.prepare_observations(raw, (width, height), fps, max_step_px, track_id=..., team=..., frames=(start, stop), seconds=(lo, hi))`. Recompute steps after filtering so the first point has no incoming displacement. Pass the returned observations to `statistics(d, fps, short_frames)` and `src.movement_plots.heatmap`, `trajectory` or `length_plot` (Matplotlib figures). Preserve image-space labels, separate unknown samples and limit selections to one video. No inference required.

## Phase 1 Decisions

1. **CPU PyTorch**: No NVIDIA GPU detected on this machine (`nvidia-smi` not found; `Win32_VideoController` lists Intel Iris Xe only), so the official CPU PyTorch wheel was installed. `device: auto` resolves to `cpu` here and `0` on a CUDA machine.
2. **Allowed classes**: COCO classes `person` and `sports ball` only; no re-labelling of all persons to `player`.
3. **Sample video**: 30 MB official SoccerTrack v2 demo clip from GitHub Pages, avoiding unapproved large dataset downloads.
4. **Evaluation**: No fake metrics. Precision/Recall/mAP deferred until a labelled YOLO-format dataset is prepared.
5. **Dataset split policy**: group by source prefix to avoid putting consecutive frames of one clip across train/test (implemented in `scripts/prepare_dataset.py`).

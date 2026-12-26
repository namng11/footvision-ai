# FootVision AI

**Football Player Movement Analytics** · Offline computer vision for panoramic football footage.

At 4096 × 1080, resizing the whole pitch to a 640-pixel detector input can shrink distant players to a handful of pixels. FootVision compares full-frame inference with overlapping tiles, tracks players across frames and lets users inspect observation gaps in Streamlit.

**Measured highlights:** sliced YOLO11n fine-tuning reached **0.897716 confidence-filtered test AP50**. A camera-specific pitch mask reduced tracking false positives by **45.90% on a validation clip**. The dashboard uses image pixels because independent calibration checks failed.

## Try the dashboard

Python 3.11, from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. **Model Evaluation** and **About & Limitations** work from the checked-in aggregate results. For movement views, open a Phase 3 CSV and enter its source dimensions and FPS, or stage the private demo below. Custom uploads use a blank canvas. No GPU, weights or Colab session is required for viewing.

### Private precomputed demo

The repository excludes match footage, screenshots containing footage, tracking files and weights. With authorized artifacts, organize a local `FootVisionAI/` folder:

```text
datasets/mot/clips/118575.mp4
experiments/phase3_refinement/validation_tracking_demo.mp4
experiments/phase4/{analytics_summary.json,observations.csv,track_statistics.csv,team_statistics.csv,*.png}
```

```bash
# If no H.264-capable FFmpeg is on PATH:
python -m pip install imageio-ffmpeg
python -m tools.prepare_demo --root ./FootVisionAI
python -m streamlit run app.py
```

The helper copies plots and statistics to ignored `outputs/demo/`, extracts frame 1500 and converts the annotated clip to H.264 if needed. Alternatively set `FOOTVISION_DEMO_DIR` to an already staged folder. The 4-second excerpt covers the first 100 of 250 analyzed frames. Filters update observations, statistics and plots; the video stays fixed. Download filtered track statistics from Tracking or Movement Analytics.

## Pipeline

```mermaid
flowchart LR
    A[Panorama] --> B[Overlapping tiles]
    B --> C[YOLO11n]
    C --> D[Restore boxes + global NMS]
    D --> E[Optional foot-point ROI]
    E --> F[ByteTrack]
    F --> G[Team votes + tracking CSV]
    G --> H[Pixel paths and heatmaps]
    H --> I[Streamlit]
```

Python, PyTorch, Ultralytics, OpenCV, scikit-learn, NumPy, pandas, Matplotlib, motmetrics, Streamlit and pytest. One tracker updates per frame, including empty frames. Grass-masked torso colours feed two-cluster KMeans on track prototypes. Temporal voting can abstain. The dashboard shows all tracks, team groups and individual temporary IDs.

## Experiments

Project-specific match-disjoint split of [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2): 117093 train (300 frames), 118575 validation (100), 118578 test (100). Fine-tuning ran 6 of 20 configured epochs; best checkpoint at epoch 1. Tiles: 1024 × 1080, 20% horizontal overlap, global NMS IoU 0.45.

| Experiment | Validation AP50 | Test AP50 | Test recall |
|---|---:|---:|---:|
| E01 pretrained full frame 640 | 0.009341 | 0.028650 | 0.031818 |
| E02 pretrained full frame 1280 | 0.370800 | 0.401478 | 0.465455 |
| E03 pretrained sliced 640 | 0.670076 | 0.722032 | 0.810000 |
| E04 fine-tuned sliced 640 | **0.819002** | **0.897716** | **0.926818** |

AP uses predictions filtered at confidence **0.25**, so it differs from unrestricted COCO AP. E04 was selected on validation. A separate validation sweep chose 0.50 for standalone detection (F1 0.804884). Tracking retains candidates down to 0.10 for association.

### Original tracking and subsequent ROI ablation

Two contiguous 10-second clips at 25 FPS, 5,500 GT boxes each. Matching IoU ≥ 0.50. MOTP is mean `1 − IoU` (lower is better).

| Protocol | IDF1 | MOTA | MOTP | FP | FN | ID switches |
|---|---:|---:|---:|---:|---:|---:|
| Original validation [1500,1750) | 0.7259 | 0.6753 | 0.2467 | 536 | 1221 | 29 |
| Original held-out test [3000,3250) | 0.5884 | 0.4795 | 0.2312 | 2138 | 670 | 55 |
| Post-benchmark validation R0 | 0.7259 | 0.6753 | 0.2467 | 536 | 1221 | 29 |
| Post-benchmark validation R1 + ROI | 0.7437 | 0.7200 | 0.2467 | 290 | 1221 | 29 |

R0/R1 reuse one validation detection cache and identical tracker settings. The 34-vertex polygon with 12 px tolerance applies only to 118575. No test gain is claimed. [Detailed results](docs/RESULTS.md) · [Protocol](docs/EXPERIMENTS.md) · [Report snapshot](configs/benchmarks.json).

## Process your own video

Install the full stack and supply a compatible, trusted single-class `player` checkpoint at `models/best.pt`. The training notebook uses authorized data and a separate Colab environment. Default tracking has no ROI.

```bash
python -m pip install -r requirements.txt
python main_phase3.py --video match.mp4 --max-frames 250 --csv outputs/my_tracks.csv --output outputs/my_demo.mp4
python main_phase4.py --csv outputs/my_tracks.csv --video match.mp4 --frame 0 --out outputs/my_analysis
python -m streamlit run app.py
python -m pytest tests -q
```

Open `outputs/my_tracks.csv` in the dashboard. The CLI exports original-frame overlays separately. Use bounded clips: detection caches grow with clip length. Set `FOOTVISION_DRIVE_ROOT` for Drive-based workflows. No API token is required for local viewing.

## Interpretation and next steps

The validation demo contains 4,569 observations and 38 temporary IDs. Fragmentation and switches prevent interpreting ID counts as player counts. Team labels lack ground-truth evaluation. Heatmaps show observed sample density; pixel paths omit gaps and reflect perspective and detection jitter. The normalized minimap represents image coordinates. Four independent landmarks gave 2.12 m mean and 3.91 m maximum error against a 2 m maximum threshold. Metric output remains disabled.

Future work: evaluate more matches and camera geometries, collect team annotations and validate spatial mappings independently before considering physical measurements.

## Repository and attribution

`app.py` dashboard · `main*.py` CLI entrypoints · `src/` reusable pipeline · `configs/` settings and aggregate metrics · `notebooks/` Colab experiments · `tools/` local utilities · `tests/` regression tests · `docs/` [portfolio](docs/PORTFOLIO.md) and [release checklist](docs/RELEASE.md).

Dataset: Scott et al., [SoccerTrack v2](https://arxiv.org/abs/2508.01802), CC BY 4.0 per the dataset card, gated access. Experiments use the MOT subset with slicing and derived tracking overlays. Model: [Ultralytics YOLO11](https://www.ultralytics.com/license), AGPL-3.0 or applicable commercial terms. Repository licensing and media clearance remain pending. No public distribution of weights or demo media is included.

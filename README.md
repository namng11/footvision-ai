# FootVision AI

Offline computer vision for panoramic football video: small-player detection, multi-object tracking, team colour clustering and an image-space analytics dashboard. Built as an AI Engineer portfolio project, with every reported metric measured on [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) data.

**License:** source code and the included fine-tuned `models/best.pt` are released under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). See [attribution and third-party notices](THIRD_PARTY_NOTICES.md).

## Problem

At 4096 × 1080, resizing a full panorama to a 640-pixel YOLO input shrinks distant players to a few pixels. FootVision evaluates overlapping sliced inference and fine-tuning, connects detections through ByteTrack, filters camera-specific clutter with a manual pitch polygon and lets users inspect temporary identities and observation gaps in Streamlit.

**Verified highlights**

- Fine-tuned sliced YOLO11n raised **confidence-filtered test AP50 from 0.028650 to 0.897716** (E01 → E04, match-disjoint split).
- A manual 34-vertex pitch ROI reduced validation tracking false positives by **45.90%** with unchanged recall on the post-benchmark validation clip.
- Replaying cached detections on the 120-second development clip improved **IDF1 0.3593 → 0.4178**, **HOTA 0.3592 → 0.3948**, **MOTA 0.7100 → 0.7786**, **ID switches 373 → 290**, **false positives 8,639 → 4,084** and **temporary IDs 354 → 241**.
- Independent camera calibration checks failed (2–3.91 m error against a 2 m limit), so all analytics stay in image pixels. No metric distance or speed is reported.

## Architecture

```mermaid
flowchart LR
    A[4096x1080 panorama] --> B[Overlapping tiles 1024x1080]
    B --> C[YOLO11n imgsz=640]
    C --> D[Restore boxes + global NMS 0.45]
    D --> E[Optional foot-point pitch ROI]
    E --> F[ByteTrack]
    F --> G[Torso colour team voting + tracking CSV]
    G --> H[Image-space paths, density and gap analytics]
    H --> I[Local Streamlit dashboard]
```

## Technology stack

Python 3.11, PyTorch, Ultralytics YOLO11n 8.4.255, ByteTrack, OpenCV, NumPy, pandas, scikit-learn, Matplotlib, Streamlit, motmetrics 1.4.0, TrackEval 1.3.0, pytest and YAML/JSON. Training and inference experiments ran on Colab T4; evaluation, tracking replays and dashboard run on CPU.

## Dataset and preprocessing

- **Source:** SoccerTrack v2 MOT subset, gated on Hugging Face, dataset license CC BY 4.0 (toolkit code MIT). See [dataset notes](docs/DATASET.md).
- **Project split by match:** 117093 train (300 sampled frames), 118575 validation (100), 118578 test (100). Frames are uniformly sampled; match identities never mix.
- **Slicing:** 1024 × 1080 tiles with 20% horizontal overlap (start x = 0, 819, 1638, 2457, 3072), input size 640. Boxes are clipped and converted to tile-local YOLO coordinates; empty tiles are dropped.
- **Inference merging:** crop-relative boxes are restored to full-frame coordinates, clipped to 4096 × 1080, filtered at confidence 0.10 for tracking, then class-agnostic greedy global NMS at IoU 0.45 is applied.
- **MOT labels** are zero-based MOTChallenge text files aligned with the paired ~4-minute clips.

## Detection: sliced inference and YOLO11n fine-tuning

Fine-tuning started from COCO YOLO11n, configured for 20 epochs and stopped early after **6 actual epochs** (best checkpoint at epoch 1). Test AP uses predictions filtered at confidence 0.25, so it is **confidence-filtered AP**, not unrestricted COCO AP.

| Experiment | Validation AP50 | Test AP50 | Test recall |
|---|---:|---:|---:|
| E01 pretrained, full frame 640 | 0.009341 | 0.028650 | 0.031818 |
| E02 pretrained, full frame 1280 | 0.370800 | 0.401478 | 0.465455 |
| E03 pretrained, sliced 640 | 0.670076 | 0.722032 | 0.810000 |
| E04 fine-tuned, sliced 640 | **0.819002** | **0.897716** | **0.926818** |

E04 was selected on validation. A separate validation confidence sweep selected 0.50 for standalone detection (F1 0.804884, precision 0.890789, recall 0.734091); tracking deliberately keeps detections down to 0.10 for ByteTrack association. See [experiments](docs/EXPERIMENTS.md) and [results](docs/RESULTS.md).

## Multi-object tracking and team classification

- **Tracker:** Ultralytics ByteTrack wrapper with one persistent tracker per clip. A_recommended: `track_high_thresh=0.50`, `track_low_thresh=0.10`, `new_track_thresh=0.55`, `track_buffer=30`, `match_thresh=0.80`, score fusion enabled. Low-score detections can only recover unmatched active tracks; lost tracks require high-score detections.
- **ROI filtering:** optional camera-specific polygon applied to detection bottom-centres with 12 px tolerance before tracking. Scoped strictly to `118575.mp4` at 4096 × 1080.
- **Team classification:** grass-masked LAB torso features, single two-cluster KMeans on reliable track prototypes, then temporal voting with an explicit `unknown` label. It runs after association and cannot steer identities. MOT labels contain no team GT, so team output is qualitative only.
- **Evaluation:** motmetrics matching at IoU ≥ 0.50 with carry-over identity assignment; TrackEval HOTA/DetA/AssA over thresholds 0.05–0.95.

Original two-clip benchmarks at 25 FPS (5,500 GT boxes each):

| Protocol | IDF1 | MOTA | FP | FN | ID switches |
|---|---:|---:|---:|---:|---:|
| Validation 118575 [1500,1750) | 0.7259 | 0.6753 | 536 | 1221 | 29 |
| Held-out test 118578 [3000,3250) | 0.5884 | 0.4795 | 2138 | 670 | 55 |
| Post-benchmark validation with ROI | 0.7437 | 0.7200 | 290 | 1221 | 29 |

## Tracking error analysis and optimization

**Phase 6.1 — 120-second development evaluation (118575, frames [1500,4500)).** The baseline A reached IDF1 0.359318, IDSW 373, FP 8,639, FN 10,125. A privileged oracle diagnostic that feeds ground-truth-like boxes into the same tracker reached IDF1 0.9347 with 18 switches; this bounds what that tracker can do with clean inputs and is **not a deployable score**. Error analysis found persistent fixed false tracks, small-player misses (height < 40 px recall 71.99% after tracking vs 85.55% after ROI) and switches after gaps that often contained valid detections.

**Phase 6.2 — fixed-cache detector attribution and 30 ByteTrack replays.**

| Stage | Precision | Recall | F1 |
|---|---:|---:|---:|
| Detector before ROI | 0.3212 | 0.9299 | 0.4775 |
| Detector after ROI | 0.5000 | 0.9297 | 0.6502 |
| Active ByteTrack A | 0.8661 | 0.8466 | 0.8562 |

30 controlled configurations varied buffer (30/60/90/120), high threshold (.30/.40/.50), birth threshold (.45/.55/.65), match cost threshold (.70/.80/.90) and score fusion, plus midpoint trials and combinations. The opt-in `configs/phase6_optimized.yaml` uses **M90+N60**: `new_track_thresh=0.60` and `match_thresh=0.90`, keeping all other settings frozen.

| 120-second development metric | Baseline A | M90+N60 |
|---|---:|---:|
| IDF1 | 0.3593 | **0.4178** |
| HOTA | 0.3592 | **0.3948** |
| AssA | 0.2217 | 0.2528 |
| MOTA | 0.7100 | 0.7786 |
| ID switches | 373 | **290** |
| MOT fragmentations | 998 | 976 |
| False positives | 8,639 | **4,084** |
| False negatives | 10,125 | 10,240 |
| Precision / Recall | 0.8661 / 0.8466 | 0.9318 / 0.8448 |
| Temporary IDs | 354 | 241 |

IDF1 and HOTA improved in all four 30-second windows, while fragmentation only fell 2.20% overall. These are development-clip results from cached detections, not independent generalization evidence. The optimized configuration is **not applied to the default 120-second demo or dashboard**; those still use baseline A. A recall-oriented alternative (`H40+F0+N65`, IDF1 0.4273, HOTA 0.4008) increased fragmentation to 1,063. See [error analysis](docs/TRACKING_ERROR_ANALYSIS.md) and [optimization report](docs/TRACKING_OPTIMIZATION.md).

## Image-space analytics and dashboard

Phase 4 computes per-observation gaps and coverage, team track-statistics, observed sample density heatmaps and pixel trajectories. It sums only adjacent-frame steps with plausible timestamp increments and split runs on gaps; no interpolation or physical interpretation is applied. Metric pitch mapping is disabled (`calibration_valid=false`, `coordinate_mode=image_space`, null pitch coordinates) because independent field-mark checks exceeded the error threshold.

The **Streamlit** dashboard in `app.py` contains **Overview**, **Tracking**, **Movement Analytics**, **Model Evaluation** and **About & Limitations** tabs. **Model Evaluation** and **About & Limitations** work from the committed aggregate snapshot `configs/benchmarks.json`. Footage-dependent views require user-supplied tracking CSV and video (or the private precomputed demo if staged locally). Custom uploads use a blank canvas; no cloud service, database or API token is required.

## Installation and quick start

Python 3.11, from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# Dashboard only (viewing aggregate results, or processing your own CSV/video)
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py

# Full pipeline and tests
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Open `http://127.0.0.1:8501`. A fresh clone includes the fine-tuned `models/best.pt` weights and aggregate evaluation results, but no dataset, videos or precomputed demo artifacts; the dashboard shows evaluation data and guides you to supply inputs for movement views.

## Dataset and model setup

1. **Dataset (authorized use):** request access to [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) and download the MOT subset needed for your experiments. Place selected clips and labels in `datasets/mot/` (or in your private FootVisionAI Drive root and set `FOOTVISION_DRIVE_ROOT`). Never commit dataset files.
2. **Model weights:** the repository includes the verified fine-tuned E04 single-class `player` checkpoint at `models/best.pt` (SHA-256 `e20e364ed24e4d744a282c5c373884aa2630ed84bd5131c47eb3e82ffa6653a1`) under AGPL-3.0. You may replace it with another compatible trusted checkpoint. `notebooks/phase2_finetune_yolo11n.ipynb` documents Colab fine-tuning; `notebooks/phase6_detection_cache.ipynb` documents fixed-cache generation.
3. **Run tracking on your own clip** (default Phase 3 config has no ROI):

```bash
python main_phase3.py --video match.mp4 --max-frames 250 --csv outputs/my_tracks.csv --output outputs/my_demo.mp4
python main_phase4.py --csv outputs/my_tracks.csv --video match.mp4 --frame 0 --out outputs/my_analysis
python -m streamlit run app.py
```

4. **Optional validation ROI:** `python main_phase3.py --config configs/phase3_refinement.yaml --video <path-to-118575.mp4>`. The ROI only applies to that clip and resolution.
5. **Opt-in optimized tracker:** `configs/phase6_optimized.yaml` is provided for reproducible replay and future evaluation; it is not wired into the default dashboard or demo.

Dataset files, derived caches, outputs, CSVs, videos, images and extra checkpoints are ignored by Git. Only source, configuration, documentation, aggregate benchmark results and the fine-tuned `models/best.pt` are tracked. See [`.gitignore`](.gitignore) and the [release checklist](docs/RELEASE.md).

## Known limitations

- Only one training match, one validation match and one previously inspected test match; limited generalization and no team ground truth.
- Offline CPU processing, not real-time; reported FPS numbers are indicative, not synchronized latency claims.
- Identity continuity remains imperfect after optimization (IDF1 0.4178, 290 switches, 976 fragmentations on the 120-second development clip). Temporary ID counts are not player counts.
- Small and distant players, same-kit ambiguity, occlusion and stationary clutter remain difficult.
- Camera calibration failed independent checks, so no distance, speed or metric pitch claims are supported.
- Confidence-filtered AP differs from standard COCO AP; tracking parameters were tuned only on development match 118575.

## Future improvements

- Evaluate BoT-SORT motion-only and appearance/Re-ID on the same cached detections, monitoring cross-player transfers, FP/FN and fragmentation.
- Revisit small-player detection and localization only if residual misses remain detector-limited.
- Validate on genuinely independent matches and additional camera geometries before changing defaults.
- Collect team annotations and independent pitch calibration data before enabling physical metrics.

## Repository, attribution and license

`app.py` dashboard · `main*.py` CLI entrypoints · `src/` reusable pipeline · `configs/` settings and aggregate benchmarks · `notebooks/` Colab experiments · `tools/` local utilities · `tests/` regression tests · `docs/` [portfolio](docs/PORTFOLIO.md), [results](docs/RESULTS.md), [experiments](docs/EXPERIMENTS.md) and [release checklist](docs/RELEASE.md) · [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

- **Project license:** Copyright (C) 2026 FootVision AI contributors. Source code and the fine-tuned model checkpoint `models/best.pt` are licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). The complete corresponding source for this public repository is available at `https://github.com/namng11/footvision-ai`. If you modify and make this software available over a network, AGPL-3.0 section 13 requires offering users the corresponding source of your modified version.
- **Ultralytics YOLO11:** this project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (package `ultralytics==8.4.255`), licensed under [AGPL-3.0](https://www.ultralytics.com/legal/agpl-3-0-software-license). Per [Ultralytics licensing](https://www.ultralytics.com/license) and [AGPL guidance](https://docs.ultralytics.com/help/contributing/#open-sourcing-your-yolo-project-under-agpl-30), trained/fine-tuned YOLO models fall under AGPL-3.0 and compliance includes publicly releasing the complete corresponding source, including fine-tuned model weights where applicable. Our fine-tuned `models/best.pt` is therefore included under AGPL-3.0. Ultralytics offers a commercial Enterprise License for closed-source or non-AGPL use.
- **Dataset:** Scott et al., *SoccerTrack v2* ([arXiv:2508.01802](https://arxiv.org/abs/2508.01802)), dataset licensed **CC BY 4.0** via gated Hugging Face access; upstream toolkit code is MIT. The fine-tuned weights were trained on the SoccerTrack v2 MOT subset (matches 117093/118575/118578) with slicing, conversion to a single `player` class and fine-tuning from Ultralytics YOLO11n; attribution and change descriptions are preserved here. Dataset videos, annotations, derived CSVs and rendered media are not redistributed because of size, gated access and third-party media considerations; request access from the official source.
- **Other dependencies:** PyTorch, torchvision, OpenCV, NumPy, pandas, scikit-learn, Matplotlib, Streamlit, motmetrics, TrackEval, lap, PyYAML and pytest retain their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/RELEASE.md](docs/RELEASE.md) for the reviewed inventory.

# FootVision AI

Football Player Tracking and Performance Analytics Using Computer Vision.

Phase 1 scope: environment verification, dataset research, sample video, YOLO11n pretrained detection baseline, annotated video + CSV output, tests and documentation.

## Technology Stack

Python 3.11, PyTorch, Ultralytics YOLO11n, OpenCV, NumPy, PyYAML, pytest.

## Installation

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verified versions on this machine: Python 3.11.9, PyTorch 2.16.0+cpu, OpenCV 5.1.0, Ultralytics 8.4.255, NumPy 2.4.6, pandas 3.1.2, matplotlib 3.11.2, PyYAML 6.0.5, pytest 9.2.0.

No NVIDIA GPU is present on this machine (`nvidia-smi` unavailable, only Intel Iris Xe Graphics reported), so PyTorch CPU wheel was installed from the official PyTorch CPU index:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

On a CUDA-enabled machine, install the matching CUDA wheel from https://pytorch.org/get-started/locally/ first. `device: auto` resolves to `0` when CUDA is available.

## Dataset Source

Primary dataset: **SoccerTrack v2** (CC BY 4.0) — https://huggingface.co/datasets/atomscott/soccertrack-v2 (gated; requires Hugging Face login and accepting dataset conditions). See `docs/DATASET.md` for verified annotations, sizes, partial download commands and alternatives.

Sample video for Phase 1: official SoccerTrack v2 demo clip (`assets/demo-gsr_and_bas.mp4`) saved at `data/samples/match.mp4`.

## Running Baseline

```powershell
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe main.py --video data/samples/match.mp4
.\.venv\Scripts\python.exe main.py --video data/samples/match.mp4 --weights yolo11n.pt --device auto --imgsz 640 --conf 0.25
.\.venv\Scripts\python.exe pytest tests/
```

Outputs:
- `outputs/baseline_detection.mp4`
- `outputs/baseline_detections.csv`
- `outputs/environment_report.json`

## Current Limitations

- COCO-pretrained `yolo11n.pt` detects generic `person` and `sports ball`, not `player`, `goalkeeper`, `referee`.
- No ground-truth detection dataset downloaded yet (gated SoccerTrack v2), so no Precision/Recall/mAP baseline is reported.
- COCO-pretrained YOLO11n at `imgsz=640` on 4096x1080 panoramic footage averages 1.15 detections/frame (6.53 FPS on CPU, 750 frames); most distant players and the ball are missed. See `docs/RESULTS.md`.
- Sample clip includes an overlaid visualization from the official demo; clean match footage is needed for final benchmarks.
- No tracking, team classification, calibration or analytics implemented in Phase 1.

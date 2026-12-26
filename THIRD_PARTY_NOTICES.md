# Third-party notices and attribution

FootVision AI is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE](LICENSE). This file records attribution for datasets, models and dependencies used by the project. It does not replace the license texts of those components.

## Ultralytics YOLO

- Project: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (`ultralytics==8.4.255`)
- License: [AGPL-3.0](https://www.ultralytics.com/legal/agpl-3-0-software-license), with an [Enterprise License](https://www.ultralytics.com/license) available for closed-source or non-AGPL use.
- Official guidance reviewed: [Ultralytics licensing FAQ](https://www.ultralytics.com/license) and [Open-Sourcing Your YOLO Project Under AGPL-3.0](https://docs.ultralytics.com/help/contributing/#open-sourcing-your-yolo-project-under-agpl-30).
- Per Ultralytics, trained and fine-tuned YOLO models are covered by AGPL-3.0 by default, and AGPL-3.0 compliance requires publicly releasing the complete corresponding source of the larger work, including fine-tuned model weights where applicable.
- FootVision AI uses the unmodified Ultralytics Python package and distributes its own fine-tuned, single-class `player` checkpoint at `models/best.pt` (SHA-256 `e20e364ed24e4d744a282c5c373884aa2630ed84bd5131c47eb3e82ffa6653a1`) under AGPL-3.0. The checkpoint was fine-tuned from COCO-pretrained `yolo11n.pt` on SoccerTrack v2 MOT frames using `notebooks/phase2_finetune_yolo11n.ipynb`.
- No Ultralytics source code was copied into this repository; the dependency is installed from PyPI as declared in `requirements.txt`.

## SoccerTrack v2 dataset

- Dataset: Scott, Atom; Uchida, Ikuma; Kuroda, Kento; Kim, Yufi; Fujii, Keisuke. *SoccerTrack v2: A Full-Pitch Multi-Object Tracking Dataset for Football Match Analysis*. [arXiv:2508.01802](https://arxiv.org/abs/2508.01802).
- Distribution: [Hugging Face](https://huggingface.co/datasets/atomscott/soccertrack-v2), [upstream repository](https://github.com/AtomScott/SoccerTrack-v2), and Google Drive mirror.
- License: dataset videos and annotations **CC BY 4.0** ([license text](https://creativecommons.org/licenses/by/4.0/)); upstream toolkit source code **MIT**. Gated access must be obtained from the official source.
- Changes and use: FootVision AI sampled MOT frames from matches 117093/118575/118578, converted annotations to a single `player` class for training, applied camera-specific ROI filtering and generated derived tracking/evaluation outputs. The project cites the dataset and describes these changes in `README.md` and `docs/`.
- No dataset videos, MOT annotation files, calibration files, derived tracking CSVs, rendered overlays, screenshots or demo media are redistributed in this repository. The included model weights were trained on data under CC BY 4.0, which permits adaptation and sharing with attribution; no dataset files are included.

## Python and tracking dependencies

The repository imports unmodified third-party packages from `requirements.txt` and `requirements-dashboard.txt`. They are not vendored as source except where noted. Consult each installed distribution for complete notices and transitive licenses.

| Component | License (reviewed package metadata/docs) | Project |
|---|---|---|
| PyTorch | BSD-style (BSD-3-Clause) | https://github.com/pytorch/pytorch |
| torchvision | BSD-3-Clause | https://github.com/pytorch/vision |
| Ultralytics (including YOLO and ByteTrack wrapper) | AGPL-3.0 or commercial | https://github.com/ultralytics/ultralytics |
| OpenCV (`opencv-python`) | Apache-2.0 | https://github.com/opencv/opencv-python |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| pandas | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| scikit-learn | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn |
| Matplotlib | PSF-based Matplotlib License (bundles additional third-party components) | https://github.com/matplotlib/matplotlib |
| Streamlit | Apache-2.0 | https://github.com/streamlit/streamlit |
| motmetrics | MIT | https://github.com/cheind/py-motmetrics |
| TrackEval | MIT | https://github.com/JonathonLuiten/TrackEval |
| lap | BSD-2-Clause | https://github.com/gatagat/lap |
| PyYAML | MIT | https://github.com/yaml/pyyaml |
| pytest | MIT | https://github.com/pytest-dev/pytest |

Optional `imageio-ffmpeg` wrapper is BSD-2-Clause; FFmpeg binaries and H.264 encoders have separate build-specific terms and are not redistributed. This inventory is not a transitive dependency legal audit.

## Source availability

The corresponding source for this project is available at:

https://github.com/namng11/footvision-ai

If you modify FootVision AI and make it available to users over a network, AGPL-3.0 section 13 requires offering those users the corresponding source of your modified version.

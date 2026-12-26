# Local release checklist

## Verified locally

- [x] Review source, configuration, notebook outputs, local text artifacts and reachable Git blobs for credential patterns and machine identifiers. No credential match detected in this scan. Pattern matching cannot guarantee absence.
- [x] Keep `.env*`, Streamlit secrets, caches, datasets, calibration files, videos, CSVs, extra checkpoints and runtime outputs ignored. Only `models/best.pt` (fine-tuned E04 weights, SHA-256 `e20e364ed24e4d744a282c5c373884aa2630ed84bd5131c47eb3e82ffa6653a1`) is explicitly tracked under AGPL-3.0. The manual polygon is configuration; `configs/benchmarks.json` contains aggregate results only.
- [x] Verify the four AP50 values against `phase2_evaluation.json`; read the full validation sweep from `phase2_calibration.json`. Keep original tracking and post-benchmark validation separate.
- [x] Stage the local demo, run all tests and check Chrome playback, navigation, filters, charts, images, CSV import and download. Screenshots stay in ignored `outputs/dashboard/`.
- [x] Check dependency resolution and CLI help. No fresh training, inference, full benchmark or calibration run is part of release verification.

## Rights and dependency review

- [SoccerTrack v2 card](https://huggingface.co/datasets/atomscott/soccertrack-v2), [upstream repository](https://github.com/AtomScott/SoccerTrack-v2) and `LICENSE-DATA`: dataset CC BY 4.0 explicitly permits sharing and adaptation with attribution and no additional restrictions; toolkit code is MIT. Gated access is respected and no dataset videos, annotations, calibration files, derived CSVs, images or rendered media are tracked. Attribution and changes are documented in `README.md` and `THIRD_PARTY_NOTICES.md`.
- [Ultralytics licensing](https://www.ultralytics.com/license), [AGPL-3.0 terms](https://www.ultralytics.com/legal/agpl-3-0-software-license) and [official open-sourcing guidance](https://docs.ultralytics.com/help/contributing/#open-sourcing-your-yolo-project-under-agpl-30): installed `ultralytics==8.4.255` declares AGPL-3.0. Ultralytics states that code, training pipelines and trained/fine-tuned models are covered by AGPL-3.0 by default; compliance requires publishing the complete corresponding source of the derivative work, including fine-tuned model weights where applicable. The owner confirmed **AGPL-3.0** for FootVision AI on 2026-12-26. `LICENSE` contains the full AGPL-3.0 text, and the fine-tuned `models/best.pt` is included under AGPL-3.0 with attribution. No Enterprise License was obtained; all distributed code and weights are therefore AGPL-3.0.
- Direct package metadata reviewed locally: Ultralytics is AGPL-3.0; Streamlit and OpenCV Python report Apache-2.0; torchvision, pandas, scikit-learn and lap use BSD-family terms; PyYAML, pytest, motmetrics and TrackEval use MIT; PyTorch, NumPy and Matplotlib have BSD/PSF-based or bundled notices. Optional imageio-ffmpeg wrapper is BSD-2-Clause. FFmpeg binaries, H.264 encoders, datasets and demo media are not redistributed. See `THIRD_PARTY_NOTICES.md`. This inventory is not transitive dependency clearance.

## Owner approval before publication

- [x] Confirm repository license, contributor ownership, model terms, attribution, media rights and any required third-party notices. Owner selected AGPL-3.0 on 2026-12-26; full `LICENSE` and `THIRD_PARTY_NOTICES.md` added. Dataset media remains excluded; fine-tuned weights are included under AGPL-3.0 consistent with Ultralytics guidance and CC BY 4.0 attribution.
- [x] Inspect Git author metadata, older workstation paths, the manual ROI, links and notebook metadata. Historical paths remain in earlier commits. No history rewrite performed.
- [x] Recheck `git status --short`, `git ls-files`, `git diff --check` and run a dedicated secret scanner on the final history. Gitleaks 8.30.1 scanned Git history and found no leaks; final release commits are rechecked before push. No credentials found to rotate.
- [x] Run `python -m pytest tests -q` and the README setup on the target machine. Verify that an artifact-free checkout shows setup guidance and evaluation. Check the exact files proposed for distribution.
- [x] Confirm visibility, repository description and CV claims. Owner authorized GitHub publication under AGPL-3.0; `main` is published publicly at `https://github.com/namng11/footvision-ai` with no tag or GitHub release created.

## Release V1 status

- Repository `https://github.com/namng11/footvision-ai` is public under AGPL-3.0. The default branch `main` contains the full Phase 1–6.2 source, configuration, documentation, aggregate benchmarks, `LICENSE`, third-party notices and fine-tuned `models/best.pt`.
- `.env*`, Streamlit secrets, datasets, calibration files, videos, images, CSVs, detection caches, experiments, reports, extra checkpoints and notebook outputs are absent from the tracked tree. Notebooks contain zero saved cell outputs.
- No remaining public-release blocker for the tracked contents. Dataset files and demo media remain excluded because of gated access, size, ethics/likeness review and third-party media considerations; users obtain datasets from SoccerTrack v2 under CC BY 4.0. Commercial or closed-source use requires an Ultralytics Enterprise License.

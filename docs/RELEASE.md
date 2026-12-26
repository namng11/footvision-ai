# Local release checklist

## Verified locally

- [x] Review source, configuration, notebook outputs, local text artifacts and reachable Git blobs for credential patterns and machine identifiers. No credential match detected in this scan. Pattern matching cannot guarantee absence.
- [x] Keep `.env*`, Streamlit secrets, caches, datasets, calibration files, videos, CSVs, models and runtime outputs ignored. The manual polygon is configuration; `configs/benchmarks.json` contains aggregate results only.
- [x] Verify the four AP50 values against `phase2_evaluation.json`; read the full validation sweep from `phase2_calibration.json`. Keep original tracking and post-benchmark validation separate.
- [x] Stage the local demo, run all tests and check Chrome playback, navigation, filters, charts, images, CSV import and download. Screenshots stay in ignored `outputs/dashboard/`.
- [x] Check dependency resolution and CLI help. No fresh training, inference, full benchmark or calibration run is part of release verification.

## Rights and dependency review

- [SoccerTrack v2 card](https://huggingface.co/datasets/atomscott/soccertrack-v2) and [upstream repository](https://github.com/AtomScott/SoccerTrack-v2): data listed as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), toolkit code MIT. Respect gated access, original notices, credit, source links and change descriptions. Check privacy, likeness and any separate terms for challenge clips. Keep clips, derived CSVs, images and video private pending review.
- [Ultralytics licensing](https://www.ultralytics.com/license): installed package declares AGPL-3.0. Review pretrained and fine-tuned model terms separately; do not assume unrestricted weight redistribution. Recommend considering AGPL-3.0 for a compatible open-source release after owner review, or obtain appropriate commercial permission. No project license has been selected.
- Direct package metadata reviewed locally: Streamlit and OpenCV Python report Apache-2.0; torchvision, pandas, scikit-learn and lap use BSD-family terms; PyYAML, pytest and motmetrics use MIT. PyTorch, NumPy and Matplotlib have bundled or additional notices. Optional imageio-ffmpeg wrapper is BSD-2-Clause. FFmpeg binaries and H.264 encoders have separate build-specific terms. No binary redistribution is planned. This inventory is not transitive dependency clearance.

## Owner approval before publication

- [ ] Confirm repository license, contributor ownership, model terms, attribution, media rights and any required third-party notices. Keep private assets out unless cleared.
- [ ] Inspect Git author metadata, older workstation paths, the manual ROI, links and notebook metadata. Historical paths remain in earlier commits. No history rewrite performed.
- [x] Recheck `git status --short`, `git ls-files`, `git diff --check` and run a dedicated secret scanner on the final history. Gitleaks 8.30.1 scanned Git history and found no leaks; later release commits are rechecked before push. No credentials found to rotate.
- [x] Run `python -m pytest tests -q` and the README setup on the target machine. Verify that an artifact-free checkout shows setup guidance and evaluation. Check the exact files proposed for distribution.
- [ ] Confirm visibility, repository description and CV claims. Authorize GitHub creation, push and any later tag separately. No automatic publishing.

## Release V1 status

- Repository `https://github.com/namng11/footvision-ai` is empty until licensing review finishes. Keep it **Private** until the owner confirms license terms; no public visibility change, tag or release was made.
- Source, configuration and aggregate results only are tracked. `.env*`, Streamlit secrets, datasets, calibration files, videos, images, CSVs, models, caches, experiments, reports and notebook outputs are absent from the tracked tree. Git history contains only text/config/notebook files with zero saved notebook outputs.
- Remaining public-release blockers: no project license selected; Ultralytics YOLO code and trained models are AGPL-3.0 or commercial; dataset-derived media/weights are excluded. Keep the repository private until the owner confirms licensing and third-party notices.

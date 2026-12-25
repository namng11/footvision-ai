# Dataset Research — Phase 1

Research date: 2026-12-25. All facts below are taken from official project pages / repositories / Hugging Face dataset card.

## Two distinct data needs

| Purpose | Requirement | Status |
| --- | --- | --- |
| Detection dataset (Phase 2 fine-tuning) | Image + bounding box annotations (player/gk/referee/ball) | Not downloaded yet; SoccerTrack v2 MOT subset identified as primary source (requires HF login + accept gated access) |
| Full-pitch demo video (Phase 1–4) | Fixed panoramic/tactical camera, full pitch, 30–120 s clip | Official SoccerTrack v2 demo clip downloaded to `data/samples/match.mp4` |

## Primary candidate: SoccerTrack v2

- Website: https://atomscott.github.io/SoccerTrack-v2/
- Hugging Face: https://huggingface.co/datasets/atomscott/soccertrack-v2 (gated: login + accept conditions required)
- GitHub: https://github.com/AtomScott/SoccerTrack-v2
- Google Drive mirror: https://drive.google.com/drive/folders/1N2Qx2qkFgRtpbHitl2Vh6sLVYGgqkWwn?usp=sharing
- License: **CC BY 4.0** for videos/annotations, **MIT** for repository code (source: website + `LICENSE-DATA`).
- Size: **~145 GB total** on Hugging Face (release v1.2). 10 university-level amateur matches (~934 min), 20 panoramic half-match 4K MP4 videos (~3.3–6.9 GB each).
- Camera viewpoint: fixed full-pitch panoramic BePro systems (Cerberus for 2 matches, 3-camera panoramic for 8 matches); no broadcast zoom/cut within a half.
- Resolution: 4K panoramic MP4. `mot/clips/` are paired ~4-minute clips (~270–604 MB each).

### Annotations (verified from official dataset card / website)

| Annotation | Folder | Content |
| --- | --- | --- |
| GSR (Game State Reconstruction) | `gsr/` | Per-frame 2D pitch coordinates in meters on 105 m x 68 m pitch (origin at centre circle), persistent track IDs, jersey numbers, roles (`player`, `goalkeeper`, `referee`, `other`), team side (`left`/`right`/`null`). One JSON per half; ~2.7–2.9 GB per half. |
| MOT bounding boxes | `mot/<match_id>.txt` | Curated bounding-box subset for SoccerTrack Challenge 2025 in MOTChallenge format (~4.5–6.3 MB per match), paired with 4-minute clips in `mot/clips/`. |
| BAS (Ball Action Spotting) | `bas/` | 12 action classes with timestamps and acting player/team (~0.4–0.5 MB per match). |
| Ball track | `ball/` | Auxiliary reconstruction anchored at annotated events and interpolated between anchors; **not** per-frame manual ball boxes. |
| Camera calibration | `raw/` | 65 hand-annotated pitch keypoints per match, homography, camera intrinsics, distortion maps (`mapx.npy`, `mapy.npy`), tracker box data XML. |

- Player bounding boxes: **yes**, in curated `mot/<match_id>.txt` subset (MOTChallenge format).
- Ball bounding boxes: **not confirmed** as per-frame ground truth; ball folder is an interpolated reconstruction.
- Track IDs: yes (GSR + MOT).
- Team labels: yes (GSR `team_side`); not in MOT txt.
- Pitch coordinates: yes (GSR, metric 105x68 m).
- Camera calibration: yes (`raw/`).

### Official benchmark split (SoccerTrack v2, M1–M10)

| Split | Match IDs |
| --- | --- |
| train | 117092 (M1), 118575 (M3), 118576 (M4), 118577 (M5), 118578 (M6), 128058 (M8) |
| validation | 117093 (M2), 132877 (M10) |
| test | 128057 (M7), 132831 (M9) |

### Partial download method (verified from `scripts/download.sh`)

Gated: requires a Hugging Face account, accepting dataset conditions, and `HF_TOKEN` / `hf auth login`.
Install `huggingface_hub` then filter by match and folder, e.g.:

```bash
hf download --repo-type dataset --revision v1.2 --local-dir ./data/soccertrack_v2 \
  atomscott/soccertrack-v2 \
  --include "mot/117093.txt" \
  --include "mot/clips/117093.mp4" \
  --include "raw/117093/*"
```

This avoids downloading the full 145 GB. For Phase 2, one MOT txt + paired 4-minute clip is enough to sample ~500–1,500 non-redundant frames with bounding boxes.

## Alternatives (verified from official repos)

| Dataset | Source | License | Viewpoint / annotations | Fit |
| --- | --- | --- | --- | --- |
| TeamTrack | https://github.com/AtomScott/TeamTrack | Not specified in README (check before use) | 4K–8K full-pitch soccer/basketball/handball; >4M boxes with IDs; `teamtrack-mot` (MOT format + `img1.mp4`), `teamtrack-trajectory` (pitch coordinates); Google Drive / Kaggle | Strong alternative for full-pitch detection + tracking; no ball boxes mentioned; license must be verified |
| SoccerNet Game State Reconstruction | https://github.com/SoccerNet/sn-gamestate | Dataset terms via SoccerNet | 200 clips; moving broadcast camera; 2D pitch positions, role, jersey, team; `SoccerNet.Downloader.downloadDataTask(task="gamestate-2024")` | Camera moves (less ideal for fixed-camera calibration); useful GSR labels |
| SportsMOT | https://github.com/MCG-NJU/SportsMOT | CC BY-NC 4.0 (competition terms; redistribution prohibited) | 240 clips (football/basketball/volleyball), 720p 25 FPS, no shot changes, aerial football view; MOT format, player boxes + IDs only; download via CodaLab | Good detection/tracking fallback; no team/ball/calibration; non-commercial |
| SoccerNet | https://www.soccer-net.org/ | Registration required | Broadcast match videos + event/action annotations | Not suitable for fixed full-pitch detection baseline |

## Sample video used for Phase 1

- Source (official SoccerTrack v2 project site): `https://atomscott.github.io/SoccerTrack-v2/assets/demo-gsr_and_bas.mp4`
- Local path: `data/samples/match.mp4` (30,184,340 bytes ≈ 28.8 MiB)
- Content: official SoccerTrack v2 demo showing panoramic full-pitch soccer footage with GSR/BAS visualization overlay.
- Caveat: the clip contains rendered overlay graphics (minimap/labels) in addition to the panoramic video. It is a genuine full-pitch panoramic demo, but not raw unannotated match footage; YOLO COCO detections on this clip may include overlay artifacts. For final Phase 2–4 evaluation, replace with a clean clip from `mot/clips/<match_id>.mp4` after obtaining gated HF access.

## Decision

- Keep SoccerTrack v2 as primary dataset for both Phase 2 detection fine-tuning (curated `mot/` boxes) and Phase 3–4 analytics (GSR pitch coordinates + `raw/` calibration).
- Do **not** download large files without user approval. Phase 1 proceeds with the 30 MB official demo clip and a COCO-pretrained YOLO11n baseline.
- Ground-truth detection evaluation in Phase 1 is skipped unless a small labelled set is provided; no synthetic metrics will be reported.

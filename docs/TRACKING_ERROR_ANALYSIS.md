# Phase 6.1 | Why identities break over two minutes

**Decision:** establish a replayable detection baseline before replacing the tracker. Match 118575 is development data. This analysis uses the existing demo outputs for frames [1500,4500) at 25 FPS. The dashboard and original benchmarks are unchanged. See [reproduction protocol](EXPERIMENTS.md#10-phase-61--long-sequence-development-protocol) and [metrics](RESULTS.md).

## Integration audit

The local detector, tiling, tracker, video, ROI, team and pipeline modules matched the Drive demo bundle byte for byte. The notebook pins Ultralytics 8.4.255. The installed implementation and signatures were inspected directly.

| Boundary | Finding |
|---|---|
| Detector → full frame | Ultralytics returns crop-relative pixel xyxy. Tiles start at x = 0, 819, 1638, 2457, 3072. Restore each origin once, clip to 4096 × 1080, reject dimensions below 2 px, then greedy global NMS at IoU 0.45. Class-agnostic suppression is consistent with the single player class. Confidence floor 0.10. |
| ROI and features | Filter bottom-centres using the camera-specific polygon and 12 px tolerance before tracking. Torso features use the retained detection order. KMeans and voting run after association; team labels cannot steer IDs. |
| Wrapper | Convert xyxy to centre xywh in pixels, alongside float32 confidence and class arrays. Empty inputs have shape (0,4). The backend restores original detection indices after high/low splitting. Each output row is xyxy, ID, score, class, original index. The wrapper clips coordinates and sorts tracks by ID. |
| Lifecycle | A single `BYTETracker(args)` advances once per cached frame, including empty frames. Absolute frame numbers live in the wrapper. The notebook checks the sequence and final counter. No reset within the clip. `reset()` clears pools, Kalman state and ID allocator. |
| Association | Kalman XYAH prediction on active/lost pool. High scores ≥0.50 use score-fused IoU cost with limit 0.80. Low scores strictly between 0.10 and 0.50 can recover unmatched **active** tracks via IoU cost ≤0.50. Lost tracks need a high detection. Unconfirmed tracks use leftover high detections at cost limit 0.70. New tracks require ≥0.55. |
| Lost tracks | Only activated tracks are emitted. After the first frame a new track normally requires a subsequent confirmation. Stale-lost removal checks `frame_id - end_frame > 30` after association. Buffer is in frames; the wrapper FPS does not scale it. It does not fill missing outputs. |

No evidence of an integration fault causing ID churn. One historical reporting issue: `evaluate_tracking.frame_continuity_ok` checks whether every frame contains a prediction. A valid empty output makes it false. The synthetic empty-frame test reproduces this; the frame still contributes its miss. The historical field is preserved. For B0 use the notebook continuity checks plus the CSV frame range. The first 250 frames exactly reproduce R1 IDF1 0.743669, FP 290, FN 1,221 and 29 switches.

## Error attribution

**Identity continuity.** B0 matched 55,875 of 66,000 GT boxes at IoU ≥0.50, yet a separate maximum-weight global identity assignment reproduced just 23,448 IDTP and IDF1 0.359318. Of 373 switches, 58 occurred between adjacent matches and 315 followed missed frames. Of those 315, 243 followed 1–30 misses and 72 followed longer gaps. A GT miss interval need not coincide with the backend's lost state. Simply increasing the buffer cannot explain or resolve all reassignment.

**Misses.** For 3,654 misses no output overlapped the GT box; for 5,830 the best output had positive IoU below 0.50; for 641 a qualifying box was assigned elsewhere. Overlap can come from a different player. These are output-level categories. GT height below 40 px had a 27.97% miss rate versus 8.72% at 40–59 px, 7.83% at 60–79 px and 16.01% at 80+ px. Size, location and crowding can be correlated.

**Cross-player associations.** 67 predicted IDs matched multiple GT identities. ID 295 matched GT 11 on 605 frames and GT 19 on 1,253. No exact reciprocal adjacent-frame exchanges were found for B0. That strict test misses transfers across gaps and one-sided changes. O1 had six such exchanges, including GT 12/13 at frames 2388 and 2390. Overlapping boxes can also make evaluator assignments ambiguous.

**False outputs.** 97 IDs never matched GT (5,983 boxes); 80 of them were short and 17 had at least 25 observations. Of 143 short IDs, 63 did match GT at least once. IDs 122 and 246 alone account for 4,238 of 8,639 FP (49.06%). They persisted for 2,459 and 1,779 observations, with little horizontal motion and mean scores about 0.40 and 0.38. Sampled crops show fixed structures near the far boundary and goal. ID 272 follows a dark-clothed person outside the 22 matched identities. Do not hard-code exclusions or equate stillness with a false track.

## Where to review

Playback seconds are relative to frame 1500. Five-second windows advance in one-second increments.

| Playback | Source frames | Evidence |
|---|---|---|
| [24,29) | [2100,2225) | Peak 33 switches, including 7 for GT 2 and 6 for GT 20 |
| [90.76,100.76) | [3769,4019) | GT 14 missed for 250 consecutive frames |
| [113,118) | [4325,4450) | Largest FP + FN + switches: 544 + 679 + 17 |
| [114,119) | [4350,4475) | Peak 682 misses |

### Per-player examples

Each GT identity has 3,000 annotated frames. All 22 rows including individual gap lengths are in `B0/players.csv`. Longest refers to uninterrupted matching regardless of ID; the adjacent column additionally requires a stable ID.

| GT | Matched | Missed | Coverage | Predicted IDs | Switches | Longest | Same ID |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14 | 1,744 | 1,256 | 58.13% | 29 | 30 | 153 | 153 |
| 22 | 1,789 | 1,211 | 59.63% | 26 | 26 | 196 | 196 |
| 10 | 1,830 | 1,170 | 61.00% | 27 | 28 | 189 | 189 |
| 6 | 2,436 | 564 | 81.20% | 28 | 32 | 416 | 416 |
| 21 | 2,980 | 20 | 99.33% | 3 | 8 | 1,445 | 1,387 |

## What O1 isolates

O1 removes detector omissions, clutter, localization noise and confidence variation together. Every GT bottom-centre passes the existing ROI, so the ROI variant would supply identical inputs. Actual predicted feet can still fail that gate. With perfect input the same tracker reaches IDF1 0.9347 but still switches 18 times. Output positions are filtered estimates; box smoothing, competition and lifecycle decisions can leave residual errors even with GT input. The diagnostic provides no deployable score or strict mathematical ceiling.

The demo notebook retained aggregate counts (191,059 post-NMS, 122,735 after ROI) and final tracks only. Its RAM cache was discarded. `tracking.csv` cannot establish raw recall, NMS seam effects, ROI losses, or how many valid detections failed association.

## Options and priority

| Option | Expected benefit | Cost / complexity | Wrong-link risk | GPU / retraining |
|---|---|---|---|---|
| A. Integration fix | No supported tracking fix; clarify continuity reporting | Low / low | Low | Neither |
| B. ByteTrack replay | Test confirmation, recovery and persistent FP trade-offs | Low / low | Medium; permissive matching can preserve false IDs | Neither after caching |
| C. BoT-SORT motion only | Alternative association control; camera is fixed | Low–medium / medium | Medium | Neither after caching |
| D. Appearance/Re-ID | Potentially reconnect across occlusion; small similar kits limit discrimination | High / high | High with ambiguous crops | GPU preferred; pretrained first |
| E. Offline stitching | Reconnect compatible tracklets after gaps | Medium / medium | High if linking teammates across crossings | Neither for motion-only |
| F. Detector improvement | Potentially address small-box misses and stationary clutter if confirmed upstream | High / medium–high | Indirect via FP and misses | GPU for new inference; retraining only if justified |

1. **Cache and attribute.** Use `notebooks/phase6_detection_cache.ipynb` only after approval. Reproduce A on fresh detections first; quantify drift from B0. Compare pre-ROI, post-ROI and active outputs against unchanged GT, by box size, tile edges and gap length.
2. **Controlled ByteTrack replay.** On identical boxes vary one association or confidence setting at a time. Check IDF1, AssA, HOTA, FP, FN and mixed identities. Avoid rewarding fewer IDs alone.
3. **Conditional follow-up.** If valid detections survive but association fails, test conservative offline stitching with overlap conflicts rejected. If detections already fail, prioritize the measured upstream failure instead. Keep all GT use confined to evaluation.

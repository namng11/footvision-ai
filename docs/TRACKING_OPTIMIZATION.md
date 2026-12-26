# Phase 6.2 | Detection attribution and ByteTrack replay

## Scope and reproducibility

Development match 118575, [1500,4500) at 25 FPS. All 66,000 GT boxes are eligible, including outside any prediction filter. No new inference, training, test match, appearance model, stitching or correction of track IDs. The original demo and dashboard still use A.

The Drive manifest `d3fb43d07116cde166312401ea9f846c5c6fb6b0f7f92c859197209abccea451` covers 12 chunks. Checked SHA-256 for chunks, video, frozen source modules and E04 weights (`e20e364ed24e4d744a282c5c373884aa2630ed84bd5131c47eb3e82ffa6653a1`). Verified timestamps, order, frame count, bounds, class, scores and every bottom-centre ROI flag. The manifest agrees with 1024 × 1080 tiles, 20% overlap, input 640, confidence floor 0.10, local/global NMS 0.45 and the 34-point ROI with 12 px tolerance. A second global NMS on every 25th cached frame removed nothing. The cache cannot reveal candidates suppressed during original inference.

Replay A reproduced all 64,514 saved rows exactly on frame, timestamp, temporary ID, box coordinates and confidence. The full-sequence metrics agree with Phase 6.1. The four subwindows reuse continuous tracker outputs with an independent evaluator per window. Consequently ID switches across boundaries can disappear, and each window has a fresh global identity assignment.

## Detection attribution

At each stage, maximize the number of one-to-one pairs with IoU ≥0.50, then summed IoU. This framewise analysis has no assignment memory. MOT scores retain the established motmetrics carry-over matching and TrackEval HOTA thresholds. At A the two matchers have identical totals but disagree about which GT is missed on 249 observations in each direction.

| Stage | Outputs | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before ROI | 191,059 | 61,373 | 129,686 | 4,627 | .3212 | .9299 | .4775 |
| After ROI | 122,735 | 61,362 | 61,373 | 4,638 | .5000 | .9297 | .6502 |
| Active A | 64,514 | 55,875 | 8,639 | 10,125 | .8661 | .8466 | .8562 |

| Stage | Recall by GT height: <40 / 40–59 / 60–79 / ≥80 px | TP confidence p10 / median / p90 | FP confidence p10 / median / p90 |
|---|---|---|---|
| Before ROI | .8560 / .9658 / .9796 / .9428 | .385 / .694 / .891 | .114 / .204 / .460 |
| After ROI | .8555 / .9658 / .9796 / .9428 | .385 / .694 / .891 | .123 / .304 / .482 |
| Active A | .7199 / .9131 / .9213 / .8399 | .461 / .718 / .895 | .278 / .415 / .637 |

| Stage | Miss runs | Median / p90 / max frames | >30 frames | Zero overlap / partial IoU / competing eligible box |
|---|---:|---|---:|---|
| Before ROI | 1,763 | 1 / 5 / 54 | 5 | 281 / 3,675 / 671 |
| After ROI | 1,763 | 1 / 5 / 54 | 5 | 328 / 3,639 / 671 |
| Active A | 1,086 | 3 / 23.5 / 250 | 73 | 3,654 / 5,830 / 641 |

Miss runs include clip edges. The median gap rises from 0.04 to 0.12 s and the longest from 2.16 to 10 s. Fewer runs can reflect merged losses. Partial overlap (0 < IoU < .50) suggests localization or crowding; the nearest output may depict someone else.

- **ROI:** removes 68,313 FP while losing 11 matches, all in the [2100,2225) failure window. There are 2,467 / 2,456 / 2,124 matches before ROI, after ROI and from A there. At [4325,4450) the counts are 2,295 / 2,295 / 2,071.
- **Tile boundaries:** among 6,938 GT centres within 20 px of any internal crop edge, post-ROI recall was .9320 versus .9295 elsewhere. Within 5 px it was .9114. Overlap provides other tile views; these spatial comparisons do not isolate causality or identify the source tile.
- **Association:** 6,020 GT observations matched after ROI but missed at A; 4,935 had scores below .50. Of the 6,020 matched detector indices, 5,524 were absent from active output and 496 were emitted but lost the GT match after filtering/assignment. Conversely, A gained 533 matches. In 288 of 315 CLEAR switches following gaps, at least one missed frame had a valid post-ROI detection; 63 gaps had one in every frame.
- **GT 14, frames [3769,4019):** 227 post-ROI matches in 250 frames, median score .315, just two scores ≥.55, two matched indices emitted and zero active GT matches. A geometric match need not pass the tracker's score and motion gates.
- **Persistent FP:** A IDs 122 and 246 never matched GT. Their maximum scores were .572 and .588, yet 96.8% and 96.6% of their outputs scored below .50. Rare high-confidence births followed by sustained low-score association can explain their persistence. No position-based exclusions are used.

## Parameter semantics

Inspected Ultralytics 8.4.255. High association uses scores ≥ high and a maximum cost `match_thresh` (larger is more permissive). With score fusion the cost is `1 − IoU × score`, otherwise `1 − IoU`. Fusion also affects unconfirmed association at cost .70. Low association uses `low < score < high`, IoU-only cost .50 and unmatched active tracks only. Lost tracks need high detections. Unmatched high detections must also reach `new_track_thresh` to start tracks. Thus N45 at high .50 has an effective floor of .50. Buffer is counted in frames; stale lost tracks expire after association when age exceeds the buffer. No extrapolated boxes are emitted for missing frames.

## Controlled search

A uses high/low/new .50/.10/.55, buffer 30, match cost .80 and score fusion. Names below encode deltas: B = buffer, H = high, N = new, M = match (thresholds ×100), F0 = disable fusion. The low threshold remains .10 throughout. First change one setting; then combine promising settings with complementary effects. Never use GT or target track counts for association.

| Trial | IDF1 | HOTA | AssA | IDSW | Frag | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | .3593 | .3592 | .2217 | 373 | 998 | 8639 | 10125 |
| B60 | .3749 | .3686 | .2332 | 375 | 1003 | 8655 | 10060 |
| B90 | .3686 | .3635 | .2333 | 378 | 1004 | 10899 | 10035 |
| B120 | .3726 | .3661 | .2376 | 383 | 1006 | 11291 | 10032 |
| H30 | .3577 | .3600 | .2251 | 418 | 1121 | 10773 | 9095 |
| H40 | .3608 | .3623 | .2245 | 417 | 1057 | 9483 | 9148 |
| N45 | .3341 | .3420 | .2167 | 429 | 1073 | 15644 | 9437 |
| N65 | .3889 | .3769 | .2357 | 324 | 892 | 3158 | 12375 |
| M70 | .2899 | .3118 | .1697 | 582 | 1077 | 8272 | 11193 |
| M90 | .3838 | .3692 | .2329 | 306 | 1028 | 8720 | 9679 |
| F0 | .3792 | .3683 | .2317 | 307 | 1034 | 8770 | 9655 |

Higher birth confidence sharply reduced persistent clutter but lost recall. Lower high thresholds improved recall but increased switches. B60 was the most balanced standalone buffer increase; B90/B120 raised FP. M90 and F0 reduced switches with a small fragmentation penalty. The second round tests whether these effects complement each other.

Selection compares full-clip IDF1, HOTA and AssA, their window stability and the cost in missed players, FP, switches and fragmentations. `identity_score` is their unweighted mean for sorting only. `guard` flags trials with FP no higher than A and FN no more than 5% above A; this is an exploratory development screen. It is unrelated to the number of temporary IDs.

## Decision: M90+N60, opt-in

The 30 trials included A, ten single changes, 17 combinations and two additional midpoint trials at .60 after .65 showed a substantial recall cost. The two midpoint trials were the only candidates passing the FP/FN screen while reducing both switches and fragmentation. The 30-frame buffer won over 60 on FP, IDF1, HOTA, switches and fragmentation. `configs/phase6_optimized.yaml` changes the tracker birth threshold to .60 and match cost limit to .90. It leaves the original model, ROI and team settings intact.

| Trial | IDF1 | HOTA | AssA | DetA | MOTA | IDSW | Frag | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | .3593 | .3592 | .2217 | .5856 | .7100 | 373 | 998 | 8639 | 10125 |
| M90+N60 | .4178 | .3948 | .2528 | .6197 | .7786 | 290 | 976 | 4084 | 10240 |
| H40+F0+N65 | .4273 | .4008 | .2600 | .6216 | .7793 | 269 | 1063 | 5025 | 9273 |
| B60+H40+F0+N65 | .4323 | .4020 | .2686 | .6045 | .7471 | 269 | 1069 | 7236 | 9186 |
| B60+M90+N65 | .4374 | .3974 | .2598 | .6107 | .7672 | 274 | 952 | 3883 | 11205 |

| Reviewed | Precision | Recall | IDs | Median frames | Short | Persistent false IDs | Never-matched boxes | CPU update seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | .8661 | .8466 | 354 | 43.5 | 40.40% | 17 | 5983 | 25.18 |
| M90+N60 | .9318 | .8448 | 241 | 64 | 35.68% | 9 | 1301 | 23.70 |
| H40+F0+N65 | .9186 | .8595 | 191 | 93 | 36.65% | 7 | 1257 | 23.78 |

H40+F0+N65 is the recall-oriented alternative. It gained identity agreement and reduced switches, but added 65 MOT interruptions. B60+H40+F0+N65 maximized HOTA and AssA with more fragmentation and FP than either reviewed candidate. B60+M90+N65 maximized IDF1 while adding 1,080 misses over A.

### Stability: A → M90+N60

| Playback | IDF1 | HOTA | AssA | IDSW | Frag | FP | FN |
|---|---|---|---|---|---|---|---|
| 0–30 s | .5508 → .5625 | .4694 → .4713 | .3823 → .3823 | 107 → 81 | 313 → 302 | 1255 → 990 | 3170 → 3261 |
| 30–60 s | .5063 → .5986 | .4556 → .4975 | .3606 → .3982 | 106 → 80 | 273 → 257 | 2505 → 915 | 2315 → 2395 |
| 60–90 s | .6172 → .6782 | .5457 → .5780 | .4919 → .5097 | 74 → 62 | 188 → 194 | 2452 → 939 | 1962 → 1927 |
| 90–120 s | .6529 → .6716 | .5361 → .5452 | .4961 → .4812 | 78 → 61 | 215 → 215 | 2427 → 1240 | 2678 → 2657 |

IDF1 and HOTA improved in every window. AssA dropped by .000033 in the first and .014861 in the last. Fragmentations improved in two windows, worsened in one and tied in one. These windows share the same camera and sequence. They provide no independent generalization estimate.

## Visual and event review

Private review panels from top to bottom: A, M90+N60, H40+F0+N65. Yellow indicates score below .50. IDs are local to each replay. The crops were chosen for inspection only. Sampled frames were checked against full-clip CLEAR events.

- [2100,2225), crowded goal area: switches 33 → 21 / 19, misses 626 → 594 / 518. The selected candidate recovers more observations through overlap, but ID 96 matches GT 2 and later GT 20. At frames 2105 and 2162 the same label appears on different kits. Fewer switches can hide a wrong association. The alternative has 582 FP here versus 285 for M90+N60.
- [3744,4044), distant player: none recovers GT 14 in [3769,4019). Two qualifying raw detections at the original birth threshold are insufficient evidence for reliable activation. The dark-clothed figure still has a box in A and M90+N60 at frame 3894.
- [4325,4450), small players: FP 544 → 401 / 529, switches 17 → 12 / 17. The stationary A box 122 is absent in both candidates at frame 4387. GT 22 misses rise from 59 to 62 / 66.

## Next experiment

Prioritize **BoT-SORT with and without Re-ID on the same detections**. Compare motion-only first to isolate any appearance gain. M90+N60 reduces switches after gaps from 315 to 237, but 54 IDs still match multiple players. Only 85 of 290 switches go from a track ending before its successor starts; just 44 of these involve two IDs each matched to a single GT. A simple whole-track merge cannot safely handle most remaining switches. These are retrospective diagnostics, never link rules. Test appearance carefully on small and same-kit crops and monitor cross-player transfers, FP, misses and fragmentation. Revisit the detector if small-box localization remains limiting. No Re-ID or stitching was run here.

Full metrics, timing and all 120 window rows are in the private `experiments/phase6/optimization/{full.csv,windows.csv}` and `reports/phase6_tracking_optimization.json`. See [commands](EXPERIMENTS.md#11-phase-62--fixed-cache-replay).

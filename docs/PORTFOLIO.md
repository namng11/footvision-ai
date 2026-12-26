# FootVision AI | Portfolio

## Project summary

I built FootVision AI to study small-object detection and multi-object tracking in panoramic football footage. I compared four YOLO11n configurations on match-disjoint data, then fine-tuned a sliced detector and connected it to ByteTrack. I used torso colour clustering and temporal voting to group tracks by team, with an unknown option for ambiguous observations. After reviewing tracking errors, I isolated the effect of a camera-specific pitch polygon using cached validation detections. It reduced false positives by 45.90% without increasing misses on that clip. I also tested the official camera mapping against independent field markings. Its maximum error exceeded the acceptance threshold, so I restricted the dashboard to image-space trajectories, observation density and track quality. Streamlit serves precomputed results locally on CPU.

**GitHub description:** Offline panoramic football analytics with sliced YOLO11n, ByteTrack, team colour clustering and a CPU-friendly Streamlit dashboard.

## CV bullets

- Fine-tuned YOLO11n for small players in 4096 × 1080 footage, achieving 0.8977 test AP50 versus 0.7220 for pretrained sliced inference at a 0.25 confidence floor.
- Integrated ByteTrack and unsupervised jersey clustering; reduced tracking false positives from 536 to 290 in a controlled 250-frame validation ROI ablation, with unchanged misses.
- Built a Streamlit dashboard for gap-aware trajectories, density heatmaps and CSV exports; disabled metric mapping after independent landmark errors reached 3.91 m against a 2 m limit.

**Stack:** Python 3.11, PyTorch, Ultralytics, OpenCV, NumPy, pandas, scikit-learn, motmetrics, Matplotlib, Streamlit, pytest, Colab.

## Demo narrative

1. **Model Evaluation:** show the test AP50 progression 0.028650 → 0.401478 → 0.722032 → 0.897716. Increasing resolution helps, slicing preserves small objects and transfer learning adapts appearance. Explain the confidence floor and processing cost.
2. **Overview and Tracking:** the original held-out test IDF1/MOTA were 0.5884/0.4795. The displayed match is validation. R1 improved validation IDF1 from 0.7259 to 0.7437 and MOTA from 0.6753 to 0.7200 after the original benchmark.
3. **Movement Analytics:** in the 120-second demo, select ID 3. Its 2,975 observations cover 119 seconds of a 120-second span. Five runs yield 2,970 valid steps. Inspect the gaps and export the row.
4. **About:** explain why pixel displacement cannot rank fitness. One training match, short evaluation windows, ID switches and unverified team labels limit generalization.

## Interview questions

1. **Why did full-frame 640 struggle?** Downsampling a 4096-pixel panorama makes distant players very small. Test recall was 0.032. A 1024-pixel-wide tile preserves more visible detail at the same model input size.
2. **How do you merge tiles?** Overlap tiles by 20%, restore boxes to frame coordinates, then run global NMS at 0.45 IoU. Only the merged detections enter one tracker update per frame.
3. **How did you control leakage?** Train, validation and test came from different matches. Detector and tracker selection used validation. The later ROI study was explicitly post-benchmark and validation-only.
4. **How much training was needed?** Training started from YOLO11n weights. Early stopping ended the 20-epoch schedule at six epochs. Best validation mAP50–95 occurred at epoch one. The small split limits conclusions about overfitting.
5. **Why three confidence values?** The benchmark used 0.25, so low-confidence predictions are missing from AP. Standalone detection used 0.50 for validation F1. Tracking started at 0.10 to preserve second-stage association candidates.
6. **How do you interpret tracking quality?** IDF1 measures identity agreement. MOTA penalizes misses, false positives and ID switches. Our motmetrics MOTP averages 1 − IoU over matches, so lower is better.
7. **Did ROI fix identity switches?** No. With identical cached detections and tracker settings, FP fell 45.90%, FN stayed at 1,221 and switches stayed at 29. The polygon checks bottom-centres with 12 px tolerance.
8. **How are teams inferred?** Mask grass in torso crops, form LAB colour prototypes for reliable tracks, fit two clusters once and vote over observations. Distinct kits or poor crops can confuse clustering. MOT labels cannot establish team accuracy.
9. **How do you handle missing observations?** Split at missing frames, inconsistent timestamps or oversized image steps. Sum only within-ID adjacent displacements. Report observed duration separately from inclusive span.
10. **Why disable metric mapping?** Fisheye correction and inverse homography produced 2.12 m mean and 3.91 m maximum error at four independent points. The maximum exceeded 2 m. Metric analytics would require additional spatial validation and uncertainty estimates.

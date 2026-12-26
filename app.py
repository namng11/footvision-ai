"""FootVision AI • run with python -m streamlit run app.py."""
import io
import json
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from main_phase4 import roi_mask
from src.analytics import prepare_observations, statistics
from src.dashboard import ROOT, demo_dir, load_demo, read_tracks
from src.movement_plots import heatmap, length_plot, trajectory


st.set_page_config(page_title="FootVision AI", page_icon="⚽", layout="wide")
folder = demo_dir(os.getenv("FOOTVISION_DEMO_DIR"))
mint = "#56DEB5"


@st.cache_data(max_entries=3)
def cached_demo(path, version):
    return load_demo(path)


@st.cache_data(max_entries=12)
def plot_bytes(kind, frame_path, data, size, label, settings):
    if kind == "length":
        fig = length_plot(data, settings["short_track_frames"])
    else:
        frame = cv2.imread(str(frame_path)) if frame_path else None
        mask = None
        if frame is None or frame.shape[1::-1] != size:
            frame = np.full((size[1], size[0], 3), 36, np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask = roi_mask(ROOT / "configs/phase3_refinement.yaml", "118575.mp4", size)
        if kind == "heatmap":
            fig = heatmap(frame, data, label, settings["heatmap_bins"], settings["sigma_bins"], mask)
        else:
            fig = trajectory(frame, data, label)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    fig.clear()
    return buffer.getvalue()


def cards(items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        col.metric(name, value, border=True)


def video(extended):
    path = folder / "demo.mp4"
    if path.is_file():
        st.video(str(path), loop=True, muted=True)
        timing = ("Playback 0–120 s · source 60–180 s · filters affect analytics only."
                  if extended else "Annotated excerpt · frames 1500–1599 (4 s). Statistics cover 250 frames (10 s).")
        st.caption(timing + " The normalized minimap shows image positions, not a metric pitch.")
    else:
        st.info("Video unavailable. Run `python -m tools.prepare_demo` with authorized source files.")


def evaluation(b):
    st.subheader("Small-object detection")
    st.caption("100 frames per split · confidence floor 0.25 · global NMS IoU 0.45. "
               "AP is confidence-filtered and differs from unrestricted COCO AP.")
    det = pd.DataFrame(b["detection"])
    left, right = st.columns([2, 1])
    left.dataframe(det, hide_index=True, column_config={
        k: st.column_config.NumberColumn(format="%.6f") for k in ("Val AP50", "Test AP50")})
    right.bar_chart(det, x="ID", y="Test AP50", color=mint, height=215)
    st.subheader("Standalone confidence selection · validation")
    sweep = pd.DataFrame(b["confidence"])
    left, right = st.columns([1, 1])
    left.dataframe(sweep, hide_index=True)
    right.line_chart(sweep, x="threshold", y=["precision", "recall", "f1"], height=260)
    st.caption("0.50 maximized validation F1, superseding the initial recall rule (0.25). "
               "ByteTrack receives detections down to 0.10 for association.")
    st.subheader("Original tracking benchmark")
    st.caption("ByteTrack A · validation [1500, 1750), held-out test [3000, 3250) · "
               "250 frames each · IoU ≥ 0.50 · MOTP = mean(1 − IoU), lower is better.")
    names = ["IDF1", "MOTA", "MOTP", "ID switches", "FP", "FN", "FPS"]
    original = pd.DataFrame(b["tracking"]).T
    original.columns = names
    st.dataframe(original.round(4))
    st.subheader("Pitch ROI ablation · validation only")
    roi = pd.DataFrame(b["roi"]).T
    roi.columns = names
    roi.index = ["R0 · baseline", "R1 · polygon"]
    left, right = st.columns([2, 1])
    left.dataframe(roi.round(4))
    left.write(f"False positives fell **{1-roi.FP.iloc[1]/roi.FP.iloc[0]:.2%}**. "
               "Post-benchmark comparison on 118575 only. No test improvement measured.")
    right.bar_chart(roi["FP"], color=mint, height=200)
    st.caption("Source: aggregate snapshot of Phase 2 evaluation & calibration, Phase 3 tracking and Phase 3.1 refinement reports. GPU timing is approximate.")


def about(gate):
    st.subheader("From panorama to observation")
    st.write("YOLO11n on overlapping 1024 × 1080 tiles → full-frame coordinates → global NMS → "
             "optional pitch polygon → ByteTrack → team votes → image-space analytics.")
    st.write("Python · PyTorch · Ultralytics · OpenCV · scikit-learn · pandas · Matplotlib · Streamlit")
    st.markdown("""
**Data.** [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), project split by match:
117093 train, 118575 validation, 118578 held-out test. Only one match per split.

**Observation limits.** The manual ROI belongs to the 118575 camera. Temporary IDs can fragment or
switch. Two-cluster KMeans groups torso colours with temporal voting and an unknown option.
Team labels have no measured accuracy. Perspective and detection jitter affect pixel paths.
Processing is offline; changing filters never runs a detector or tracker.
""")
    st.info(f"Metric mapping disabled. Four independent landmark checks after fisheye correction: "
            f"mean error {gate['mean_residual_m']:.2f} m, maximum {gate['max_residual_m']:.2f} m "
            f"(acceptance limit {gate['threshold_m']:g} m). Pitch coordinates remain null.")


def explore(data, size, fps, settings, custom, movement):
    first, last = int(data.frame_id.min()), int(data.frame_id.max())
    a, b, c = st.columns([1, 1, 2])
    team = a.selectbox("Team", ["All", *sorted(data.team.unique())])
    available = data if team == "All" else data[data.team == team]
    tid = b.selectbox("Temporary track ID", ["All", *sorted(map(int, available.track_id.unique()))])
    extended = not custom and last == 4499
    if extended and c.checkbox("Filter by playback seconds"):
        seconds = c.slider("Playback · inclusive frame times", 0., (last-first)/fps,
                           (0., (last-first)/fps), step=1/fps, format="%.2f")
        lo, hi = (first + round(t*fps) for t in seconds)
    else:
        lo, hi = c.slider("Frames · inclusive", first, last, (first, last)) if first < last else (first, last)
    if extended:
        c.caption(f"Frames {lo}–{hi} · Playback [{(lo-first)/fps:.2f}, {(hi+1-first)/fps:.2f}) s")
    c.caption(f"Source time · [{lo/fps:.2f}, {(hi+1)/fps:.2f}) s")
    if tid == "All" and team == "All" and (lo, hi) == (first, last):
        d = data
    else:
        d, _ = prepare_observations(available, size, fps, settings["max_step_px"],
                                    track_id=None if tid == "All" else tid, frames=(lo, hi+1))
    if d.empty:
        st.info("No observations in this interval. Widen the range or change the track.")
        return
    tracks, _, _ = statistics(d, fps, settings["short_track_frames"])
    st.caption(f"{len(d):,} observations · {len(tracks)} temporary IDs. IDs may switch or fragment. "
               "Coverage is measured within each observed span.")
    if movement:
        group = f"track_{tid}" if tid != "All" else ("all_tracks" if team == "All" else team)
        full = not custom and (lo, hi) == (first, last)
        kind = st.radio("View", ["Heatmap", "Trajectory", "Track length"], horizontal=True)
        key = kind.lower().split()[-1]
        length = key == "length"
        path = folder / ("track_length_distribution.png" if length else f"{group}_{key}.png")
        if full and path.is_file() and (not length or group == "all_tracks"):
            st.image(str(path))
        else:
            picture = None if custom else folder / "frame.png"
            st.image(plot_bytes(key, picture, tracks if length else d, size,
                                group.replace("_", " ").title(), settings))
        st.caption("Heatmap = observation density, scaled per view. Path length is image displacement "
                   "in pixels, not physical distance. Gaps break trajectories.")
    else:
        if not custom:
            video(extended)
        st.subheader("Observations")
        st.dataframe(d[["frame_id", "timestamp", "track_id", "team", "confidence", "image_x", "image_y"]],
                     hide_index=True, height=250)
    st.subheader("Track statistics")
    first_cols = ["track_id", "team", "observed_duration_sec", "observation_coverage",
                  "mean_detection_confidence", "image_path_length_px"]
    st.dataframe(tracks[first_cols + [x for x in tracks if x not in first_cols]].round(4), hide_index=True)
    st.download_button("Download track statistics", tracks.to_csv(index=False), "track_statistics.csv",
                       "text/csv", on_click="ignore")


def main():
    title, actions = st.columns([4, 1])
    title.title("FootVision AI")
    title.markdown(":primary[Football Player Movement Analytics]  ·  Offline computer vision")
    with actions.popover("Open tracking CSV", icon=":material/upload_file:", width="stretch"):
        upload = st.file_uploader("Phase 3 CSV · one video", type="csv")
        st.caption("Custom data uses a blank canvas, without the demo video or ROI.")
        w = st.number_input("Width (px)", 16, 4096, 4096)
        h = st.number_input("Height (px)", 16, 2160, 1080)
        fps = st.number_input("Source FPS", 1., 240., 25.)
    sections = st.tabs(["Overview", "Tracking", "Movement Analytics", "Model Evaluation", "About & Limitations"],
                       on_change="rerun", key="section")
    benchmarks = json.loads((ROOT / "configs/benchmarks.json").read_text(encoding="utf8"))
    if sections[3].open:
        evaluation(benchmarks)
        return
    if sections[4].open:
        about(benchmarks["calibration"])
        return
    custom = upload is not None
    try:
        if custom:
            if not .5 <= w/h <= 6:
                raise ValueError("Choose video dimensions with aspect ratio between 0.5 and 6.")
            size = (w, h)
            data, audit = read_tracks(io.BytesIO(upload.getvalue()), size, fps)
            _, _, summary = statistics(data, fps, 25)
            settings = dict(max_step_px=25, short_track_frames=25, heatmap_bins=[512, 135], sigma_bins=1.5)
            st.caption(f"Uploaded CSV · {audit['selected_rows']:,} / {audit['input_rows']:,} rows retained")
        else:
            version = tuple((folder / name).stat().st_mtime_ns for name in ("observations.csv", "analytics_summary.json"))
            data, summary = cached_demo(folder, version)
            size, fps, settings = tuple(summary["frame_size"]), summary["fps"], summary["settings"]
            last = int(data.frame_id.max())
            st.caption(f"VALIDATION DEMO   /   118575     ·     25 FPS     ·     ROI enabled     ·     1500–{last}")
    except FileNotFoundError:
        st.info("Private demo files are missing. Upload a Phase 3 CSV above or follow the README: "
                "`python -m tools.prepare_demo --root <FootVisionAI>`. Model Evaluation and About are available offline.")
        return
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        st.error(f"Cannot load observations: {exc}")
        return
    st.caption("Coordinate mode: image_space   ·   Calibration: disabled   ·   Image pixels only")
    if sections[0].open:
        cards([("Observations", f"{summary['observed_samples']:,}"), ("Temporary IDs", summary["temporary_ids"]),
               ("Frames observed", summary["frames_present"]), ("Unknown samples", f"{summary['unknown_sample_fraction']:.2%}")])
        st.write("Explore small-player detections in panoramic football footage, inspect track gaps and compare observed movement.")
        if not custom:
            video(last == 4499)
        st.subheader("Observation mix")
        cards([(name.replace("_", " ").title(), f"{count:,}") for name, count in summary["team_samples"].items()])
    else:
        explore(data, size, fps, settings, custom, sections[2].open)


if __name__ == "__main__":
    main()

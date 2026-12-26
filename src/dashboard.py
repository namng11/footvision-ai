"""Read-only data boundary for the local dashboard."""
from pathlib import Path
import json

import pandas as pd

from src.analytics import prepare_observations


ROOT = Path(__file__).resolve().parents[1]


def demo_dir(value=None):
    if not value and (ROOT / "outputs/demo_120s/analytics_summary.json").is_file():
        return ROOT / "outputs/demo_120s"
    return (ROOT / Path(value or "outputs/demo").expanduser()).resolve()


def read_tracks(source, size, fps, step=25):
    raw = pd.read_csv(source)
    clean, audit = prepare_observations(raw, size, fps, step)
    if clean.empty:
        raise ValueError("No valid observations. Check frame dimensions and CSV contents.")
    return clean, audit


def load_demo(folder):
    summary = json.loads((folder / "analytics_summary.json").read_text(encoding="utf8"))
    if (summary["calibration_valid"] is not False or summary["coordinate_mode"] != "image_space"
            or summary["background"] != "118575.mp4" or summary["frame_size"] != [4096, 1080]
            or summary["fps"] != 25 or not summary["roi_display_mask"]):
        raise ValueError("Expected the uncalibrated Phase 4 validation demo.")
    d, _ = read_tracks(folder / "observations.csv", summary["frame_size"], summary["fps"],
                       summary["settings"]["max_step_px"])
    last = summary.get("last_frame", 1749)
    if last == 4499:
        if (summary["selection"]["frames"] != [1500, 4500] or summary["frames_present"] != 3000
                or d.frame_id.nunique() != 3000 or not (d.timestamp == d.frame_id / 25).all()
                or d.team.value_counts().to_dict() != summary["team_samples"]):
            raise ValueError("Extended demo timeline or team counts disagree.")
    elif last != 1749:
        raise ValueError("Unexpected validation clip.")
    if (len(d), d.track_id.nunique(), d.frame_id.min(), d.frame_id.max()) != (
            summary["observed_samples"], summary["temporary_ids"], 1500, last):
        raise ValueError("Summary and validation observations disagree.")
    return d, summary

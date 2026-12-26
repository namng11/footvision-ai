"""CPU-only, fixed-cache development replays for match 118575."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from src.paths import resolve_drive_root
from tools.long_tracking import (START, STOP, FPS, SIZE, Detection, ByteTrackWrapper,
                                 PitchROI, evaluate, load_mot_tracks, _track_to_row)

CFG = yaml.safe_load(Path("configs/phase3_refinement.yaml").read_text())
BASE = CFG["tracker"]
OUT = Path("outputs/phase6/optimization")
SINGLE = {"A": {}, "B60": {"track_buffer": 60}, "B90": {"track_buffer": 90},
          "B120": {"track_buffer": 120}, "H30": {"track_high_thresh": .30},
          "H40": {"track_high_thresh": .40}, "N45": {"new_track_thresh": .45},
          "N65": {"new_track_thresh": .65}, "M70": {"match_thresh": .70},
          "M90": {"match_thresh": .90}, "F0": {"fuse_score": False}}


def combine(names):
    config = {}
    for name in names.split("+"):
        if config.keys() & SINGLE[name].keys():
            raise ValueError("Conflicting parameter changes")
        config.update(SINGLE[name])
    return config


COMBINED = {name: combine(name) for name in [
    "B60+N65", "H40+N65", "H30+N65", "B60+H40+N65", "B60+H30+N65",
    "B60+H40", "B90+H40+N65",
    "M90+N65", "F0+N65", "B60+M90", "B60+F0",
    "B60+M90+N65", "B60+F0+N65", "H40+M90+N65", "H40+F0+N65",
    "B60+H40+M90+N65", "B60+H40+F0+N65"
]}
MIDPOINT = {name+"+N60": combine(name) | {"new_track_thresh": .60}
            for name in ("M90", "B60+M90")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache(root, verify=False, pre=False):
    folder = root/"experiments/phase6/detection_cache"
    manifest, = folder.glob("*/manifest.json")
    full = json.loads(manifest.read_text())
    spec = full["spec"]
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    assert key == full["fingerprint"] == manifest.parent.name
    assert spec["demo"] == yaml.safe_load(Path("configs/demo_120s.yaml").read_text())
    assert spec["ultralytics"] == version("ultralytics")
    assert all(spec[k] == CFG[k] for k in ("model", "slicing", "roi"))
    if verify:
        assert digest(root/"exported_models/best.pt") == spec["demo"]["weights_sha256"]
        assert digest(root/"datasets/mot/clips/118575.mp4") == spec["source_sha256"]
        assert all(digest(Path(f"src/{k}.py")) == v for k,v in spec["modules"].items())
    roi = PitchROI.from_config(CFG["roi"])
    frames = {}
    for chunk in full["chunks"]:
        file = manifest.parent/chunk["file"]
        assert chunk["fingerprint"] == key and digest(file) == chunk["sha256"]
        before = after = 0
        for line in file.read_text().splitlines():
            row = json.loads(line)
            fid = row["frame_id"]
            assert fid == START+len(frames) and row["timestamp"] == fid/FPS
            frames[fid] = []
            for d in row["detections"]:
                x,y,r,b = d["xyxy"]
                if verify:
                    assert 0 <= x < r <= SIZE[0] and 0 <= y < b <= SIZE[1]
                    assert d["class_id"] == 0 and .1 <= d["confidence"] <= 1
                    assert d["in_roi"] == roi.contains_foot((x+r)/2, b)
                before += 1
                after += d["in_roi"]
                if pre or d["in_roi"]:
                    frames[fid].append(Detection(fid, fid/FPS, 0, "player", d["confidence"], x,y,r,b))
        assert (before,after) == (chunk["before"],chunk["after"])
    assert len(frames) == STOP-START
    return frames, full


def initialize(verify=False):
    global frames, gt, manifest
    root = resolve_drive_root()
    frames, manifest = cache(root, verify)
    gt = load_mot_tracks(root/"datasets/mot/118575.txt", START, STOP)


def replay(config):
    tracker = ByteTrackWrapper(**config)
    rows, timing = [], []
    for fid, boxes in frames.items():
        t = time.perf_counter()
        tracks = tracker.update(boxes, fid, fid/FPS, SIZE)
        timing.append(time.perf_counter()-t)
        for tr in tracks:
            rows.append(dict(_track_to_row(tr, *SIZE), detection_idx=tr.detection_idx))
    assert tracker.tracker.frame_id == STOP-START
    return pd.DataFrame(rows), np.array(timing)


def run(item):
    name, changes = item
    config = BASE | changes
    assert config["track_low_thresh"] >= .1
    pred, timing = replay(config)
    if name == "A":
        ref = pd.read_csv(resolve_drive_root()/"experiments/demo_120s/tracking.csv")
        cols = ["frame_id","timestamp","track_id","x1","y1","x2","y2","confidence"]
        pd.testing.assert_frame_equal(pred[cols], ref[cols], check_exact=True)
    pred.to_csv(OUT/f"{name}.csv", index=False)
    scores = []
    for start, end in [(START,STOP)]+[(f,f+750) for f in range(START,STOP,750)]:
        sub = pred[pred.frame_id.between(start,end-1)]
        m, events = evaluate(gt, sub, start, end)
        lengths = sub.groupby("track_id").size()
        never = events.groupby("HId").OId.count().eq(0)
        m.update(name=name, start=start, end=end, ids=len(lengths), median=float(lengths.median()),
                 short_fraction=float((lengths<25).mean()), never_matched_boxes=int(lengths[never].sum()),
                 persistent_false_ids=int(((lengths>=25)&never).sum()),
                 tracker_sec=float(timing[start-START:end-START].sum()))
        scores.append(m)
    print(name, *(round(scores[0][k],4) for k in ("idf1","HOTA","AssA","mota","num_switches",
                                                 "num_false_positives","num_misses","tracker_sec")), flush=True)
    if name == "A":
        baseline = json.loads((resolve_drive_root()/"reports/phase6_long_tracking_baseline.json").read_text())["B0"]
        assert all(scores[0][k] == baseline[k] for k in scores[0].keys() & baseline.keys())
    result = dict(name=name, config=config, fingerprint=manifest["fingerprint"], scores=scores)
    (OUT/f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["verify","single","combined","midpoint"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "verify":
        initialize(True)
        run(("A",{}))
        return
    baseline = json.loads((OUT/"A.json").read_text())
    assert baseline["config"] == BASE
    group = {"single":SINGLE, "combined":COMBINED, "midpoint":MIDPOINT}[args.stage]
    jobs = [(n,c) for n,c in group.items() if n!="A" and not (OUT/f"{n}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    main()

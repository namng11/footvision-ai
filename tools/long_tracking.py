"""Development-only B0/O1 evaluation. No detector, no prediction edits."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from trackeval.metrics import HOTA

from src.detector import Detection
from src.evaluate_tracking import accumulate_frames, load_mot_tracks
from src.paths import resolve_drive_root
from src.pitch_roi import PitchROI
from src.tracker import ByteTrackWrapper
from src.tracking_pipeline import _track_to_row

START, STOP, FPS = 1500, 4500, 25
SIZE = (4096, 1080)


def oracle_inputs(boxes, fid):
    return [Detection(fid, fid / FPS, 0, "player", 1., *box) for box in sorted(boxes)]


def oracle(gt, config, frames):
    tracker = ByteTrackWrapper(**config)
    rows = []
    for fid in frames:
        detections = oracle_inputs([box for _, box in gt.get(fid, [])], fid)
        for track in tracker.update(detections, fid, fid / FPS, SIZE):
            rows.append(_track_to_row(track, *SIZE))
    assert tracker.tracker.frame_id == len(frames)
    return pd.DataFrame(rows)


def evaluate(gt, pred, start, stop):
    if (not pred.frame_id.between(start, stop-1).all()
            or not np.allclose(pred.timestamp, pred.frame_id / FPS, rtol=0, atol=1e-6)
            or not (pred[["frame_id", "track_id"]] % 1 == 0).all().all()):
        raise ValueError("Invalid source timeline or IDs")
    seq = dict(gt_ids=[], tracker_ids=[], similarity_scores=[], num_timesteps=stop-start)
    gmap, pmap = {}, {}

    def collect(gids, pids, sim):
        for key, ids, mapping in (("gt_ids", gids, gmap), ("tracker_ids", pids, pmap)):
            seq[key].append(np.array([mapping.setdefault(i, len(mapping)) for i in ids], dtype=int))
        seq["similarity_scores"].append(sim)

    acc, _ = accumulate_frames(gt, pred.to_dict("records"), start, stop, .5, collect)
    seq.update(num_gt_ids=len(gmap), num_tracker_ids=len(pmap), num_tracker_dets=len(pred),
               num_gt_dets=sum(map(len, seq["gt_ids"])))
    hota = HOTA().eval_sequence(seq)
    fields = ("idf1 idp idr mota motp precision recall num_switches num_false_positives "
              "num_misses mostly_tracked mostly_lost num_fragmentations num_frames num_objects").split()
    values = mm.metrics.create().compute(acc, metrics=fields).iloc[0]
    metrics = {k: float(v) if k in fields[:7] else int(v) for k, v in values.items()}
    metrics.update({k: float(np.mean(hota[k])) for k in ("HOTA", "DetA", "AssA")})
    events = acc.events.reset_index()
    events = events[events.Type.isin(["MATCH", "SWITCH", "MISS", "FP"])].copy()
    events["FrameId"] += start
    for key, count in (("OId", seq["num_gt_dets"]), ("HId", len(pred))):
        part = events.dropna(subset=[key])
        assert len(part) == count and not part.duplicated(["FrameId", key]).any()
    # Diagnose misses without changing the one-to-one CLEAR assignments.
    maxima = [dict(zip(gids, sim.max(axis=1, initial=0.)))
              for gids, sim in zip(seq["gt_ids"], seq["similarity_scores"])]
    best = np.array([maxima[row.FrameId-start][gmap[row.OId]]
                     for row in events[events.Type == "MISS"].itertuples()])
    metrics.update(misses_without_overlap=int((best == 0).sum()),
                   misses_below_gate=int(((best > 0) & (best < .5)).sum()),
                   misses_with_competing_box=int((best >= .5).sum()))
    return metrics, events


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return (edges[1::2] - edges[::2]).tolist()


def describe(events, path):
    path.mkdir(parents=True, exist_ok=True)
    events.to_csv(path/"events.csv", index=False)
    matched = events.dropna(subset=["OId", "HId"])
    ids = events.dropna(subset=["OId"]).pivot(index="FrameId", columns="OId", values="HId")
    players = []
    for gid, group in events.groupby("OId"):
        p = group.HId
        ok = p.notna()
        same = p.eq(p.shift()) & ok
        lengths = p.groupby((~same).cumsum()).count()
        players.append(dict(gt=int(gid), visible=len(p), matched=int(ok.sum()), missed=int((~ok).sum()),
                            ids=p.nunique(), switches=int((group.Type == "SWITCH").sum()),
                            longest=max(runs(ok), default=0), longest_same_id=int(lengths.max()),
                            gaps=runs(~ok), coverage=ok.mean()))
    players = pd.DataFrame(players)
    players.to_csv(path/"players.csv", index=False)
    tracks = events.groupby("HId").agg(observed=("FrameId","size"), first=("FrameId","min"),
                                      last=("FrameId","max"), gt_ids=("OId","nunique"),
                                      matched=("OId","count"))
    tracks["coverage"] = tracks.observed / (tracks["last"] - tracks["first"] + 1)
    tracks["fp"] = tracks.observed - tracks.matched
    tracks.to_csv(path/"tracks.csv")
    counts = pd.crosstab(events.FrameId, events.Type).reindex(columns=["FP","MISS","SWITCH"], fill_value=0)
    seconds = counts.groupby((counts.index - START)//FPS).sum()
    seconds.to_csv(path/"errors_by_playback_second.csv")
    # Reciprocal exchanges between adjacent matched frames, counted once per pair.
    swaps = []
    for fid, prev, now in zip(ids.index[1:], ids.values[:-1], ids.values[1:]):
        old = {pid: i for i, pid in enumerate(prev) if np.isfinite(pid)}
        for i, pid in enumerate(now):
            j = old.get(pid, -1)
            if j > i and now[j] == prev[i]:
                swaps.append([fid, int(ids.columns[i]), int(ids.columns[j])])
    pd.DataFrame(swaps, columns=["frame","gt1","gt2"]).to_csv(path/"exchanges.csv", index=False)
    for name, label in [("coverage","Matched fraction"), ("timeline","GT ID"),
                        ("length","Predicted IDs"), ("switches","ID switches"), ("errors","Boxes")]:
        fig = Figure(figsize=(13, 5), layout="constrained")
        ax = fig.subplots()
        if name == "coverage":
            ax.bar(players["gt"], players.coverage)
            ax.set(xticks=players["gt"], xlabel="GT ID", ylim=(0,1))
        elif name == "timeline":
            import matplotlib as mpl
            cmap = mpl.colormaps["turbo"].copy()
            cmap.set_bad("black")
            image = ax.imshow(ids.values.T, aspect="auto", interpolation="nearest", cmap=cmap,
                              extent=(0, len(ids)/FPS, len(players)+.5, .5))
            fig.colorbar(image, ax=ax, label="Predicted ID (black = miss)")
            ax.set(yticks=players["gt"], xlabel="Playback seconds")
        elif name == "length":
            ax.hist(tracks.observed, bins=np.geomspace(1, 3001, 36))
            ax.set(xscale="log", xlabel="Observed frames (log scale)")
        else:
            for key in (["SWITCH"] if name == "switches" else ["FP","MISS"]):
                ax.plot(seconds.index, seconds[key], label=key)
            ax.legend()
            ax.set_xlabel("Playback second (one-second totals)")
        ax.set(ylabel=label, title=f"{path.name} · 118575 · source frames [1500, 4500)")
        fig.savefig(path/f"{name}.png")
    never = tracks[tracks.matched == 0]
    switch = matched.Type == "SWITCH"
    gap = matched.groupby("OId").FrameId.diff() - 1
    adjacent = gap == 0
    windows = seconds.rolling(5).sum().dropna()
    windows["total"] = windows.sum(axis=1)
    windows.to_csv(path/"five_second_windows_by_last_second.csv")
    return dict(unique_predicted_ids=len(tracks), predictions=int(tracks.observed.sum()),
                median_length=tracks.observed.median(), mean_span_coverage=tracks.coverage.mean(),
                short_ids=int((tracks.observed < FPS).sum()), never_matched_ids=len(never),
                never_matched_boxes=int(never.observed.sum()), persistent_false_ids=int((never.observed >= FPS).sum()),
                mixed_gt_ids=int((tracks.gt_ids > 1).sum()), reciprocal_exchanges=len(swaps),
                switches_after_over_30_misses=int((switch & (gap > 30)).sum()),
                adjacent_switches=int((switch & adjacent).sum()), switches_after_gap=int((switch & ~adjacent).sum()))


def main():
    root = resolve_drive_root()
    if not root:
        raise SystemExit("Set FOOTVISION_DRIVE_ROOT")
    base = root/"experiments/demo_120s"
    csv = base/"tracking.csv"
    checkpoint = json.loads((base/"tracking_checkpoint.json").read_text())
    assert sha256(csv.read_bytes()).hexdigest() == checkpoint["csv_sha256"]
    config = yaml.safe_load(Path("configs/phase3_refinement.yaml").read_text())
    assert dict(tracker_type="bytetrack", **config["tracker"]) == checkpoint["stats"]["tracker_config"]
    txt = root/"datasets/mot/118575.txt"
    schema = pd.read_csv(txt, header=None)
    assert schema.shape == (132000, 10) and (schema.iloc[:,6:] == -1).all().all()
    assert not schema.duplicated([0,1]).any() and set(schema[0]) == set(range(6000))
    gt = load_mot_tracks(txt, START, STOP)
    frames = range(START, STOP)
    assert all(sorted(i for i, _ in gt[f]) == list(range(1,23)) for f in frames)
    roi = PitchROI.from_config(config["roi"])
    outside = sum(not roi.contains_foot((x+x2)/2,y2) for items in gt.values() for _, (x,y,x2,y2) in items)
    pred = pd.read_csv(csv)
    assert len(pred) == checkpoint["stats"]["total_track_rows"] and set(pred.frame_id) == set(frames)
    report = dict(match="118575", split="development", frames=[START,STOP], fps=FPS, iou=.5,
                  motp="mean(1-IoU)", hota="TrackEval mean over 0.05:0.05:0.95",
                  gt_outside_roi=outside, gt_sha256=sha256(txt.read_bytes()).hexdigest(),
                  versions={k:version(k) for k in ("ultralytics","motmetrics","trackeval","lap","pandas","numpy")},
                  B0_input=checkpoint, O1_input="geometry-sorted GT boxes only, score 1, no ROI, diagnostic")
    for name in ("B0", "O1"):
        if name == "O1":
            pred = oracle(gt, config["tracker"], frames)
        metrics, events = evaluate(gt, pred, START, STOP)
        boxes = schema.iloc[:, :6].copy()
        boxes.columns = ["FrameId", "OId", "x", "y", "w", "h"]
        aligned = events.merge(boxes, on=["FrameId","OId"], validate="many_to_one")
        assert len(aligned) == 66000
        metrics["miss_rate_by_height"] = {
            label: float((part.Type == "MISS").mean())
            for label, part in aligned.groupby(pd.cut(aligned.h, [0,39,59,79,1080],
                                                       labels=["<40","40-59","60-79","80+"]), observed=True)}
        metrics.update(describe(events, root/"experiments/phase6/error_analysis"/name))
        print(name, metrics, flush=True)
        report[name] = metrics
    (root/"reports/phase6_long_tracking_baseline.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()

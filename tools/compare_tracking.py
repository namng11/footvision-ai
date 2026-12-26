"""Render cropped review clips from saved replays without detection or label edits."""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

from tools.optimize_tracking import OUT, FPS, START, STOP, resolve_drive_root, load_mot_tracks
from src.evaluate_tracking import accumulate_frames


def cases(gt, data):
    """Use continuous CLEAR events for review; never use assignments to draw tracks."""
    acc, _ = accumulate_frames(gt, data.to_dict("records"), START, STOP)
    events = acc.events.reset_index()
    events = events[events.Type.isin(["MATCH","SWITCH","MISS","FP"])].copy()
    events.FrameId += START
    matches = events.dropna(subset=["OId","HId"])
    switches = matches.Type=="SWITCH"
    adjacent = matches.groupby("OId").FrameId.diff()==1
    previous = matches.groupby("OId").HId.shift()
    span = data.groupby("track_id").frame_id.agg(["min","max"])
    disjoint = switches & (previous.map(span["max"]) < matches.HId.map(span["min"]))
    pure = matches.groupby("HId").OId.nunique().eq(1)
    tracks = events.groupby("HId").OId.agg(["size","count","nunique"])
    false = tracks[tracks["count"]==0]
    report = dict(after_gap=int((switches & ~adjacent).sum()),
                  adjacent=int((switches & adjacent).sum()),
                  disjoint_switches=int(disjoint.sum()),
                  disjoint_single_gt=int((disjoint & previous.map(pure).eq(True)
                                           & matches.HId.map(pure).eq(True)).sum()),
                  mixed_ids=int((tracks["nunique"]>1).sum()),
                  longest_false=false["size"].nlargest(5).astype(int).tolist())
    for a,b,gid in [(2100,2225,None),(2100,2225,2),(2100,2225,20),(3769,4019,14),
                    (4325,4450,None),(4325,4450,22)]:
        part = events[events.FrameId.between(a,b-1)]
        if gid is not None:
            part = part[part.OId==gid]
        counts = part.Type.value_counts()
        row = {k:int(counts.get(k,0)) for k in ("MISS","SWITCH","FP","MATCH")}
        if gid is not None:
            row["ids"] = part.HId.dropna().unique().astype(int).tolist()
        report[f"{a}:{b}/{gid}"] = row
    return report


def render(names):
    root = resolve_drive_root()
    video = cv2.VideoCapture(str(root/"datasets/mot/clips/118575.mp4"))
    gt = load_mot_tracks(root/"datasets/mot/118575.txt", START, STOP)
    groups, details = {}, {}
    for n in names:
        data = pd.read_csv(OUT/f"{n}.csv")
        groups[n] = dict(tuple(data.groupby("frame_id")))
        details[n] = cases(gt,data)
    folder = root/"experiments/phase6/optimization/review"
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"cases.json").write_text(json.dumps(details,indent=2))
    print(details,flush=True)
    # Review crops only; all tracker inputs and evaluations cover the full panorama.
    for start, stop, x, y in [(2100,2225,470,160), (3744,4044,1620,35), (4325,4450,900,80)]:
        video.set(cv2.CAP_PROP_POS_FRAMES,start)
        dst = folder/f"review_{start}.mp4"
        writer = cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*"mp4v"),FPS,(1440,480*len(names)))
        assert writer.isOpened()
        for fid in range(start,stop):
            ok, frame = video.read()
            assert ok
            crop = cv2.resize(frame[y:y+240,x:x+720],(1440,480))
            panels = []
            for name, group in groups.items():
                im = crop.copy()
                for row in group[fid].itertuples():
                    a,b,c,d = [round(2*v) for v in (row.x1-x,row.y1-y,row.x2-x,row.y2-y)]
                    color = (40,225,255) if row.confidence<.5 else (60,255,120)
                    cv2.rectangle(im,(a,b),(c,d),color,1)
                    cv2.putText(im,str(row.track_id),(a,b-4),0,.5,color,1,cv2.LINE_AA)
                cv2.putText(im,f"{name} / {fid}",(10,30),0,.85,(255,255,255),2)
                panels.append(im)
            combined = np.vstack(panels)
            writer.write(combined)
            if fid in (start+5,(start+stop)//2,stop-6):
                cv2.imwrite(str(OUT/f"sample_{fid}.jpg"),combined)
        writer.release()
        check = cv2.VideoCapture(str(dst))
        assert check.get(cv2.CAP_PROP_FRAME_COUNT)==stop-start and check.read()[0]
        check.release()
    video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates",nargs="+")
    args = parser.parse_args()
    assert len(args.candidates)<=2
    render(["A",*args.candidates])

"""Framewise matching for detector/ROI/tracker attribution on the frozen cache."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.tiling import generate_tiles
from tools.long_tracking import runs
from tools.optimize_tracking import (START, STOP, FPS, SIZE, OUT, CFG, PitchROI,
                                     cache, resolve_drive_root, load_mot_tracks)


def match(gt, boxes):
    """Maximize number of valid pairs first, then summed IoU."""
    a = np.asarray(gt, float).reshape(-1,1,4)
    b = np.asarray(boxes, float).reshape(1,-1,4)
    inter = np.maximum(0, np.minimum(a[:,:,2:], b[:,:,2:])-np.maximum(a[:,:,:2], b[:,:,:2])).prod(2)
    area_a = (a[:,:,2:]-a[:,:,:2]).prod(2)
    area_b = (b[:,:,2:]-b[:,:,:2]).prod(2)
    iou = inter/(area_a+area_b-inter)
    rows, cols = linear_sum_assignment(np.where(iou>=.5, len(a)+1+iou, 0), maximize=True)
    pairs = {int(i):int(j) for i,j in zip(rows,cols) if iou[i,j]>=.5}
    return pairs, iou.max(axis=1, initial=0)


def rates(tp, n, total):
    return dict(tp=int(tp), fp=int(n-tp), fn=int(total-tp), precision=tp/n, recall=tp/total,
                f1=2*tp/(n+total))


def switch_gaps(data, events):
    """Join post-ROI frame matches to the missed intervals preceding CLEAR switches."""
    joined = events.dropna(subset=["OId"]).merge(data, left_on=["FrameId","OId"],
                                                  right_on=["frame","gt"], validate="one_to_one")
    joined = joined.sort_values(["OId","FrameId"])
    joined["run"] = joined.Type.ne("MISS").groupby(joined.OId).cumsum()
    switches = joined[joined.Type=="SWITCH"].copy()
    switches["run"] -= 1
    gaps = joined[joined.Type=="MISS"].groupby(["OId","run"]).post.agg(["size","sum"])
    prior = switches.join(gaps,on=["OId","run"])
    return dict(after_gap=int(prior["size"].count()), any_tp=int((prior["sum"]>0).sum()),
                continuous_tp=int((prior["size"]==prior["sum"]).sum()))


def analyze(root):
    raw, manifest = cache(root, pre=True)
    roi = PitchROI.from_config(CFG["roi"])
    gt = load_mot_tracks(root/"datasets/mot/118575.txt", START, STOP)
    pred = pd.read_csv(OUT/"A.csv")
    tracks = dict(tuple(pred.groupby("frame_id")))
    edges = sorted({x for t in generate_tiles(*SIZE) for x in (t.x1,t.x2) if 0<x<SIZE[0]})
    stages = ["pre","post","active"]
    scores = {s:{"TP":[],"FP":[]} for s in stages}
    records = []
    for f,items in gt.items():
        det = raw[f]
        post = [d for d in det if roi.contains_foot((d.x1+d.x2)/2, d.y2)]
        active = list(tracks[f].itertuples())
        emitted = {t.detection_idx:t.track_id for t in active}
        targets = [box for _,box in items]
        rows = []
        for gid, (x,y,r,b) in items:
            rows.append(dict(frame=f, gt=gid, height=b-y, edge=min(abs((x+r)/2-z) for z in edges)))
        for stage, group in zip(stages,[det,post,active]):
            pairs, best = match(targets, [(d.x1,d.y1,d.x2,d.y2) for d in group])
            tp = set(pairs.values())
            for j,d in enumerate(group):
                scores[stage]["TP" if j in tp else "FP"].append(d.confidence)
            for i,row in enumerate(rows):
                row[stage] = i in pairs
                row[stage+"_iou"] = best[i]
                if stage=="post":
                    row["emitted"] = pairs.get(i) in emitted
                    row["score"] = post[pairs[i]].confidence if i in pairs else np.nan
        records.extend(rows)
    data = pd.DataFrame(records).sort_values(["gt","frame"])
    data.to_csv(OUT/"attribution.csv",index=False)
    lost = data[data.post & ~data.active]
    result = dict(fingerprint=manifest["fingerprint"], roi_lost=int((data.pre & ~data.post).sum()),
                  roi_gained=int((~data.pre & data.post).sum()), post_lost=len(lost),
                  lost_emitted=int(lost.emitted.sum()), lost_low=int((lost.score<.5).sum()),
                  active_gained=int((~data.post & data.active).sum()), edges=edges)
    for s in stages:
        tp,fp = scores[s]["TP"],scores[s]["FP"]
        gaps = [n for _,part in data.groupby("gt") for n in runs(~part[s])]
        miss = data[~data[s]][s+"_iou"]
        result[s] = dict(**rates(len(tp),len(tp)+len(fp),len(data)),
                         recall_height=data.groupby(pd.cut(data.height,[0,39,59,79,1080],
                             labels=["<40","40-59","60-79","80+"]), observed=True)[s].mean().to_dict(),
                         near_edge=data[data.edge<=20][s].mean(), far_edge=data[data.edge>20][s].mean(),
                         no_overlap=int((miss==0).sum()), partial=int(((miss>0)&(miss<.5)).sum()),
                         competition=int((miss>=.5).sum()), gaps=len(gaps), gap_p50_p90_max=np.percentile(gaps,[50,90,100]).tolist(),
                         gaps_over_30=sum(n>30 for n in gaps),
                         confidence_p10_p50_p90={k:np.percentile(v,[10,50,90]).tolist() for k,v in scores[s].items()})
    result["edge_count"] = int((data.edge<=20).sum())
    result["within_5px_recall"] = data[data.edge<=5].post.mean()
    events = pd.read_csv(root/"experiments/phase6/error_analysis/B0/events.csv")
    result["switch_gaps"] = switch_gaps(data, events)
    result["windows"] = {}
    for start,end,gid in [(2100,2225,None),(3769,4019,14),(4325,4450,None)]:
        group = data[data.frame.between(start,end-1)]
        if gid:
            group = group[group["gt"]==gid]
        result["windows"][str(start)] = dict(total=len(group), **group[stages].sum().to_dict())
    return result


if __name__ == "__main__":
    result = analyze(resolve_drive_root())
    (OUT/"attribution.json").write_text(json.dumps(result,indent=2))
    print(result)

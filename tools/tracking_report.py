"""Publish development metrics and review tables only to the private project drive."""
import argparse
from importlib.metadata import version
import json

import pandas as pd

from tools.optimize_tracking import BASE, OUT, resolve_drive_root


def summarize(experiments):
    table = pd.DataFrame([row for trial in experiments for row in trial["scores"]])
    full = table[table.num_frames==3000].set_index("name").copy()
    windows = table[table.num_frames==750].copy()
    base = full.loc["A"]
    for metric in ("idf1", "HOTA", "AssA", "num_switches", "num_fragmentations"):
        ref = windows[windows.name=="A"].set_index("start")[metric]
        windows[metric+"_delta"] = windows[metric] - windows.start.map(ref)
        full[metric+"_wins"] = (windows[metric+"_delta"] *
                               (-1 if metric.startswith("num_") else 1) > 0).groupby(windows.name).sum()
    full["guard"] = ((full.num_false_positives<=base.num_false_positives) &
                     (full.num_misses<=base.num_misses*1.05))
    full["identity_score"] = full[["idf1","HOTA","AssA"]].mean(axis=1)
    return full.sort_values("identity_score", ascending=False), windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", help="Selected replay name")
    args = parser.parse_args()
    experiments = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem!="attribution"]
    full, windows = summarize(experiments)
    print(full[["idf1","HOTA","AssA","DetA","mota","num_switches","num_fragmentations",
                "num_false_positives","num_misses","ids","never_matched_boxes","idf1_wins",
                "HOTA_wins","guard"]].round(4).to_string())
    if args.publish:
        from tools.optimize_tracking import SINGLE, COMBINED, MIDPOINT
        expected = SINGLE | COMBINED | MIDPOINT
        attr = json.loads((OUT/"attribution.json").read_text())
        assert set(full.index)==set(expected) and len(windows)==4*len(full)
        for trial in experiments:
            assert trial["fingerprint"] == attr["fingerprint"]
            assert trial["config"] == BASE | expected[trial["name"]]
        assert args.publish in expected
        root = resolve_drive_root()
        path = root/"experiments/phase6/optimization"
        path.mkdir(parents=True,exist_ok=True)
        full.to_csv(path/"full.csv")
        windows.to_csv(path/"windows.csv",index=False)
        for file in ("attribution.csv","attribution.json"):
            (path/file).write_bytes((OUT/file).read_bytes())
        manifest, = (root/"experiments/phase6/detection_cache").glob("*/manifest.json")
        verified = json.loads(manifest.read_text())
        assert verified["fingerprint"] == attr["fingerprint"]
        report = dict(match="118575", split="development", frames=[1500,4500], fps=25,
                      iou=.5, hota="mean 0.05 to 0.95", motp="mean 1-IoU",
                      versions={k:version(k) for k in ("ultralytics","motmetrics","trackeval","lap")},
                      selected=args.publish, runtime="CPU wrapper update wall seconds under variable load",
                      windows="continuous tracker; evaluator restarts every 750 frames",
                      cache=verified, review=json.loads((path/"review/cases.json").read_text()),
                      experiments=experiments, attribution=attr)
        (root/"reports/phase6_tracking_optimization.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()

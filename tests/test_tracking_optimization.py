"""Synthetic, frame-level diagnostics and parameter contracts."""
import pandas as pd
import pytest
import yaml
from pathlib import Path

from src.tracker import ByteTrackWrapper
from tools.detection_attribution import match, rates, switch_gaps
from tools.long_tracking import Detection, SIZE
from tools.optimize_tracking import BASE, CFG, SINGLE, COMBINED, MIDPOINT, combine
from tools.tracking_report import summarize


def test_cardinality_precedes_iou():
    # Taking the perfect first pair greedily would lose the second match.
    a, b, c = (10,0,20,10), (13,0,23,10), (7,0,17,10)
    pairs, _ = match([a,b], [a,c])
    assert pairs == {0:1, 1:0}
    assert match([a], [])[0] == {}
    assert len(match([a,a],[a])[0]) == 1
    assert rates(1,2,3)["f1"] == .4


def test_gate_inclusive():
    assert match([(0,0,10,10)], [(0,0,5,10)])[0] == {0:0}
    assert not match([(0,0,10,10)], [(0,0,4,10)])[0]


def test_birth_needs_both_thresholds():
    d = Detection(1500,60,0,"player",.47,10,10,40,70)
    cfg = BASE | SINGLE["N45"]
    assert not ByteTrackWrapper(**cfg).update([d],1500,60,SIZE)
    assert ByteTrackWrapper(**(cfg | SINGLE["H40"])).update([d],1500,60,SIZE)


def test_isolated_sweep():
    assert all(len(delta)==1 for name,delta in SINGLE.items() if name!="A")
    assert BASE["track_low_thresh"] == .1
    configs = [tuple(sorted((BASE | delta).items())) for delta in (SINGLE | COMBINED | MIDPOINT).values()]
    assert 20 <= len(set(configs)) == len(configs) <= 30
    with pytest.raises(ValueError):
        combine("B60+B90")


def test_switch_gaps_exclude_adjacent_switches():
    events = pd.DataFrame(dict(FrameId=range(7), OId=1,
                               Type=["MATCH","SWITCH","MISS","MISS","SWITCH","MISS","SWITCH"]))
    data = pd.DataFrame(dict(frame=range(7), gt=1, post=[True,True,False,True,False,True,True]))
    assert switch_gaps(data, events) == dict(after_gap=2, any_tp=2, continuous_tp=1)


def test_window_comparison_and_guard():
    def scores(name, gain, misses):
        return {"scores":[dict(name=name, start=i, num_frames=n, idf1=.5+gain, HOTA=.4+gain,
                              AssA=.3, num_switches=5, num_fragmentations=10,
                              num_false_positives=100, num_misses=misses)
                          for i,n in [(0,3000),(0,750),(750,750),(1500,750),(2250,750)]]}
    full, windows = summarize([scores("A",0,100), scores("test",.02,106)])
    assert len(windows)==8 and full.loc["test","idf1_wins"]==4
    assert not full.loc["test","guard"]


def test_opt_in_config_matches_replay():
    config = yaml.safe_load(Path("configs/phase6_optimized.yaml").read_text())
    assert config["tracker"] == BASE | MIDPOINT["M90+N60"]
    for section in ("model", "slicing", "team", "roi", "pitch"):
        assert config[section] == CFG[section]

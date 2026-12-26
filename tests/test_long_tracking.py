"""Synthetic fixtures for association diagnostics."""
from dataclasses import replace

import pandas as pd
import pytest

from src.evaluate_tracking import evaluate_tracking, load_mot_tracks
from src.tracker import ByteTrackWrapper
from tools.long_tracking import SIZE, evaluate, oracle, oracle_inputs, runs


A, B = (10, 20, 30, 60), (100, 20, 120, 60)


def test_absolute_frame_alignment_and_empty_prediction(tmp_path):
    txt = tmp_path / "gt.txt"
    txt.write_text("".join(f"{i},15,10,20,20,40,-1,-1,-1,-1\n" for i in range(9, 14)))
    gt = load_mot_tracks(txt, 10, 13)
    assert list(gt) == [10, 11, 12] and gt[10] == [(15, A)]
    pred = oracle(gt, {}, range(10, 13)).drop(1)
    metrics, events = evaluate(gt, pred, 10, 13)
    assert metrics["num_frames"] == 3 and metrics["num_misses"] == 1
    assert metrics["num_fragmentations"] == 1
    assert metrics["misses_without_overlap"] == 1
    # Historical field measures prediction presence, not whether the tracker advanced.
    legacy = evaluate_tracking(gt, pred.to_dict("records"), 10, 13)
    assert not legacy["frame_continuity_ok"] and legacy["num_frames"] == 3
    assert events.loc[events.Type == "MISS", "FrameId"].tolist() == [11]
    with pytest.raises(ValueError, match="timeline"):
        evaluate(gt, pred.assign(timestamp=0), 10, 13)


def test_no_identity_leakage():
    frames = range(3)
    gt = {i: [(888, B), (555, A)] for i in frames}
    permuted = {i: [(10+i, A), (1+i, B)] for i in frames}
    p = oracle(gt, {}, frames)
    pd.testing.assert_frame_equal(p, oracle(permuted, {}, frames))
    assert p.track_id.tolist() == [1, 2]*3
    assert p.confidence.eq(1.).all()
    metrics, _ = evaluate(gt, p, 0, 3)
    assert metrics["HOTA"] == metrics["idf1"] == 1


def test_one_to_one_and_duplicate_guard():
    pred = oracle({0: [(1, A)]}, {}, range(1))
    gt = {0: [(1, A), (2, A)]}
    metrics, _ = evaluate(gt, pred, 0, 1)
    assert metrics["num_misses"] == 1
    assert metrics["misses_with_competing_box"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(gt, pd.concat([pred, pred]), 0, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate({0: [(1, A), (1, B)]}, pred, 0, 1)


def test_switch_vs_fragment_and_unmatched_edges():
    gt = {i: [(1, A)] for i in range(3)}
    pred = oracle(gt, {}, range(3))
    pred.loc[2, "track_id"] = 5
    metrics, _ = evaluate(gt, pred, 0, 3)
    assert metrics["num_switches"] == 1 and metrics["num_fragmentations"] == 0
    assert runs([True, True, False, True]) == [2, 1]


def test_full_detection_index_after_score_split_and_lost_state():
    t = ByteTrackWrapper()
    a, b = oracle_inputs([A, B], 0)
    first = t.update([a], 0, 0, SIZE)[0]
    low = replace(a, confidence=.3)
    second = t.update([b, low], 1, .04, SIZE)[0]
    assert second.track_id == first.track_id and second.detection_idx == 1
    assert not t.update([], 2, .08, SIZE)
    assert not t.update([low], 3, .12, SIZE)
    assert t.update([a], 4, .16, SIZE)[0].track_id == first.track_id
    for i in range(5, 38):
        t.update([], i, i/25, SIZE)
    assert not t.tracker.lost_stracks
    assert not t.update([a], 38, 38/25, SIZE)
    assert t.update([a], 39, 39/25, SIZE)[0].track_id != first.track_id

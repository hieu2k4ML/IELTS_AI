import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import round_half_array
from evaluation.run_eval import (
    apply_rules_to_frame,
    bootstrap_ci,
    errors_by_band,
    finalise,
    select_per_criterion,
)
from evaluation.writing_relevance import classify_topic, second_half
from scoring.aggregator import round_half
from scoring.calibration import CalibrationSuite


def test_round_half_array_matches_scalar_rule():
    values = np.linspace(-1, 10, 441)
    assert round_half_array(values).tolist() == [round_half(v) for v in values]


def test_finalise_rounds_criteria_before_overall():
    raw = pd.DataFrame({"tr": [6.1], "cc": [6.6], "lr": [7.0], "gr": [7.4]})
    assert finalise(raw).iloc[0].to_dict() == {
        "tr": 6.0, "cc": 6.5, "lr": 7.0, "gr": 7.5, "overall": 7.0}


def test_finalise_applies_calibration():
    x = np.linspace(4, 9, 50)
    suite = CalibrationSuite().fit(
        {c: x for c in ("tr", "cc", "lr", "gr")},
        {c: np.clip(x - 1, 4, 9) for c in ("tr", "cc", "lr", "gr")}, context="task2")
    raw = pd.DataFrame({c: [7.0] for c in ("tr", "cc", "lr", "gr")})
    assert finalise(raw, suite).overall[0] == 6.0


def test_errors_by_band_sign_and_counts():
    rows = errors_by_band(pd.Series([4.0, 4.5, 8.0]), pd.Series([6.0, 6.5, 7.0]))
    low, high = rows
    assert (low["band"], low["n"], low["bias"], low["over_by_1"]) == ("≤ 4.5", 2, 2.0, 1.0)
    assert (high["n"], high["bias"], high["under_by_1"]) == (1, -1.0, 1.0)


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    true = pd.DataFrame({"overall": rng.integers(8, 19, 300) / 2, "group": np.repeat(range(30), 10)})
    pred = pd.DataFrame({"overall": round_half_array(true.overall + rng.normal(0, 0.7, 300))})
    lo, hi = bootstrap_ci(true, pred)["mae"]
    assert lo < float((true.overall - pred.overall).abs().mean()) < hi
    assert hi - lo == pytest.approx(0, abs=0.3)


def test_classify_topic_and_second_half():
    assert second_half("a b c d") == "c d"
    assert classify_topic(0.75, 0.90, 250) == "off_topic"
    assert classify_topic(0.86, 0.75, 250) == "partial"
    assert classify_topic(0.86, 0.75, 60) == "on_topic"
    assert classify_topic(0.86, 0.82, 250) == "on_topic"


def test_apply_rules_to_frame_caps_short_and_off_topic():
    words = " ".join(f"w{i}" for i in range(150))
    df = pd.DataFrame({"sample_id": ["s1", "s2", "s3"], "essay": [words, "short essay", words]})
    pred = pd.DataFrame({
        "tr": [7.0, 7.0, 7.0], "cc": [7.0, 7.0, 7.0],
        "lr": [7.0, 7.0, 7.0], "gr": [7.0, 7.0, 7.0], "overall": [7.0, 7.0, 7.0],
    })
    rel = {
        "sample_id": ["s1", "s2", "s3"],
        "whole": [0.75, 0.90, 0.88],
        "second_half": [0.75, 0.90, 0.74],
    }
    adj, counts = apply_rules_to_frame(df, pred, rel)
    assert adj.iloc[0].to_dict() == {"tr": 4.0, "cc": 4.0, "lr": 4.0, "gr": 4.0, "overall": 4.0}
    assert adj.iloc[1].to_dict() == {"tr": 4.0, "cc": 4.0, "lr": 7.0, "gr": 7.0, "overall": 5.5}
    assert adj.iloc[2].to_dict() == {"tr": 5.5, "cc": 7.0, "lr": 7.0, "gr": 7.0, "overall": 6.5}
    assert counts == {"off_topic_essay": 1, "word_count": 1, "partial_task_response": 1}


def test_select_per_criterion_uses_val_only(monkeypatch):
    val = pd.DataFrame({
        "tr": [4.0, 6.0, 8.0], "cc": [4.0, 6.0, 8.0],
        "lr": [4.0, 6.0, 8.0], "gr": [4.0, 6.0, 8.0],
    })
    preds = {
        "a": pd.DataFrame({"tr": [4.0, 6.0, 8.0], "cc": [8.0, 6.0, 4.0],
                           "lr": [4.0, 6.0, 8.0], "gr": [8.0, 6.0, 4.0]}),
        "b": pd.DataFrame({"tr": [8.0, 6.0, 4.0], "cc": [4.0, 6.0, 8.0],
                           "lr": [8.0, 6.0, 4.0], "gr": [4.0, 6.0, 8.0]}),
    }
    monkeypatch.setattr("evaluation.run_eval.load_predictions", lambda m, s: preds[m])
    suites = {
        m: CalibrationSuite().fit(
            {c: np.linspace(4, 8, 3) for c in ("tr", "cc", "lr", "gr")},
            {c: np.linspace(4, 8, 3) for c in ("tr", "cc", "lr", "gr")}, context="task2")
        for m in ("a", "b")
    }
    sel = select_per_criterion(val, suites, ["a", "b"])
    assert {c: sel[c]["model"] for c in ("tr", "cc", "lr", "gr")} == {
        "tr": "a", "cc": "b", "lr": "a", "gr": "b"}

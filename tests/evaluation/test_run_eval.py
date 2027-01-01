import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import round_half_array
from evaluation.run_eval import bootstrap_ci, errors_by_band, finalise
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

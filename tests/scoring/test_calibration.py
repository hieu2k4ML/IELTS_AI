"""Tests for evaluation metrics."""
import pytest
import numpy as np
from evaluation.metrics import (
    quadratic_weighted_kappa,
    mae,
    rmse,
    pearson_r,
    band_accuracy,
    full_evaluation_report,
    to_integer_bands,
)


class TestQWK:
    def test_perfect_agreement(self):
        y = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
        assert quadratic_weighted_kappa(y, y, 0, 18) == pytest.approx(1.0, abs=1e-6)

    def test_worst_possible(self):
        # When y_true is all the same value, E_ij collapses to the same
        # structure as the confusion matrix → QWK = 0 (degenerate case).
        # A true worst-case requires diversity in y_true.
        y_true = np.array([0, 0, 0, 0, 0, 18, 18, 18, 18, 18], dtype=int)
        y_pred = np.array([18, 18, 18, 18, 18, 0, 0, 0, 0, 0], dtype=int)
        qwk = quadratic_weighted_kappa(y_true, y_pred, 0, 18)
        assert qwk < 0  # worst agreement → negative QWK

    def test_moderate_agreement(self):
        y_true = np.array([10, 12, 14, 12, 10, 12, 14, 12, 10, 12])
        y_pred = np.array([10, 12, 14, 14, 10, 12, 12, 12, 12, 12])
        qwk = quadratic_weighted_kappa(y_true, y_pred, 0, 18)
        assert 0.5 < qwk < 1.0

    def test_clip_out_of_range(self):
        y_true = np.array([5, 5, 5])
        y_pred = np.array([20, -5, 5])  # out-of-range values
        # Should not raise
        qwk = quadratic_weighted_kappa(y_true, y_pred, 0, 18)
        assert isinstance(qwk, float)


class TestMAE:
    def test_zero_error(self):
        y = np.array([6.0, 7.0, 8.0])
        assert mae(y, y) == pytest.approx(0.0, abs=1e-9)

    def test_known_error(self):
        y_true = np.array([6.0, 7.0, 8.0])
        y_pred = np.array([5.0, 7.0, 9.0])
        assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0, abs=1e-6)


class TestBandAccuracy:
    def test_all_within_half_band(self):
        y_true = np.array([6.0, 7.0, 8.0])
        y_pred = np.array([6.0, 6.5, 8.0])  # all within ±0.5
        assert band_accuracy(y_true, y_pred, 0.5) == pytest.approx(1.0, abs=1e-6)

    def test_some_outside_half_band(self):
        y_true = np.array([6.0, 7.0, 8.0, 9.0])
        y_pred = np.array([6.0, 8.0, 8.0, 9.0])  # 7→8 is 1.0 off
        assert band_accuracy(y_true, y_pred, 0.5) == pytest.approx(0.75, abs=1e-6)

    def test_all_within_one_band(self):
        y_true = np.array([6.0, 7.0, 8.0, 9.0])
        y_pred = np.array([5.0, 6.5, 7.5, 8.5])  # all within ±1.0
        assert band_accuracy(y_true, y_pred, 1.0) == pytest.approx(1.0, abs=1e-6)


class TestFullReport:
    def test_report_has_all_keys(self):
        y = np.array([5.0, 6.0, 7.0, 8.0, 9.0] * 4)
        report = full_evaluation_report(y, y, criterion_name="tr")
        assert "tr_qwk" in report
        assert "tr_pearson" in report
        assert "tr_mae" in report
        assert "tr_rmse" in report
        assert "tr_acc_05" in report
        assert "tr_acc_10" in report

    def test_perfect_prediction_metrics(self):
        y = np.array([5.0, 6.0, 7.0, 8.0, 9.0] * 4)
        report = full_evaluation_report(y, y, criterion_name="overall")
        assert report["overall_qwk"] == pytest.approx(1.0, abs=1e-3)
        assert report["overall_mae"] == pytest.approx(0.0, abs=1e-6)
        assert report["overall_acc_05"] == pytest.approx(1.0, abs=1e-6)

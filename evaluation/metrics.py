"""
Evaluation Metrics for IELTS AES.

Primary metric: QWK (Quadratic Weighted Kappa)
Supporting:     Pearson r, MAE, RMSE, band accuracy ±0.5 / ±1.0
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr


def quadratic_weighted_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_rating: int = 0,
    max_rating: int = 18,
) -> float:
    """
    Compute Quadratic Weighted Kappa (QWK).

    Inputs should be integer-encoded ratings.
    For IELTS 0.5-step bands, multiply by 2 to get integers 0..18.

    Args:
        y_true: ground-truth integer ratings [N]
        y_pred: predicted integer ratings    [N]
        min_rating: minimum possible rating
        max_rating: maximum possible rating

    Returns:
        QWK score in [-1, 1]
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_pred = np.clip(y_pred, min_rating, max_rating)
    y_true = np.clip(y_true, min_rating, max_rating)

    n = max_rating - min_rating + 1
    conf_mat = np.zeros((n, n), dtype=float)

    for a, p in zip(y_true, y_pred):
        conf_mat[a - min_rating][p - min_rating] += 1

    num_scored = float(len(y_true))

    # Weight matrix
    weights = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            weights[i][j] = float((i - j) ** 2) / float((n - 1) ** 2)

    hist_true = np.sum(conf_mat, axis=1)
    hist_pred = np.sum(conf_mat, axis=0)

    E = np.outer(hist_true, hist_pred) / num_scored

    num = (weights * conf_mat).sum()
    den = (weights * E).sum()

    return float(1.0 - num / max(den, 1e-10))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Square Error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation coefficient."""
    r, _ = pearsonr(np.asarray(y_true), np.asarray(y_pred))
    return float(r)


def band_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tolerance: float = 0.5,
) -> float:
    """
    Fraction of predictions within ±tolerance bands of true score.

    Args:
        tolerance: 0.5 for ±0.5 band, 1.0 for ±1.0 band

    Returns:
        accuracy in [0, 1]
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred) <= tolerance + 1e-6))


def to_integer_bands(scores: np.ndarray) -> np.ndarray:
    """Convert continuous scores to integer-encoded 0.5-step bands (×2)."""
    return np.round(np.asarray(scores) * 2).astype(int)


def round_half_array(scores: np.ndarray) -> np.ndarray:
    """IELTS rounding to the nearest half band (ties up); same rule as scoring.round_half."""
    return np.floor(np.clip(np.asarray(scores, dtype=float), 0.0, 9.0) * 2 + 0.5) / 2


def full_evaluation_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    criterion_name: str = "overall",
) -> dict[str, float]:
    """
    Compute all metrics for a single criterion or overall score.

    Returns:
        dict with keys: qwk, pearson_r, mae, rmse, acc_05, acc_10
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    y_true_int = to_integer_bands(y_true)
    y_pred_int = to_integer_bands(y_pred)

    return {
        f"{criterion_name}_qwk": quadratic_weighted_kappa(y_true_int, y_pred_int, 0, 18),
        f"{criterion_name}_pearson": pearson_r(y_true, y_pred),
        f"{criterion_name}_mae": mae(y_true, y_pred),
        f"{criterion_name}_rmse": rmse(y_true, y_pred),
        f"{criterion_name}_acc_05": band_accuracy(y_true, y_pred, 0.5),
        f"{criterion_name}_acc_10": band_accuracy(y_true, y_pred, 1.0),
    }


def multi_criterion_report(
    y_true_dict: dict[str, np.ndarray],
    y_pred_dict: dict[str, np.ndarray],
) -> dict[str, float]:
    """
    Compute full evaluation for multiple criteria.

    Args:
        y_true_dict: {"tr": [...], "cc": [...], ...}
        y_pred_dict: {"tr": [...], "cc": [...], ...}

    Returns:
        flat dict with all metric keys
    """
    all_metrics: dict[str, float] = {}
    all_true, all_pred = [], []

    for c in y_true_dict:
        metrics = full_evaluation_report(y_true_dict[c], y_pred_dict[c], criterion_name=c)
        all_metrics.update(metrics)
        all_true.extend(y_true_dict[c])
        all_pred.extend(y_pred_dict[c])

    # Overall (pooled across criteria)
    overall = full_evaluation_report(
        np.array(all_true), np.array(all_pred), criterion_name="overall_pooled"
    )
    all_metrics.update(overall)
    return all_metrics

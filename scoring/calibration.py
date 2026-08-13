"""
Calibration: per-criterion isotonic regression (or Platt scaling) to map
raw model scores to the human-grader band distribution.

Calibration is fit on a held-out validation set AFTER model training is done,
and must be re-fit if the model is retrained.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)

CRITERIA_WRITING = ("tr", "cc", "lr", "gr")
CRITERIA_SPEAKING = ("pr", "fc", "lr", "gr")


@dataclass
class CalibrationConfig:
    method: Literal["isotonic", "platt"] = "isotonic"
    # Whether to fit separate calibrators per task/part
    per_task: bool = True
    clip_min: float = 0.0
    clip_max: float = 9.0


class CriterionCalibrator:
    """
    Calibrates raw model outputs for one criterion using isotonic regression.

    Isotonic regression is monotone → preserves score ordering.
    Fit on (raw_score, human_score) pairs from validation set.
    """

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        self._model: IsotonicRegression | None = None

    def fit(self, raw_scores: np.ndarray, human_scores: np.ndarray) -> "CriterionCalibrator":
        """
        Fit calibrator.

        Args:
            raw_scores:   uncalibrated model predictions [N]
            human_scores: ground-truth human scores      [N]
        """
        self._model = IsotonicRegression(
            out_of_bounds="clip",
            y_min=self.config.clip_min,
            y_max=self.config.clip_max,
        )
        self._model.fit(raw_scores, human_scores)
        logger.debug("Calibrator fit on %d samples.", len(raw_scores))
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        """Apply calibration to raw scores."""
        if self._model is None:
            raise RuntimeError("Calibrator not fit. Call fit() first.")
        return np.clip(
            self._model.predict(raw_scores),
            self.config.clip_min,
            self.config.clip_max,
        )

    def fit_transform(
        self, raw_scores: np.ndarray, human_scores: np.ndarray
    ) -> np.ndarray:
        return self.fit(raw_scores, human_scores).transform(raw_scores)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self._model, f)

    @classmethod
    def load(cls, path: str, config: CalibrationConfig | None = None) -> "CriterionCalibrator":
        cal = cls(config)
        with open(path, "rb") as f:
            cal._model = pickle.load(f)
        return cal


class CalibrationSuite:
    """
    Manages a set of per-criterion calibrators, optionally per task/part.

    Key: f"{criterion}_{task_or_part}"  e.g. "tr_task2", "pr_part3"
         or just "{criterion}" if per_task=False
    """

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        self._calibrators: dict[str, CriterionCalibrator] = {}

    def _key(self, criterion: str, context: str | None) -> str:
        if self.config.per_task and context:
            return f"{criterion}_{context}"
        return criterion

    def fit(
        self,
        raw_scores: dict[str, np.ndarray],
        human_scores: dict[str, np.ndarray],
        context: str | None = None,
    ) -> "CalibrationSuite":
        """
        Fit calibrators for all criteria.

        Args:
            raw_scores:   dict criterion → raw predictions [N]
            human_scores: dict criterion → human labels    [N]
            context:      e.g. "task2", "part3" (for per_task calibration)
        """
        for c in raw_scores:
            key = self._key(c, context)
            cal = CriterionCalibrator(self.config)
            cal.fit(raw_scores[c], human_scores[c])
            self._calibrators[key] = cal
        return self

    def transform(
        self,
        raw_scores: dict[str, np.ndarray],
        context: str | None = None,
    ) -> dict[str, np.ndarray]:
        """Apply calibration to all criteria."""
        calibrated: dict[str, np.ndarray] = {}
        for c, scores in raw_scores.items():
            key = self._key(c, context)
            if key in self._calibrators:
                calibrated[c] = self._calibrators[key].transform(scores)
            else:
                logger.warning("No calibrator for key '%s', using raw scores.", key)
                calibrated[c] = scores
        return calibrated

    def save(self, directory: str) -> None:
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        for key, cal in self._calibrators.items():
            cal.save(str(p / f"{key}_calibrator.pkl"))

    @classmethod
    def load(cls, directory: str, config: CalibrationConfig | None = None) -> "CalibrationSuite":
        suite = cls(config)
        p = Path(directory)
        for pkl in p.glob("*_calibrator.pkl"):
            key = pkl.stem.replace("_calibrator", "")
            suite._calibrators[key] = CriterionCalibrator.load(str(pkl), config)
        return suite

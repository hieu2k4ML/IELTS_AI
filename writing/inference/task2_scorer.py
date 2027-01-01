"""
Task 2 scorer used by the API: the model selected by evaluation.run_eval, its calibration and
the safety rules, in the same order as in the published evaluation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from evaluation.predictions import ENSEMBLE_MEMBERS
from evaluation.run_eval import CALIBRATION_DIR, finalise
from scoring.aggregator import round_half
from scoring.calibration import CalibrationSuite
from scoring.safety_rules import RepetitionCapRule, SafetyRuleEngine, TooShortWritingRule
from speaking.features.speech_features import SpeechFeatureExtractor

CRITERIA = ("tr", "cc", "lr", "gr")
BASELINE_DIR = Path("checkpoints/writing_baselines")
T5_DIR = Path("checkpoints/writing_t5/best")


class RawModel(Protocol):
    """Anything that maps a prompt/essay frame to [N, 4] raw criterion scores."""

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class Task2Score:
    criteria: dict[str, float]
    overall: float
    word_count: int
    model: str
    applied_rules: list[str] = field(default_factory=list)


class _T5Model:
    def __init__(self, path: Path) -> None:
        from writing.model.t5_scorer import T5WritingScorer

        self.scorer = T5WritingScorer.load(str(path))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        scores = self.scorer.score_batch(X.prompt.tolist(), X.essay.tolist(), ["task2"] * len(X))
        return np.column_stack([scores[c] for c in CRITERIA])


class _Ensemble:
    def __init__(self, members: list[RawModel]) -> None:
        self.members = members

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([np.clip(m.predict(X), 0, 9) for m in self.members], axis=0)


def load_model(name: str) -> RawModel:
    if name == "ensemble":
        return _Ensemble([load_model(m) for m in ENSEMBLE_MEMBERS])
    if name == "t5":
        return _T5Model(T5_DIR)
    import joblib

    return joblib.load(BASELINE_DIR / f"{name}.joblib")


class Task2Scorer:
    def __init__(self, model: RawModel, name: str, calibration: CalibrationSuite | None) -> None:
        self.model, self.name, self.calibration = model, name, calibration
        # Off-topic rules need the DeBERTa indicators, which have no trained weights yet
        self.rules = SafetyRuleEngine([TooShortWritingRule(), RepetitionCapRule()])

    @classmethod
    def load_shipped(cls) -> Task2Scorer:
        manifest = CALIBRATION_DIR / "shipped.json"
        if not manifest.exists():
            raise FileNotFoundError(
                f"{manifest} not found. Train and evaluate first (see README, Writing Task 2).")
        shipped = json.loads(manifest.read_text())
        name = shipped["model"]
        suite = CalibrationSuite.load(str(CALIBRATION_DIR)) if shipped["calibrated"] else None
        return cls(load_model(name), name, suite)

    def score(self, prompt: str, essay: str) -> Task2Score:
        raw = np.clip(self.model.predict(pd.DataFrame({"prompt": [prompt], "essay": [essay]})), 0, 9)
        bands = finalise(pd.DataFrame(raw, columns=list(CRITERIA)), self.calibration).iloc[0]
        metadata = {
            "word_count": len(essay.split()),
            "repetition_ratio": SpeechFeatureExtractor().extract(essay)["repetition_ratio"],
        }
        criteria, applied = self.rules.apply({c: float(bands[c]) for c in CRITERIA}, metadata)
        return Task2Score(
            criteria=criteria,
            overall=round_half(sum(criteria.values()) / len(criteria)),
            word_count=metadata["word_count"],
            model=self.name + ("+isotonic" if self.calibration else ""),
            applied_rules=applied,
        )

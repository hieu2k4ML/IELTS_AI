"""
Task 2 scorer used by the API: the model(s) selected by evaluation.run_eval, calibration and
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
from evaluation.run_eval import CALIBRATION_DIR, apply_safety_rules, finalise
from evaluation.writing_relevance import classify_topic, second_half
from scoring.aggregator import round_half
from scoring.calibration import CalibrationSuite
from scoring.safety_rules import DEFAULT_WRITING_RULES, SafetyRuleEngine
from speaking.features.speech_features import SpeechFeatureExtractor
from speaking.language.relevance import RelevanceModel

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


class _PerCriterionModel:
    """Combines different models per criterion while loading each base model only once."""

    def __init__(self, selection: dict[str, dict], cache: dict[str, RawModel]) -> None:
        self.selection = selection
        self.cache = cache

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds: dict[str, np.ndarray] = {}
        out = np.zeros((len(X), len(CRITERIA)), dtype=float)
        for j, c in enumerate(CRITERIA):
            name = self.selection[c]["model"]
            if name not in preds:
                preds[name] = np.clip(self.cache[name].predict(X), 0, 9)
            out[:, j] = preds[name][:, j]
        return out


def load_model(name: str, cache: dict[str, RawModel] | None = None) -> RawModel:
    cache = {} if cache is None else cache
    if name in cache:
        return cache[name]
    if name == "ensemble":
        model: RawModel = _Ensemble([load_model(m, cache) for m in ENSEMBLE_MEMBERS])
    elif name == "t5":
        model = _T5Model(T5_DIR)
    else:
        import joblib

        model = joblib.load(BASELINE_DIR / f"{name}.joblib")
    cache[name] = model
    return model


def format_selection_name(selection: dict[str, dict]) -> str:
    parts = [f"{c}:{selection[c]['model']}{'+iso' if selection[c]['calibrated'] else ''}"
             for c in CRITERIA]
    return "per_criterion (" + ", ".join(parts) + ")"


class Task2Scorer:
    def __init__(
        self,
        model: RawModel,
        name: str,
        calibration: CalibrationSuite | None,
        relevance: RelevanceModel | None = None,
    ) -> None:
        self.model, self.name, self.calibration = model, name, calibration
        self.relevance = relevance
        self.rules = SafetyRuleEngine(DEFAULT_WRITING_RULES)

    @classmethod
    def load_shipped(cls, load_relevance: bool = True) -> Task2Scorer:
        manifest = CALIBRATION_DIR / "shipped.json"
        if not manifest.exists():
            raise FileNotFoundError(
                f"{manifest} not found. Train and evaluate first (see README, Writing Task 2).")
        shipped = json.loads(manifest.read_text(encoding="utf-8"))
        relevance = RelevanceModel() if load_relevance else None

        if "criteria" in shipped:
            selection = shipped["criteria"]
            cache: dict[str, RawModel] = {}
            for spec in selection.values():
                load_model(spec["model"], cache)
            has_cal = any(spec["calibrated"] for spec in selection.values())
            suite = CalibrationSuite.load(str(CALIBRATION_DIR)) if has_cal else None
            return cls(
                _PerCriterionModel(selection, cache),
                format_selection_name(selection),
                suite,
                relevance=relevance,
            )

        name = shipped["model"]
        suite = CalibrationSuite.load(str(CALIBRATION_DIR)) if shipped["calibrated"] else None
        return cls(
            load_model(name),
            name + ("+isotonic" if suite else ""),
            suite,
            relevance=relevance,
        )

    def _topic_flag(self, prompt: str, essay: str, word_count: int) -> str:
        if self.relevance is None:
            return "on_topic"
        p_vec, e_vec, h_vec = self.relevance.embed([prompt, essay, second_half(essay)])
        whole_sim = float(np.clip(p_vec @ e_vec, 0.0, 1.0))
        second_sim = float(np.clip(p_vec @ h_vec, 0.0, 1.0))
        return classify_topic(whole_sim, second_sim, word_count)

    def score(self, prompt: str, essay: str) -> Task2Score:
        raw = np.clip(self.model.predict(pd.DataFrame({"prompt": [prompt], "essay": [essay]})), 0, 9)
        bands = finalise(pd.DataFrame(raw, columns=list(CRITERIA)), self.calibration).iloc[0]
        word_count = len(essay.split())
        metadata = {
            "word_count": word_count,
            "repetition_ratio": SpeechFeatureExtractor().extract(essay)["repetition_ratio"],
            "task_response_flag": self._topic_flag(prompt, essay, word_count),
        }
        criteria, applied = apply_safety_rules(
            {c: float(bands[c]) for c in CRITERIA}, metadata, self.rules)
        return Task2Score(
            criteria=criteria,
            overall=round_half(sum(criteria.values()) / len(criteria)),
            word_count=word_count,
            model=self.name,
            applied_rules=applied,
        )

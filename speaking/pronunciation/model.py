"""
Pronunciation scores for phones, words and whole utterances.

Gradient-boosted trees score each phone. Linear regressions turn the phone scores, the pauses and
the speaking rate into scores for the words and for the utterance; their weights cannot be
negative, so a better sound never lowers a score. Results: results/speaking/PRONUNCIATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from speaking.pronunciation.features import (
    PHONE_ID_COLUMNS,
    PhoneTable,
    phone_features,
    utterance_features,
    word_features,
)

CHECKPOINT = Path("checkpoints/pronunciation/model.joblib")
ASPECTS = ("total", "accuracy", "fluency", "prosodic")
PHONE_MAX, SCORE_MAX = 2.0, 10.0  # the experts' scales


@dataclass(frozen=True)
class Prediction:
    """Scores from 0 to 100 for one utterance."""

    utterance: np.ndarray  # in the order of ASPECTS
    words: np.ndarray
    phones: np.ndarray


def fit_trees(x: np.ndarray, y: np.ndarray) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=60,
        colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
        random_state=0, verbose=-1,
    ).fit(x, y, categorical_feature=PHONE_ID_COLUMNS)


def fit_linear(x: np.ndarray, y: np.ndarray) -> Pipeline:
    return make_pipeline(StandardScaler(), Ridge(alpha=3.0, positive=True)).fit(x, y)


def per_utterance(values: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    return np.split(values, np.cumsum(sizes)[:-1])


def to_predictions(
    tables: list[PhoneTable], phones: np.ndarray, words: np.ndarray, utterances: np.ndarray
) -> list[Prediction]:
    """From the experts' scales, with the phones and words of all utterances in one array."""
    return [
        Prediction(*(100 * np.clip(s, 0, 1) for s in (u / SCORE_MAX, w / SCORE_MAX, p / PHONE_MAX)))
        for u, w, p in zip(
            utterances,
            per_utterance(words, [t.word[-1] + 1 for t in tables]),
            per_utterance(phones, [len(t) for t in tables]),
        )
    ]


@dataclass(frozen=True)
class PronunciationModel:
    """See speaking.pronunciation.train.fit."""

    phone: LGBMRegressor
    word: Pipeline
    utterance: Pipeline

    def predict(self, tables: list[PhoneTable]) -> list[Prediction]:
        phones = self.phone.predict(np.concatenate([phone_features(t) for t in tables]))
        pairs = list(zip(tables, per_utterance(phones, [len(t) for t in tables])))
        return to_predictions(
            tables, phones,
            self.word.predict(np.concatenate([word_features(*pair) for pair in pairs])),
            self.utterance.predict(np.stack([utterance_features(*pair) for pair in pairs])),
        )

    def save(self, path: Path = CHECKPOINT) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = CHECKPOINT) -> PronunciationModel:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run: python -m speaking.pronunciation.train")
        return joblib.load(path)

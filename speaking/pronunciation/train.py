"""
Train the pronunciation model on speechocean762.

    python -m speaking.pronunciation.dataset    # first, about 20 min on a 2 GB laptop GPU
    python -m speaking.pronunciation.train      # less than a minute

Every setting was chosen by cross-validation over the training speakers. The test split is only
read by evaluation/run_apa_eval.py.
"""
from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
from sklearn.model_selection import GroupKFold

from speaking.pronunciation.dataset import Clip, load_clips
from speaking.pronunciation.features import phone_features, utterance_features, word_features
from speaking.pronunciation.model import (
    ASPECTS,
    CHECKPOINT,
    Prediction,
    PronunciationModel,
    fit_linear,
    fit_trees,
    per_utterance,
    to_predictions,
)

FOLDS = 5


def speaker_folds(clips: list[Clip]) -> list[np.ndarray]:
    """Clips held out in each fold. All the clips of a speaker are in the same fold."""
    splits = GroupKFold(FOLDS).split(clips, groups=[c.speaker for c in clips])
    return [held_out for _, held_out in splits]


def fit(clips: list[Clip]) -> tuple[PronunciationModel, list[Prediction]]:
    """
    Returns the model, and scores for the same clips from models that never heard their speaker.

    The regressions for words and utterances also learn from such held-out phone scores, because
    the phone scores of clips seen in training are better than those of a new speaker.
    """
    tables, folds = [c.table for c in clips], speaker_folds(clips)

    def learn(train: Callable, rows: list[np.ndarray], targets: list[np.ndarray]) -> tuple:
        x, y = np.concatenate(rows), np.concatenate(targets)
        clip = np.repeat(np.arange(len(clips)), [len(r) for r in rows])
        held_out = np.empty_like(y)
        for fold in folds:
            mask = np.isin(clip, fold)
            held_out[mask] = train(x[~mask], y[~mask]).predict(x[mask])
        return train(x, y), held_out

    phone_model, phones = learn(
        fit_trees, [phone_features(t) for t in tables], [c.phones for c in clips])
    pairs = list(zip(tables, per_utterance(phones, [len(t) for t in tables])))
    word_model, words = learn(
        fit_linear, [word_features(*pair) for pair in pairs], [c.words for c in clips])
    utterance_model, utterances = learn(
        fit_linear, [utterance_features(*pair)[None] for pair in pairs],
        [c.utterance[None] for c in clips])
    return (
        PronunciationModel(phone_model, word_model, utterance_model),
        to_predictions(tables, phones, words, utterances),
    )


def correlations(clips: list[Clip], predictions: list[Prediction]) -> dict[str, float]:
    """Pearson correlation with the experts at each level."""
    def pearson(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1])

    expert, predicted = (np.stack([x.utterance for x in xs]) for xs in (clips, predictions))
    return {
        **{a: pearson(expert[:, i], predicted[:, i]) for i, a in enumerate(ASPECTS)},
        **{level: pearson(np.concatenate([getattr(c, level) for c in clips]),
                          np.concatenate([getattr(p, level) for p in predictions]))
           for level in ("words", "phones")},
    }


if __name__ == "__main__":
    train_clips = load_clips("train")
    model, held_out_scores = fit(train_clips)
    model.save()
    result = correlations(train_clips, held_out_scores)
    CHECKPOINT.with_name("cross_validation.json").write_text(json.dumps(result, indent=1))
    print("Correlation with the experts, speakers held out:",
          {level: round(value, 3) for level, value in result.items()})

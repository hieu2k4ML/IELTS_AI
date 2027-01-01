"""Numbers that describe how each phone, each word and the whole utterance was spoken."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from speaking.pronunciation.aligner import Alignment

_LOWEST = -12.0  # log-probabilities below this carry no information

OWN, MARGIN, DURATION, SILENCE, EXTRA = range(5)  # columns of PhoneTable.measures


@dataclass(frozen=True)
class PhoneTable:
    """One utterance of at least one phone: arrays with one row per phone."""

    phone: np.ndarray  # id of the expected phone
    word: np.ndarray  # 0, 1, 2 ... for the words of this utterance that have phones
    logp: np.ndarray  # [N, 40], mean log-probability of every phone and of silence
    measures: np.ndarray  # [N, 5], see phone_table

    def __len__(self) -> int:
        return len(self.phone)


def phone_table(logp: np.ndarray, alignment: Alignment, vocab: dict[str, int]) -> PhoneTable:
    """
    Measures of a phone: its mean log-probability (OWN), how far that is above the best other
    phone (MARGIN), log of its frames (DURATION), and log of 1 + the frames of SILENCE and of
    speech that is not in the transcript (EXTRA) since the previous phone.
    """
    columns = [i for token, i in vocab.items() if token not in ("[UNK]", "[PAD]")]
    silence = columns.index(vocab["[SIL]"])
    logp = np.maximum(logp[:, columns], _LOWEST)
    ids = np.array([vocab[p.phone] for p in alignment.phones], dtype=np.int64)

    means, measures, previous_end = [], [], alignment.phones[0].start
    for phone, expected in zip(alignment.phones, ids):
        mean = logp[phone.start:phone.end].mean(0)
        own = columns.index(expected)
        gap = slice(previous_end, phone.start)
        means.append(mean)
        measures.append([
            mean[own],
            mean[own] - np.delete(mean, [own, silence]).max(),
            np.log(phone.end - phone.start),
            np.log1p(alignment.silence[gap].sum()),
            np.log1p(alignment.extra_speech[gap].sum()),
        ])
        previous_end = phone.end
    word = np.unique([p.word for p in alignment.phones], return_inverse=True)[1]
    return PhoneTable(
        ids, word.astype(np.int64), np.array(means, np.float32), np.array(measures, np.float32))


def _per_word(reduce: np.ufunc, values: np.ndarray, word: np.ndarray) -> np.ndarray:
    return reduce.reduceat(values, np.flatnonzero(np.diff(word, prepend=-1)))


PHONE_ID_COLUMNS = [0, 1, 2]  # columns of phone_features that are categories, not numbers


def phone_features(t: PhoneTable) -> np.ndarray:
    """One row per phone: the phone, its two neighbours, its word and the whole utterance."""
    around = np.full((len(t) + 2, 1 + t.measures.shape[1]), np.nan)
    around[1:-1] = np.c_[t.phone, t.measures]
    before, after = around[:-2], around[2:]
    size = np.bincount(t.word)
    return np.c_[
        t.phone, before[:, 0], after[:, 0],
        t.logp, t.measures, before[:, 1:], after[:, 1:],
        size[t.word],
        (_per_word(np.add, t.measures, t.word) / size[:, None])[t.word],
        _per_word(np.minimum, t.measures[:, OWN], t.word)[t.word],
        np.tile(t.measures.mean(0), (len(t), 1)),
    ]


def word_features(t: PhoneTable, phone_scores: np.ndarray) -> np.ndarray:
    """One row per word: the score of its worst phone. Nothing else improved the prediction."""
    return _per_word(np.minimum, phone_scores, t.word)[:, None]


UTTERANCE_FEATURES = (
    "margin of the expected phones over other phones",
    "few badly pronounced phones",
    "even quality of the phones",
    "little silence or unscripted sound between words",
    "short phones (speaking rate)",
    "even length of the phones",
)
_BAD_PHONE = 1.5  # of 2


def utterance_features(t: PhoneTable, phone_scores: np.ndarray) -> np.ndarray:
    """
    In the order of UTTERANCE_FEATURES; higher is always better.

    None of them depends on the number of phones. Longer sentences got lower scores in the
    training data, and measures such as the lowest phone score or the longest phone only helped
    because they carried that length, which must not count in free speech.

    Sounds that are not in the transcript count as silence, because speech recognition leaves out
    most hesitations ("um"). In the training data they are rare and it makes no difference.
    """
    log_duration = t.measures[:, DURATION]
    spoken = np.exp(log_duration).sum()
    paused = np.expm1(t.measures[:, [SILENCE, EXTRA]]).sum()
    return np.array([
        t.measures[:, MARGIN].mean(),
        -(phone_scores < _BAD_PHONE).mean(),
        -phone_scores.std(),
        -paused / (spoken + paused),
        -log_duration.mean(),
        -log_duration.std(),
    ])

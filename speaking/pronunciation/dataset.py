"""
Turn speechocean762 into training examples: one PhoneTable and the expert scores per clip.

    python -m speaking.pronunciation.dataset      # about 20 min on a 2 GB laptop GPU
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data_pipeline.speechocean762.load import iter_clips
from speaking.pronunciation.aligner import PhoneEncoder, align
from speaking.pronunciation.features import PhoneTable, phone_table
from speaking.pronunciation.lexicon import strip_stress
from speaking.pronunciation.model import ASPECTS

DATA_DIR = Path("data/processed/speechocean762")


@dataclass(frozen=True)
class Clip:
    table: PhoneTable
    speaker: str
    age: int
    utterance: np.ndarray  # expert scores 0-10, in the order of ASPECTS
    words: np.ndarray  # expert accuracy 0-10 of each word
    phones: np.ndarray  # expert accuracy 0-2 of each phone


def expert_scores(row: dict) -> dict:
    """Scores of a speechocean762 row, as Clip fields."""
    return {
        "speaker": row["speaker"], "age": int(row["age"]),
        "utterance": np.array([row[a] for a in ASPECTS], dtype=np.float32),
        "words": np.array([w["accuracy"] for w in row["words"]], dtype=np.float32),
        "phones": np.array(
            [s for w in row["words"] for s in w["phones-accuracy"]], dtype=np.float32),
    }


def expected_phones(row: dict) -> list[list[tuple[str, ...]]]:
    """The pronunciation that the experts scored against."""
    return [[tuple(strip_stress(p) for p in w["phones"])] for w in row["words"]]


def _extract(split: str, encoder: PhoneEncoder) -> Iterator[Clip]:
    for i, row in enumerate(iter_clips(split), 1):
        logp = encoder(row["audio"])
        alignment = align(logp, expected_phones(row), encoder.vocab)
        yield Clip(phone_table(logp, alignment, encoder.vocab), **expert_scores(row))
        if i % 250 == 0:
            print(f"{split}: {i} clips", flush=True)


def save_clips(split: str, clips: list[Clip]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        DATA_DIR / f"{split}.npz",
        n_phones=[len(c.phones) for c in clips], n_words=[len(c.words) for c in clips],
        speaker=[c.speaker for c in clips], age=[c.age for c in clips],
        utterance=np.stack([c.utterance for c in clips]),
        words=np.concatenate([c.words for c in clips]),
        phones=np.concatenate([c.phones for c in clips]),
        phone=np.concatenate([c.table.phone for c in clips]),
        word=np.concatenate([c.table.word for c in clips]),
        logp=np.concatenate([c.table.logp for c in clips]),
        measures=np.concatenate([c.table.measures for c in clips]),
    )


def load_clips(split: str) -> list[Clip]:
    path = DATA_DIR / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m speaking.pronunciation.dataset")
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    phone_ends, word_ends = data["n_phones"].cumsum(), data["n_words"].cumsum()
    clips = []
    for i, (p_end, w_end) in enumerate(zip(phone_ends, word_ends)):
        p = slice(p_end - data["n_phones"][i], p_end)
        clips.append(Clip(
            PhoneTable(data["phone"][p], data["word"][p], data["logp"][p], data["measures"][p]),
            str(data["speaker"][i]), int(data["age"][i]), data["utterance"][i],
            data["words"][w_end - data["n_words"][i]:w_end], data["phones"][p],
        ))
    return clips


if __name__ == "__main__":
    phone_encoder = PhoneEncoder()
    for name in ("train", "test"):
        save_clips(name, list(_extract(name, phone_encoder)))

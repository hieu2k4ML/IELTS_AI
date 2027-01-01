"""
How varied and how advanced are the words of a speaker?

Shares are taken over content words (nouns, main verbs, adjectives, adverbs), not over names.
What they say about a speaker's level: results/speaking/LANGUAGE.md.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from speaking.language.text import Tagger, english, fluent_sentences
from speaking.pretrained import WORDLISTS_DIR

LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")
WINDOW = 25  # words; a plain type-token ratio falls with the length of the answer
TOP = 5000  # words more frequent than this are not rare
_CONTENT = {"noun": "NOUN", "verb": "VERB", "adjective": "ADJ", "adverb": "ADV"}


@dataclass(frozen=True)
class VocabularyProfile:
    words: int
    ttr: float | None  # share of different words among WINDOW in a row; None if there are fewer
    cefr: dict[str, float]  # share of each level; empty if no word has a known level
    academic: float
    rare: float
    advanced: dict[str, str]  # {"compulsory": "B2", ...}: the words at B2 or above


class WordLists:
    def __init__(self, folder: Path = WORDLISTS_DIR) -> None:
        if not (folder / "cefrj.csv").exists():
            raise FileNotFoundError(f"{folder} is missing. Run: python -m speaking.pretrained")
        self._levels: dict[tuple[str, str | None], str] = {}  # (word, word class or None for any)
        for name in ("cefrj.csv", "octanove.csv"):
            with open(folder / name, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    for word in row["headword"].strip().lower().split("/"):
                        for key in ((word, _CONTENT.get(row["pos"])), (word, None)):
                            self._levels[key] = min(row["CEFR"], self._levels.get(key, "C2"))
        lines = (folder / "nawl.csv").read_text(encoding="cp1252").splitlines()
        self.academic = {word.strip() for line in lines for word in line.split(",")}
        with open(folder / "en_50k.txt", encoding="utf-8") as f:
            self._rank = {line.split()[0]: rank for rank, line in enumerate(f, 1)}

    def level(self, word: str, lemma: str, word_class: str) -> str | None:
        """CEFR level; the lowest one if the word has several meanings."""
        keys = ((lemma, word_class), (word, word_class), (lemma, None), (word, None))
        return next((self._levels[k] for k in keys if k in self._levels), None)

    def rank(self, word: str, lemma: str) -> int | None:
        """1 = the most frequent word of English. None if it is not among the first 50,000."""
        ranks = [self._rank[w] for w in (word, lemma) if w in self._rank]
        return min(ranks, default=None)


@lru_cache(maxsize=1)
def default_word_lists() -> WordLists:
    return WordLists()


def _share(hits: list[bool]) -> float:
    return sum(hits) / len(hits) if hits else 0.0


def profile(
    transcript: str, lists: WordLists | None = None, tagger: Tagger | None = None
) -> VocabularyProfile:
    """Repeated and abandoned words are left out: see speaking.language.disfluency."""
    lists = lists or default_word_lists()
    doc = english()(" ".join(fluent_sentences(transcript, tagger)))
    tokens = [t for t in doc if t.is_alpha]
    words = [t.lower_ for t in tokens]
    windows = [words[i:i + WINDOW] for i in range(len(words) - WINDOW + 1)]

    content = [(t.lower_, t.lemma_.lower(), t.pos_) for t in tokens if t.pos_ in _CONTENT.values()]
    levels = {lemma: lists.level(word, lemma, pos) for word, lemma, pos in content}
    known = [level for _, lemma, _ in content if (level := levels[lemma])]
    ranks = [rank for word, lemma, _ in content if (rank := lists.rank(word, lemma))]
    return VocabularyProfile(
        words=len(words),
        ttr=sum(len(set(w)) for w in windows) / len(windows) / WINDOW if windows else None,
        cefr={level: known.count(level) / len(known) for level in LEVELS} if known else {},
        academic=_share([bool({word, lemma} & lists.academic) for word, lemma, _ in content]),
        rare=_share([rank > TOP for rank in ranks]),
        advanced={lemma: level for lemma, level in levels.items() if level and level >= "B2"},
    )

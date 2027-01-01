"""Score the pronunciation of a recording whose transcript is known."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from speaking.audio import SAMPLE_RATE, speech_segments, split_at_pauses
from speaking.pronunciation.aligner import FRAMES_PER_SECOND, Alignment, PhoneEncoder, align
from speaking.pronunciation.features import phone_table
from speaking.pronunciation.lexicon import (
    HESITATIONS,
    Lexicon,
    default_lexicon,
    split_words,
)
from speaking.pronunciation.model import CHECKPOINT, PronunciationModel

MAX_WORDS = 10  # the longest sentence in the training data
MIN_WORDS = 3
MAX_SECONDS = 12.0  # of audio given to the phone encoder at once
WEAK_WORD = 70.0  # most words below this were really mispronounced (results/speaking)


@dataclass(frozen=True)
class WordScore:
    word: str
    start: float  # seconds
    end: float
    score: float | None  # 0-100; None for "um" and for words that the dictionary does not know
    phones: list[tuple[str, float]]  # (expected phone, 0-100)


@dataclass(frozen=True)
class PronunciationScore:
    """All scores are 0-100. Word stress is not scored: see results/speaking/PRONUNCIATION.md."""

    total: float
    accuracy: float
    fluency: float
    prosodic: float
    phoneme_accuracy: float
    words: list[WordScore]


def split_text(text: str) -> list[list[str]]:
    """
    Cut a transcript into pieces of MIN_WORDS to MAX_WORDS words, like the training sentences:
    at the end of sentences, then at commas, then into equal parts.
    """
    pieces: list[list[str]] = []
    current: list[str] = []

    def close() -> None:
        nonlocal current
        parts = np.array_split(np.array(current, dtype=object), -(-len(current) // MAX_WORDS))
        pieces.extend(part.tolist() for part in parts)
        current = []

    for clause in re.split(r"(?<=[.!?,;:])\s+", text.strip()):
        words = split_words(clause)
        if len(current) >= MIN_WORDS and len(current) + len(words) > MAX_WORDS:
            close()
        current += words
        if len(current) >= MIN_WORDS and clause[-1:] in ".!?":
            close()
    if pieces and len(current) < MIN_WORDS:
        pieces[-1] += current
    elif current:
        close()
    return pieces


class PronunciationScorer:
    def __init__(
        self, encoder: PhoneEncoder | None = None, model: PronunciationModel | None = None,
        lexicon: Lexicon | None = None, device: str | None = None,
    ) -> None:
        self.model = model or PronunciationModel.load(CHECKPOINT)
        self.encoder = encoder or PhoneEncoder(device=device)
        self.lexicon = lexicon or default_lexicon()

    def score(
        self, audio: np.ndarray, transcript: str, logp: np.ndarray | None = None
    ) -> PronunciationScore:
        """
        Args:
            audio: 16 kHz mono float32 (see speaking.audio.load_audio)
            transcript: what was said; punctuation marks the sentences
            logp: result of encode(audio), to score several transcripts of one recording

        Raises:
            ValueError: if there is nothing to score
        """
        pieces = split_text(transcript)
        words = [w for piece in pieces for w in piece]
        # "Um" has no right or wrong pronunciation: any sound will do, and saying it is a pause
        pronunciations = [[] if w in HESITATIONS else self.lexicon.lookup(w) for w in words]
        if not any(pronunciations):
            raise ValueError("The transcript has no word with a known pronunciation.")
        if logp is None:
            logp = self.encode(audio)
        alignment = align(logp, pronunciations, self.encoder.vocab)
        for word, (start, end) in zip(words, alignment.words):
            if word in HESITATIONS:
                alignment.silence[start:end] = True

        utterances = _by_piece(alignment, [len(piece) for piece in pieces])
        tables = [phone_table(logp, u, self.encoder.vocab) for u in utterances]
        predictions = self.model.predict(tables)

        by_word: dict[int, tuple[float, list[tuple[str, float]]]] = {}
        for utterance, table, p in zip(utterances, tables, predictions):
            for w, score in enumerate(p.words):
                mine = np.flatnonzero(table.word == w)
                by_word[utterance.phones[mine[0]].word] = (
                    float(score), [(utterance.phones[i].phone, float(p.phones[i])) for i in mine])
        # Longer pieces count more
        aspects = np.average(
            [p.utterance for p in predictions], axis=0, weights=[len(t) for t in tables])
        return PronunciationScore(
            *map(float, aspects),
            phoneme_accuracy=float(np.concatenate([p.phones for p in predictions]).mean()),
            words=[
                WordScore(word, start / FRAMES_PER_SECOND, end / FRAMES_PER_SECOND,
                          *by_word.get(i, (None, [])))
                for i, (word, (start, end)) in enumerate(zip(words, alignment.words))
            ],
        )

    def encode(self, audio: np.ndarray) -> np.ndarray:
        """Phone log-probabilities every 10 ms of the whole recording."""
        windows = split_at_pauses(speech_segments(audio), len(audio) / SAMPLE_RATE, MAX_SECONDS)
        if not windows:
            raise ValueError("No speech was found in the audio.")
        frames = len(audio) * FRAMES_PER_SECOND // SAMPLE_RATE
        # The encoder gives a frame or two less than the clock: the rest counts as silence
        logp = np.full((frames, len(self.encoder.vocab)), -20.0, dtype=np.float32)
        logp[:, self.encoder.vocab["[SIL]"]] = 0.0
        for start, end in windows:
            first = round(start * FRAMES_PER_SECOND)
            samples = audio[first * SAMPLE_RATE // FRAMES_PER_SECOND:round(end * SAMPLE_RATE)]
            part = self.encoder(samples)[:frames - first]
            logp[first:first + len(part)] = part
        return logp


def _by_piece(alignment: Alignment, sizes: list[int]) -> list[Alignment]:
    """One alignment per piece of text that has phones."""
    piece = np.repeat(np.arange(len(sizes)), sizes)
    phones: dict[int, list] = {}
    for phone in alignment.phones:
        phones.setdefault(piece[phone.word], []).append(phone)
    return [replace(alignment, phones=part) for part in phones.values()]

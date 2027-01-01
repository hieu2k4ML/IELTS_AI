"""
Find when each phone of a known transcript was spoken.

`PhoneEncoder` turns audio into phone probabilities every 10 ms. `align` then finds the most
likely path through the transcript (Viterbi). Between words the path may go through silence, or
through speech that is missing from the transcript ("um", a repeated word).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speaking.pretrained import CHARSIU_DIR
from speaking.pronunciation.lexicon import Phones

FRAMES_PER_SECOND = 100
MIN_FRAMES = 3  # shortest phone: 30 ms

# Log-probabilities that steer the path
_FLOOR = -6.0  # below this, a wrong phone costs little more however wrong it is ...
_FLOOR_SLOPE = 0.1  # ... but the closest phone still gets the frame
_EXTRA_SPEECH = -5.0  # per frame of speech that is not in the transcript ...
_EXTRA_SPEECH_ENTRY = -15.0  # ... plus this once, so a mispronounced phone is not skipped
_UNKNOWN_WORD = -1.0  # penalty under the best phone, for words without a known pronunciation

_BAND = 1500  # states searched on each side of the best one, roughly 30 s of speech

_SILENCE, _EXTRA = -1, -2


@dataclass(frozen=True)
class AlignedPhone:
    phone: str
    word: int  # index in the transcript
    start: int  # first frame
    end: int  # one past the last frame


@dataclass(frozen=True)
class Alignment:
    phones: list[AlignedPhone]  # words without a known pronunciation have none
    words: list[tuple[int, int]]  # (start, end) frames of every word
    silence: np.ndarray  # bool per frame: between-word silence
    extra_speech: np.ndarray  # bool per frame: speech that is not in the transcript


class PhoneEncoder:
    """wav2vec2-base phone classifier (Charsiu): one probability per phone every 10 ms."""

    def __init__(self, path: Path = CHARSIU_DIR, device: str | None = None) -> None:
        import torch
        from transformers import Wav2Vec2ForCTC

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the published config.json has an outdated key
            self.model = Wav2Vec2ForCTC.from_pretrained(path).eval().to(self.device)
        self.vocab: dict[str, int] = json.loads((path / "vocab.json").read_text())

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """16 kHz mono -> log-probabilities [frames, phones]."""
        import torch

        x = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        with torch.inference_mode():
            x = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(self.device)
            return self.model(x).logits[0].log_softmax(-1).cpu().numpy()


class _Graph:
    """States of the Viterbi search. State 0 is a start state that emits nothing."""

    def __init__(self) -> None:
        self.column = [0]
        # (word or _SILENCE or _EXTRA, pronunciation variant, phone)
        self.label: list[tuple[int, int, int]] = [(0, 0, 0)]
        self.previous: list[list[tuple[int, float]]] = [[]]

    def add(self, column: int, label: tuple[int, int, int], previous: list[tuple[int, float]],
            loop: bool = True) -> int:
        state = len(self.column)
        self.column.append(column)
        self.label.append(label)
        self.previous.append(previous + ([(state, 0.0)] if loop else []))
        return state


def _build_graph(words: list[list[Phones]], vocab: dict[str, int]) -> tuple[_Graph, list[int]]:
    graph = _Graph()
    silence_column = vocab["[SIL]"]
    extra_column, unknown_column = len(vocab), len(vocab) + 1

    def add_gap(exits: list[int]) -> list[int]:
        enter = [(s, 0.0) for s in exits]
        silence = graph.add(silence_column, (_SILENCE, 0, 0), list(enter))
        extra = graph.add(
            extra_column, (_EXTRA, 0, 0),
            [(s, _EXTRA_SPEECH_ENTRY) for s in (*exits, silence)],
        )
        graph.previous[silence].append((extra, 0.0))
        return [*exits, silence, extra]

    exits = add_gap([0])
    for w, variants in enumerate(words):
        word_exits = []
        for v, phones in enumerate(variants or [(None,)]):
            enter = exits
            for p, phone in enumerate(phones):
                column = unknown_column if phone is None else vocab[phone]
                for k in range(MIN_FRAMES):
                    state = graph.add(
                        column, (w, v, p), [(s, 0.0) for s in enter], loop=k == MIN_FRAMES - 1
                    )
                    enter = [state]
            word_exits += enter
        exits = add_gap(word_exits)
    return graph, [s for s in exits if s != 0]


def _best_path(emission: np.ndarray, graph: _Graph, final: list[int]) -> np.ndarray:
    """State index for every frame."""
    n = len(graph.column)
    width = max(len(p) for p in graph.previous)
    previous = np.zeros((n, width), dtype=np.int64)
    cost = np.full((n, width), -np.inf, dtype=np.float32)
    for s, options in enumerate(graph.previous):
        for k, (state, c) in enumerate(options):
            previous[s, k], cost[s, k] = state, c
    columns = np.array(graph.column)

    # States follow the order of the transcript, so only those near the best one are searched
    band = min(n, 2 * _BAND)
    lows = np.empty(len(emission), dtype=np.int64)
    choices = np.empty((len(emission), band), dtype=np.uint8)
    rows = np.arange(band)
    score = np.full(n, -np.inf, dtype=np.float32)
    score[0] = 0.0
    for t, frame in enumerate(emission):
        low = lows[t] = min(max(int(score.argmax()) - _BAND, 0), n - band)
        near = slice(low, low + band)
        options = score[previous[near]] + cost[near]
        choices[t] = options.argmax(1)
        score = np.full(n, -np.inf, dtype=np.float32)
        score[near] = options[rows, choices[t]] + frame[columns[near]]

    state = max(final, key=lambda s: score[s])
    if not np.isfinite(score[state]):
        raise ValueError("The audio is too short for this transcript.")
    path = np.empty(len(emission), dtype=np.int64)
    for t in range(len(emission) - 1, -1, -1):
        path[t] = state
        state = previous[state, choices[t, state - lows[t]]]
    return path


def align(logp: np.ndarray, words: list[list[Phones]], vocab: dict[str, int]) -> Alignment:
    """
    Args:
        logp:  log-probabilities [T, phones] from PhoneEncoder
        words: the possible pronunciations of each word, [] when unknown

    Raises:
        ValueError: if there are too few frames for the transcript
    """
    special = [vocab[t] for t in ("[SIL]", "[UNK]", "[PAD]") if t in vocab]
    speech = np.delete(logp, special, axis=1).max(1, keepdims=True)
    softened = np.where(logp < _FLOOR, _FLOOR + _FLOOR_SLOPE * (logp - _FLOOR), logp)
    softened[:, vocab["[SIL]"]] = logp[:, vocab["[SIL]"]]  # silence must not swallow speech
    emission = np.concatenate(
        [softened, np.full_like(speech, _EXTRA_SPEECH), speech + _UNKNOWN_WORD], axis=1
    )
    graph, final = _build_graph(words, vocab)
    labels = [graph.label[s] for s in _best_path(emission, graph, final)]

    phones: list[AlignedPhone] = []
    spans: list[list[int]] = [[0, 0] for _ in words]
    start = 0
    for t in range(1, len(labels) + 1):
        if t < len(labels) and labels[t] == labels[start]:
            continue
        w, v, p = labels[start]
        if w >= 0:
            if p == 0:
                spans[w][0] = start
            spans[w][1] = t
            if words[w]:
                phones.append(AlignedPhone(words[w][v][p], w, start, t))
        start = t
    kind = np.array([label[0] for label in labels])
    return Alignment(
        phones, [(a, b) for a, b in spans], kind == _SILENCE, kind == _EXTRA
    )

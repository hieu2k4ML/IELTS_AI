"""Turn a transcript of free speech into sentences that tools made for writing can read."""
from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache

from speaking.language.disfluency import default_tagger
from speaking.pronunciation.lexicon import HESITATIONS

MAX_WORDS = 60  # in one sentence; longer ones are cut at a comma

_SENTENCE_END = re.compile(r"(?<=[.?!])(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bDr\.)\s+")
_INFORMAL = {"gonna": "going to", "wanna": "want to", "'cause": "because"}
_INFORMAL_WORD = re.compile(rf"(?<!\w)(?:{'|'.join(_INFORMAL)})\b", re.I)

Tagger = Callable[[list[str]], list[list[float]]]  # see DisfluencyTagger


@lru_cache(maxsize=1)
def english():
    """The spaCy pipeline: word classes, base forms and sentence structure."""
    import spacy

    return spacy.load("en_core_web_sm", disable=["ner"])


def _cut(tokens: list[str]) -> list[list[str]]:
    pieces = []
    while len(tokens) > MAX_WORDS:
        commas = [i for i in range(MAX_WORDS // 2, MAX_WORDS) if tokens[i].endswith(",")]
        end = commas[-1] + 1 if commas else MAX_WORDS
        pieces.append(tokens[:end])
        tokens = tokens[end:]
    return [*pieces, tokens]


def split_sentences(transcript: str) -> list[str]:
    """Sentences without hesitation sounds, as they were said otherwise."""
    transcript = transcript.replace("’", "'").strip()
    transcript = _INFORMAL_WORD.sub(lambda m: _INFORMAL[m.group().lower()], transcript)
    sentences = []
    for sentence in _SENTENCE_END.split(transcript):
        tokens = sentence.split()
        words = [re.sub(r"\W", "", t).lower() for t in tokens]
        tokens = [t for t, word in zip(tokens, words) if word and word not in HESITATIONS]
        sentences += [" ".join(piece) for piece in _cut(tokens) if piece]
    return sentences


def fluent_sentences(transcript: str, tagger: Tagger | None = None) -> list[str]:
    """Sentences also without the words that the speaker repeated or took back."""
    sentences = split_sentences(transcript)
    fluent = []
    for sentence, abandoned in zip(sentences, (tagger or default_tagger())(sentences)):
        text = " ".join(w for w, p in zip(sentence.split(), abandoned) if p < 0.5)
        if text:
            fluent.append(text[0].upper() + text[1:])
    return fluent

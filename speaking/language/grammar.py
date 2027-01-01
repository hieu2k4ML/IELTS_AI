"""
Find the grammar mistakes in a transcript.

A BART model rewrites each sentence without mistakes, and ERRANT names the differences
(Bryant et al., 2017). How often both agree with human annotators: results/speaking/LANGUAGE.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from speaking.features.speech_features import FILLER_WORDS
from speaking.language.text import Tagger, english, fluent_sentences
from speaking.pretrained import GRAMMAR_DIR
from speaking.pronunciation.lexicon import split_words

MIN_WORDS = 3  # "Yes, please." is left alone
WORD_CHOICE = "word choice"
KINDS = ("agreement", "tense", "morphology", "syntax", WORD_CHOICE)

# ERRANT's categories -> KINDS. Everything else is "syntax": articles, prepositions, pronouns,
# word order, missing and unnecessary words
_KINDS = {
    "VERB:SVA": "agreement", "VERB:TENSE": "tense",
    **dict.fromkeys(("NOUN:NUM", "NOUN:INFL", "NOUN:POSS", "VERB:FORM", "VERB:INFL",
                     "ADJ:FORM", "MORPH"), "morphology"),
}
_CONTENT = {"NOUN", "VERB", "ADJ", "ADV", "OTHER"}
_WRITTEN_ONLY = {"SPELL", "ORTH", "PUNCT", "CONTR"}  # chosen by the recogniser, not the speaker


@dataclass(frozen=True)
class Mistake:
    start: int  # place in the sentence, in characters; start == end if a word is missing there
    end: int
    better: str  # "" if the words are unnecessary
    kind: str  # one of KINDS


@dataclass(frozen=True)
class CheckedSentence:
    said: str
    corrected: str
    words: int
    mistakes: list[Mistake]


def _detokenize(text: str) -> str:
    """The model learned from texts with spaces around punctuation: "It 's a map ." """
    text = re.sub(r"\s+([,.?!;:%)]|'(?:s|m|re|ve|ll|d|t)\b|n't\b)", r"\1", text, flags=re.I)
    return text.strip()


class GrammarCorrector:
    """gotutiyan/gec-bart-base: sentences in, the same sentences without mistakes out."""

    def __init__(
        self, path: Path = GRAMMAR_DIR, device: str | None = None, prefix: str = "",
        batch_size: int = 16,
    ) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if not (path / "config.json").exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m speaking.pretrained")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.prefix, self.batch_size = prefix, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(self.device).eval()

    def __call__(self, sentences: list[str]) -> list[str]:
        import torch

        corrected = [""] * len(sentences)
        by_length = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
        for first in range(0, len(by_length), self.batch_size):
            batch = by_length[first:first + self.batch_size]
            inputs = self.tokenizer(
                [self.prefix + sentences[i] for i in batch], return_tensors="pt", padding=True,
            ).to(self.device)
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs, num_beams=1, do_sample=False,
                    max_new_tokens=inputs.input_ids.shape[1] * 3 // 2 + 10)
            texts = self.tokenizer.batch_decode(output, skip_special_tokens=True)
            for i, text in zip(batch, texts):
                corrected[i] = _detokenize(text)
        return corrected


@lru_cache(maxsize=1)
def _annotator():
    import errant

    return errant.load("en", english())


def _letters(text: str) -> str:
    return re.sub(r"\W", "", text).lower()


def _kind(edit) -> str | None:
    """None if the difference is not a mistake of the speaker."""
    change, _, category = edit.type.partition(":")
    if category in _WRITTEN_ONLY or _letters(edit.o_str) == _letters(edit.c_str):
        return None
    if change == "U" and edit.o_str.strip(" ,.").lower() in FILLER_WORDS:
        return None
    if change == "R" and category in _CONTENT:
        return WORD_CHOICE
    if category == "VERB:TENSE" and not any(
        t.tag_.startswith(("V", "MD")) for t in (*edit.o_toks, *edit.c_toks)
    ):
        return "syntax"  # "go for buy" -> "go to buy"
    return _KINDS.get(category, "syntax")


def find_mistakes(said: str, corrected: str) -> list[Mistake]:
    """The differences between a sentence and its correction."""
    if said == corrected:
        return []
    annotator = _annotator()
    before, after = (
        annotator.parse(text.replace("’", "'"), tokenise=True) for text in (said, corrected))
    mistakes = []
    for edit in annotator.annotate(before, after):
        if kind := _kind(edit):
            words = before[edit.o_start:edit.o_end]
            start = before[edit.o_start].idx if edit.o_start < len(before) else len(before.text)
            end = words.end_char if len(words) else start
            mistakes.append(Mistake(start, end, edit.c_str, kind))
    return mistakes


class GrammarChecker:
    def __init__(
        self, corrector: GrammarCorrector | None = None, tagger: Tagger | None = None
    ) -> None:
        self.corrector = corrector or GrammarCorrector()
        self.tagger = tagger

    def check(self, transcript: str) -> list[CheckedSentence]:
        """Repeated and abandoned words are left out: see speaking.language.disfluency."""
        sentences = fluent_sentences(transcript, self.tagger)
        sizes = [len(split_words(s)) for s in sentences]
        corrected = iter(self.corrector([s for s, n in zip(sentences, sizes) if n >= MIN_WORDS]))
        checked = []
        for said, words in zip(sentences, sizes):
            better = next(corrected) if words >= MIN_WORDS else said
            checked.append(CheckedSentence(said, better, words, find_mistakes(said, better)))
        return checked

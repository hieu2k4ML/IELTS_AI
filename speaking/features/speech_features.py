"""
Speech Features: computes acoustic and linguistic features directly from
transcript text and optional audio timing metadata.

These are the features in the registry sourced from "speech_features"
(not requiring external service calls).
"""
from __future__ import annotations

import math
import re
import statistics

from data.schemas.speaking_sample import AudioTimingMetadata

# Pure hesitation sounds (always fillers)
HESITATION_FILLERS: frozenset[str] = frozenset({"uh", "um", "er", "erm", "ah"})

# Multi-word conversational fillers
PHRASE_FILLERS: frozenset[str] = frozenset({"you know", "i mean", "sort of", "kind of"})

# Single words that are only fillers when set off by punctuation (e.g. "Well, ...", ", like,")
_CONTEXT_FILLERS: tuple[str, ...] = (
    "like", "basically", "literally", "actually", "right", "okay", "so", "well",
)

# Kept for backward compatibility (e.g. ERRANT unnecessary-word filtering in grammar.py)
FILLER_WORDS: frozenset[str] = HESITATION_FILLERS | PHRASE_FILLERS | frozenset(_CONTEXT_FILLERS)

# Discourse markers
DISCOURSE_MARKERS: frozenset[str] = frozenset({
    "however", "moreover", "furthermore", "therefore", "consequently",
    "nevertheless", "on the other hand", "in addition", "for example",
    "for instance", "in contrast", "similarly", "as a result",
    "in conclusion", "to summarize", "firstly", "secondly", "finally",
    "although", "despite", "whereas", "while",
})

# Subordinating conjunctions (proxy for subordinate clauses)
SUBORDINATORS: frozenset[str] = frozenset({
    "because", "although", "while", "when", "if", "since",
    "unless", "until", "whereas", "after", "before", "as",
    "even though", "so that", "in order that",
})


def _alternation(phrases: frozenset[str] | tuple[str, ...]) -> str:
    return "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))


_HESITATION_RE = re.compile(rf"\b(?:{_alternation(HESITATION_FILLERS)})\b", re.I)
_PHRASE_FILLER_RE = re.compile(rf"\b(?:{_alternation(PHRASE_FILLERS)})\b", re.I)
_CONTEXT_FILLER_RE = re.compile(
    rf"(?:^|[.!?]\s+|,\s*)(?:{_alternation(_CONTEXT_FILLERS)})(?=\s*[,?.!]|$)",
    re.I,
)
_SUBORDINATOR_RE = re.compile(rf"\b(?:{_alternation(SUBORDINATORS)})\b", re.I)
_DISCOURSE_RE = re.compile(rf"\b(?:{_alternation(DISCOURSE_MARKERS)})\b", re.I)


class SpeechFeatureExtractor:
    """
    Extracts ~20 speech features from transcript text + optional timing.

    All computation is local (no network calls).

    Usage:
        extractor = SpeechFeatureExtractor()
        feats = extractor.extract(transcript, timing=timing_metadata)
    """

    def extract(
        self,
        transcript: str,
        timing: AudioTimingMetadata | None = None,
    ) -> dict[str, float]:
        """
        Compute features from transcript and optional timing metadata.

        Returns:
            dict[feature_name, value] covering all "speech_features" registry entries
        """
        tokens = self._tokenize(transcript)
        sentences = self._split_sentences(transcript)
        n_tokens = max(len(tokens), 1)

        feats: dict[str, float] = {}

        # ── Fluency ─────────────────────────────────────────────────────────
        n_fillers = (
            len(_HESITATION_RE.findall(transcript))
            + len(_PHRASE_FILLER_RE.findall(transcript))
            + len(_CONTEXT_FILLER_RE.findall(transcript))
        )
        feats["filler_ratio"] = n_fillers / n_tokens
        feats["total_word_count"] = float(len(tokens))
        word_lengths = [len(t) for t in tokens if t.isalpha()]
        feats["mean_word_length"] = statistics.mean(word_lengths) if word_lengths else 0.0

        # Timing that was not measured is unknown, not zero
        for k in [
            "audio_duration_s", "speech_ratio", "pause_ratio",
            "speech_rate_wpm", "articulation_rate_wpm",
            "n_pauses", "mean_pause_duration_s", "max_pause_duration_s",
        ]:
            feats[k] = math.nan
        if timing is not None:
            dur = max(timing.total_duration_s, 1e-3)
            feats["audio_duration_s"] = timing.total_duration_s
            feats["speech_rate_wpm"] = len(tokens) / dur * 60.0

            if timing.speech_duration_s is not None:
                speech_dur = max(timing.speech_duration_s, 1e-3)
                feats["speech_ratio"] = timing.speech_duration_s / dur
                feats["pause_ratio"] = 1.0 - feats["speech_ratio"]
                feats["articulation_rate_wpm"] = len(tokens) / speech_dur * 60.0

            if timing.pause_segments is not None:
                pauses = [e - s for s, e in timing.pause_segments if e - s > 0.3]
                feats["n_pauses"] = float(len(pauses))
                feats["mean_pause_duration_s"] = statistics.mean(pauses) if pauses else 0.0
                feats["max_pause_duration_s"] = max(pauses) if pauses else 0.0

        # ── Grammar / Syntax ─────────────────────────────────────────────────
        sent_lengths = [len(self._tokenize(s)) for s in sentences if s.strip()]
        feats["mean_sentence_length"] = statistics.mean(sent_lengths) if sent_lengths else 0.0
        feats["sentence_length_cv"] = (
            statistics.stdev(sent_lengths) / max(feats["mean_sentence_length"], 1.0)
            if len(sent_lengths) > 1 else 0.0
        )

        n_sentences = max(len(sentences), 1)
        sub_clause_count = sum(1 for s in sentences if _SUBORDINATOR_RE.search(s))
        feats["subordinate_clause_ratio"] = sub_clause_count / n_sentences

        passive_count = len(re.findall(
            r"\b(is|are|was|were|been|be)\s+\w+ed\b", transcript, re.IGNORECASE
        ))
        feats["passive_voice_ratio"] = passive_count / n_sentences

        # ── Discourse ────────────────────────────────────────────────────────
        disc_count = len(_DISCOURSE_RE.findall(transcript))
        feats["discourse_marker_ratio"] = disc_count / n_tokens * 100

        pronouns = len(re.findall(
            r"\b(i|me|my|myself|we|our|us|you|your|they|them|their|he|she|it)\b",
            transcript, re.IGNORECASE
        ))
        feats["pronoun_density"] = pronouns / n_tokens * 100

        # 3-gram repetition
        ngrams_3 = [
            " ".join(tokens[i:i+3]) for i in range(len(tokens) - 2)
        ]
        unique_3grams = set(ngrams_3)
        feats["repetition_ratio"] = (
            1.0 - len(unique_3grams) / len(ngrams_3) if ngrams_3 else 0.0
        )
        feats["anaphora_ratio"] = pronouns / n_sentences

        # ── Derived ──────────────────────────────────────────────────────────
        content_words = [
            t for t in tokens
            if t.isalpha() and t not in HESITATION_FILLERS
               and t not in {"the", "a", "an", "is", "are", "was", "were", "and", "or", "but"}
        ]
        feats["content_word_density"] = len(content_words) / n_tokens
        # Idea density: rough proxy = content_word_density (proper prop density needs parser)
        feats["idea_density"] = feats["content_word_density"] * 0.6

        return feats

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase word tokenization."""
        return re.findall(r"\b[a-z']+\b", text.lower())

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split on sentence-ending punctuation."""
        return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

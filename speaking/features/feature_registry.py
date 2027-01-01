"""
Feature Registry: single source of truth for all ~40 Speaking features.

Each feature is declared with:
    - name       : Python identifier used as dict key
    - group      : feature family (fluency, pronunciation, lexical, grammar, discourse)
    - description: human-readable description
    - source     : which service response provides the raw value
    - dtype      : expected Python type
    - expected_range: (min, max) tuple for sanity checking

Usage:
    registry = FeatureRegistry()
    registry.validate(feature_dict)  # raises ValueError on out-of-range
    registry.feature_names           # ordered list for model input
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class FeatureGroup(str, Enum):
    FLUENCY = "fluency"
    PRONUNCIATION = "pronunciation"
    LEXICAL = "lexical"
    GRAMMAR = "grammar"
    DISCOURSE = "discourse"
    RELEVANCE = "relevance"


@dataclass(frozen=True)
class FeatureDef:
    name: str
    group: FeatureGroup
    description: str
    source: str            # "apa", "gec", "vocab", "speech_features", "derived"
    dtype: type
    expected_range: tuple[float, float]


FEATURE_REGISTRY: list[FeatureDef] = [
    # ── FLUENCY ──────────────────────────────────────────────────────────────
    FeatureDef("speech_rate_wpm", FeatureGroup.FLUENCY,
               "Words per minute (including pauses)", "speech_features", float, (0, 300)),
    FeatureDef("pause_ratio", FeatureGroup.FLUENCY,
               "Fraction of total audio time in silence", "speech_features", float, (0, 1)),
    FeatureDef("filler_ratio", FeatureGroup.FLUENCY,
               "Fraction of tokens that are filler words (uh, um, like, etc.)", "speech_features", float, (0, 1)),
    FeatureDef("mean_pause_duration_s", FeatureGroup.FLUENCY,
               "Mean duration of silent pauses in seconds", "speech_features", float, (0, 10)),
    FeatureDef("max_pause_duration_s", FeatureGroup.FLUENCY,
               "Maximum single pause duration in seconds", "speech_features", float, (0, 30)),
    FeatureDef("n_pauses", FeatureGroup.FLUENCY,
               "Total number of silence segments > 0.3s", "speech_features", float, (0, 200)),
    FeatureDef("fluency_score_apa", FeatureGroup.FLUENCY,
               "Fluency sub-score from APA service (0-100)", "apa", float, (0, 100)),

    # ── PRONUNCIATION ─────────────────────────────────────────────────────────
    FeatureDef("apa_overall", FeatureGroup.PRONUNCIATION,
               "APA overall pronunciation score (0-100)", "apa", float, (0, 100)),
    FeatureDef("phoneme_accuracy", FeatureGroup.PRONUNCIATION,
               "Phoneme-level accuracy (0-100)", "apa", float, (0, 100)),
    FeatureDef("stress_accuracy", FeatureGroup.PRONUNCIATION,
               "Word stress accuracy (0-100)", "apa", float, (0, 100)),
    FeatureDef("intonation_score", FeatureGroup.PRONUNCIATION,
               "Intonation pattern score (0-100)", "apa", float, (0, 100)),

    # ── LEXICAL RESOURCE ──────────────────────────────────────────────────────
    FeatureDef("ttr", FeatureGroup.LEXICAL,
               "Share of different words among 25 in a row (does not fall with length)", "vocab", float, (0, 1)),
    FeatureDef("cefr_b2_plus_ratio", FeatureGroup.LEXICAL,
               "Fraction of content words at CEFR B2 or above", "vocab", float, (0, 1)),
    FeatureDef("cefr_c1_plus_ratio", FeatureGroup.LEXICAL,
               "Fraction of content words at CEFR C1 or above", "vocab", float, (0, 1)),
    FeatureDef("academic_word_ratio", FeatureGroup.LEXICAL,
               "Fraction of content words on the New Academic Word List", "vocab", float, (0, 1)),
    FeatureDef("rare_word_ratio", FeatureGroup.LEXICAL,
               "Fraction of content words outside the 5,000 most frequent ones", "vocab", float, (0, 1)),
    FeatureDef("mean_word_length", FeatureGroup.LEXICAL,
               "Average character length of content words", "speech_features", float, (1, 15)),
    FeatureDef("collocations_per_100w", FeatureGroup.LEXICAL,
               "Number of recognized collocations per 100 words", "vocab", float, (0, 20)),

    # ── GRAMMAR ───────────────────────────────────────────────────────────────
    FeatureDef("gec_error_density", FeatureGroup.GRAMMAR,
               "Grammar errors per 100 words", "gec", float, (0, 50)),
    FeatureDef("morphology_error_ratio", FeatureGroup.GRAMMAR,
               "Morphological errors / total errors", "gec", float, (0, 1)),
    FeatureDef("syntax_error_ratio", FeatureGroup.GRAMMAR,
               "Syntactic errors / total errors", "gec", float, (0, 1)),
    FeatureDef("agreement_error_ratio", FeatureGroup.GRAMMAR,
               "Subject-verb/determiner agreement errors / total errors", "gec", float, (0, 1)),
    FeatureDef("tense_error_ratio", FeatureGroup.GRAMMAR,
               "Tense errors / total errors", "gec", float, (0, 1)),
    FeatureDef("mean_sentence_length", FeatureGroup.GRAMMAR,
               "Mean number of tokens per sentence", "speech_features", float, (1, 50)),
    FeatureDef("sentence_length_cv", FeatureGroup.GRAMMAR,
               "Coefficient of variation of sentence lengths (diversity)", "speech_features", float, (0, 3)),
    FeatureDef("subordinate_clause_ratio", FeatureGroup.GRAMMAR,
               "Sentences containing subordinate clauses / total sentences", "speech_features", float, (0, 1)),
    FeatureDef("passive_voice_ratio", FeatureGroup.GRAMMAR,
               "Passive constructions / total clauses", "speech_features", float, (0, 1)),

    # ── DISCOURSE ─────────────────────────────────────────────────────────────
    FeatureDef("discourse_marker_ratio", FeatureGroup.DISCOURSE,
               "Discourse markers (however, moreover, etc.) per 100 words", "speech_features", float, (0, 15)),
    FeatureDef("pronoun_density", FeatureGroup.DISCOURSE,
               "Pronouns per 100 tokens", "speech_features", float, (0, 30)),
    FeatureDef("repetition_ratio", FeatureGroup.DISCOURSE,
               "Fraction of 3-gram repetitions", "speech_features", float, (0, 1)),
    FeatureDef("anaphora_ratio", FeatureGroup.DISCOURSE,
               "Anaphoric references per sentence", "speech_features", float, (0, 5)),

    # ── RELEVANCE ─────────────────────────────────────────────────────────────
    FeatureDef("semantic_sim_to_prompt", FeatureGroup.RELEVANCE,
               "Cosine similarity between transcript and prompt embeddings", "vocab", float, (0, 1)),
    FeatureDef("keyword_coverage", FeatureGroup.RELEVANCE,
               "Fraction of prompt keywords mentioned in transcript", "vocab", float, (0, 1)),
    FeatureDef("off_topic_probability", FeatureGroup.RELEVANCE,
               "P(off-topic) from relevance classifier", "vocab", float, (0, 1)),

    # ── DERIVED / GLOBAL ──────────────────────────────────────────────────────
    FeatureDef("total_word_count", FeatureGroup.FLUENCY,
               "Total word count of transcript", "speech_features", float, (0, 2000)),
    FeatureDef("audio_duration_s", FeatureGroup.FLUENCY,
               "Total audio duration in seconds", "speech_features", float, (0, 600)),
    FeatureDef("speech_ratio", FeatureGroup.FLUENCY,
               "Fraction of audio that is speech (1 - pause_ratio)", "derived", float, (0, 1)),
    FeatureDef("articulation_rate_wpm", FeatureGroup.FLUENCY,
               "Words per minute excluding pauses", "derived", float, (0, 400)),
    FeatureDef("content_word_density", FeatureGroup.LEXICAL,
               "Content words / total words", "derived", float, (0, 1)),
    FeatureDef("idea_density", FeatureGroup.DISCOURSE,
               "Propositions per total words (propositional density)", "derived", float, (0, 1)),
]

# Ordered feature name list for model input
FEATURE_NAMES: list[str] = [f.name for f in FEATURE_REGISTRY]


class FeatureRegistry:
    def __init__(self) -> None:
        self._by_name: dict[str, FeatureDef] = {f.name: f for f in FEATURE_REGISTRY}

    @property
    def feature_names(self) -> list[str]:
        return FEATURE_NAMES

    @property
    def all_defs(self) -> list[FeatureDef]:
        return FEATURE_REGISTRY

    def get(self, name: str) -> FeatureDef:
        return self._by_name[name]

    def validate(self, features: dict[str, float]) -> list[str]:
        """
        Validate a feature dict against registry ranges.

        Returns:
            list of warning messages (empty if all OK)
        """
        warnings: list[str] = []
        for fdef in FEATURE_REGISTRY:
            if fdef.name not in features:
                warnings.append(f"Missing feature: {fdef.name}")
                continue
            val = features[fdef.name]
            if math.isnan(val):
                warnings.append(f"Unavailable feature: {fdef.name}")
                continue
            lo, hi = fdef.expected_range
            if not (lo <= val <= hi):
                warnings.append(
                    f"Feature '{fdef.name}' value {val:.4f} out of range [{lo}, {hi}]"
                )
        return warnings

    def features_by_group(self, group: FeatureGroup) -> list[FeatureDef]:
        return [f for f in FEATURE_REGISTRY if f.group == group]

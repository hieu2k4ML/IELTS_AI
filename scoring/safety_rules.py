"""
Safety Rule Engine: applies IELTS-specific safety constraints to calibrated
criterion scores before final aggregation.

Rules are prioritised: harder constraints (score cap) applied last.
"""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ScoreBundle:
    """Mutable score bundle for a single submission."""
    scores: dict[str, float]       # criterion → calibrated score
    metadata: dict                 # raw metadata (word_count, task_resp_flag, ...)
    applied_rules: list[str] = field(default_factory=list)

    def cap(self, criterion: str, max_score: float, reason: str) -> None:
        if self.scores.get(criterion, 9.0) > max_score:
            self.scores[criterion] = max_score
            self.applied_rules.append(f"CAP:{criterion}<={max_score}:{reason}")
            logger.debug("Rule applied: %s", self.applied_rules[-1])

    def cap_all(self, max_score: float, reason: str) -> None:
        for c in list(self.scores):
            self.cap(c, max_score, reason)

    def add_penalty(self, criterion: str, delta: float, reason: str) -> None:
        self.scores[criterion] = max(0.0, self.scores.get(criterion, 0.0) + delta)
        self.applied_rules.append(f"PENALTY:{criterion}{delta:+.1f}:{reason}")


# ---------------------------------------------------------------------------
# Abstract base rule
# ---------------------------------------------------------------------------
class SafetyRule(ABC):
    """Abstract base class for all safety rules."""

    @abstractmethod
    def apply(self, bundle: ScoreBundle) -> None:
        """Mutate bundle.scores in-place if rule conditions are met."""
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Writing Rules
# ---------------------------------------------------------------------------
class OffTopicCapRule(SafetyRule):
    """
    If DeBERTa marks the essay as off_topic, cap all criteria at max_score.
    """
    def __init__(self, max_score: float = 4.0) -> None:
        self.max_score = max_score

    def apply(self, bundle: ScoreBundle) -> None:
        flag = bundle.metadata.get("task_response_flag", "on_topic")
        if flag == "off_topic":
            bundle.cap_all(self.max_score, "off_topic_essay")


class TooShortWritingRule(SafetyRule):
    """Cap TR/CC scores if essay is too short (penalises incomplete responses)."""
    def __init__(self, min_words: int = 100, max_score: float = 4.0) -> None:
        self.min_words = min_words
        self.max_score = max_score

    def apply(self, bundle: ScoreBundle) -> None:
        wc = bundle.metadata.get("word_count", 9999)
        if wc < self.min_words:
            bundle.cap("tr", self.max_score, f"word_count={wc}<{self.min_words}")
            bundle.cap("cc", self.max_score, f"word_count={wc}<{self.min_words}")


class RepetitionCapRule(SafetyRule):
    """Cap LR if repetition_ratio is extremely high (copy-paste / looping)."""
    def __init__(self, max_repetition: float = 0.6, max_score: float = 4.5) -> None:
        self.max_repetition = max_repetition
        self.max_score = max_score

    def apply(self, bundle: ScoreBundle) -> None:
        rep = bundle.metadata.get("repetition_ratio", 0.0)
        if rep > self.max_repetition:
            bundle.cap("lr", self.max_score, f"repetition_ratio={rep:.2f}")


class PartialTaskCapRule(SafetyRule):
    """Partial off-topic essay: cap TR at 5.5 (not a hard fail)."""
    def __init__(self, max_score: float = 5.5) -> None:
        self.max_score = max_score

    def apply(self, bundle: ScoreBundle) -> None:
        flag = bundle.metadata.get("task_response_flag", "on_topic")
        if flag == "partial":
            bundle.cap("tr", self.max_score, "partial_task_response")


# ---------------------------------------------------------------------------
# Speaking Rules
# ---------------------------------------------------------------------------
class TooShortSpeechRule(SafetyRule):
    """If audio is shorter than min_seconds, cap all scores."""
    def __init__(self, min_seconds: float = 10.0, max_score: float = 3.0) -> None:
        self.min_seconds = min_seconds
        self.max_score = max_score

    def apply(self, bundle: ScoreBundle) -> None:
        dur = bundle.metadata.get("audio_duration_s", 999.0)
        if 0 < dur < self.min_seconds:
            bundle.cap_all(self.max_score, f"audio_duration={dur:.1f}s<{self.min_seconds}s")


class SilenceDominatedRule(SafetyRule):
    """If >60% of audio is silence, cap FC score."""
    def __init__(self, max_silence_ratio: float = 0.6, max_score: float = 4.0) -> None:
        self.max_silence_ratio = max_silence_ratio
        self.max_score = max_score

    def apply(self, bundle: ScoreBundle) -> None:
        pause_r = bundle.metadata.get("pause_ratio", 0.0)
        if pause_r > self.max_silence_ratio:
            bundle.cap("fc", self.max_score, f"pause_ratio={pause_r:.2f}")


class HighFillerRatioRule(SafetyRule):
    """Heavy filler usage caps FC score."""
    def __init__(self, max_filler_ratio: float = 0.25, max_score: float = 5.0) -> None:
        self.max_filler_ratio = max_filler_ratio
        self.max_score = max_score

    def apply(self, bundle: ScoreBundle) -> None:
        filler = bundle.metadata.get("filler_ratio", 0.0)
        if filler > self.max_filler_ratio:
            bundle.cap("fc", self.max_score, f"filler_ratio={filler:.2f}")


# ---------------------------------------------------------------------------
# Safety Rule Engine
# ---------------------------------------------------------------------------
DEFAULT_WRITING_RULES: list[SafetyRule] = [
    OffTopicCapRule(max_score=4.0),
    TooShortWritingRule(min_words=100, max_score=4.0),
    PartialTaskCapRule(max_score=5.5),
    RepetitionCapRule(max_repetition=0.6, max_score=4.5),
]

DEFAULT_SPEAKING_RULES: list[SafetyRule] = [
    TooShortSpeechRule(min_seconds=10.0, max_score=3.0),
    SilenceDominatedRule(max_silence_ratio=0.6, max_score=4.0),
    HighFillerRatioRule(max_filler_ratio=0.25, max_score=5.0),
]


class SafetyRuleEngine:
    """
    Applies an ordered list of SafetyRules to a ScoreBundle.

    Rules are applied in order; earlier rules can create conditions
    that block later rules (though currently they all act independently).
    """

    def __init__(self, rules: list[SafetyRule] | None = None) -> None:
        self.rules = rules or DEFAULT_WRITING_RULES

    def apply(
        self,
        scores: dict[str, float],
        metadata: dict,
    ) -> tuple[dict[str, float], list[str]]:
        """
        Apply all rules.

        Returns:
            (adjusted_scores, list_of_applied_rule_names)
        """
        bundle = ScoreBundle(scores=dict(scores), metadata=metadata)
        for rule in self.rules:
            try:
                rule.apply(bundle)
            except Exception as exc:
                logger.warning("Rule %s failed: %s", rule.name, exc)
        return bundle.scores, bundle.applied_rules

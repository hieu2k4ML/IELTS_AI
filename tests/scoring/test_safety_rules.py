"""Tests for SafetyRuleEngine."""
import pytest
from scoring.safety_rules import (
    HighFillerRatioRule,
    OffTopicCapRule,
    RepetitionCapRule,
    SafetyRuleEngine,
    SilenceDominatedRule,
    TooShortSpeechRule,
    TooShortWritingRule,
    DEFAULT_WRITING_RULES,
    DEFAULT_SPEAKING_RULES,
)


def base_scores(val: float = 7.0) -> dict:
    return {"tr": val, "cc": val, "lr": val, "gr": val}


class TestOffTopicCapRule:
    def test_off_topic_capped(self):
        rule = OffTopicCapRule(max_score=4.0)
        scores = base_scores(7.0)
        from scoring.safety_rules import ScoreBundle
        bundle = ScoreBundle(scores=scores, metadata={"task_response_flag": "off_topic"})
        rule.apply(bundle)
        assert all(v <= 4.0 for v in bundle.scores.values())
        assert any("CAP" in r for r in bundle.applied_rules)

    def test_on_topic_unchanged(self):
        rule = OffTopicCapRule(max_score=4.0)
        scores = base_scores(7.0)
        from scoring.safety_rules import ScoreBundle
        bundle = ScoreBundle(scores=scores, metadata={"task_response_flag": "on_topic"})
        rule.apply(bundle)
        assert all(v == 7.0 for v in bundle.scores.values())


class TestTooShortWritingRule:
    def test_short_essay_capped(self):
        rule = TooShortWritingRule(min_words=100, max_score=4.0)
        scores = base_scores(7.0)
        from scoring.safety_rules import ScoreBundle
        bundle = ScoreBundle(scores=scores, metadata={"word_count": 50})
        rule.apply(bundle)
        assert bundle.scores["tr"] <= 4.0
        assert bundle.scores["cc"] <= 4.0
        # LR and GR should be unchanged
        assert bundle.scores["lr"] == 7.0

    def test_long_essay_unchanged(self):
        rule = TooShortWritingRule(min_words=100, max_score=4.0)
        scores = base_scores(7.0)
        from scoring.safety_rules import ScoreBundle
        bundle = ScoreBundle(scores=scores, metadata={"word_count": 300})
        rule.apply(bundle)
        assert all(v == 7.0 for v in bundle.scores.values())


class TestSpeakingRules:
    def test_too_short_speech(self):
        rule = TooShortSpeechRule(min_seconds=10.0, max_score=3.0)
        scores = {"pr": 7.0, "fc": 7.0, "lr": 7.0, "gr": 7.0}
        from scoring.safety_rules import ScoreBundle
        bundle = ScoreBundle(scores=scores, metadata={"audio_duration_s": 5.0})
        rule.apply(bundle)
        assert all(v <= 3.0 for v in bundle.scores.values())

    def test_silence_dominated(self):
        rule = SilenceDominatedRule(max_silence_ratio=0.6, max_score=4.0)
        scores = {"pr": 7.0, "fc": 7.0, "lr": 7.0, "gr": 7.0}
        from scoring.safety_rules import ScoreBundle
        bundle = ScoreBundle(scores=scores, metadata={"pause_ratio": 0.75})
        rule.apply(bundle)
        assert bundle.scores["fc"] <= 4.0
        assert bundle.scores["pr"] == 7.0  # PR unaffected

    def test_filler_heavy(self):
        rule = HighFillerRatioRule(max_filler_ratio=0.25, max_score=5.0)
        scores = {"pr": 7.0, "fc": 7.0, "lr": 7.0, "gr": 7.0}
        from scoring.safety_rules import ScoreBundle
        bundle = ScoreBundle(scores=scores, metadata={"filler_ratio": 0.35})
        rule.apply(bundle)
        assert bundle.scores["fc"] <= 5.0


class TestSafetyRuleEngine:
    def test_engine_applies_rules(self):
        engine = SafetyRuleEngine(rules=DEFAULT_WRITING_RULES)
        scores = base_scores(8.0)
        meta = {"task_response_flag": "off_topic", "word_count": 300, "repetition_ratio": 0.1}
        adjusted, applied = engine.apply(scores, meta)
        assert all(v <= 4.0 for v in adjusted.values())
        assert len(applied) > 0

    def test_engine_no_rules_triggered(self):
        engine = SafetyRuleEngine(rules=DEFAULT_WRITING_RULES)
        scores = base_scores(7.0)
        meta = {"task_response_flag": "on_topic", "word_count": 300, "repetition_ratio": 0.1}
        adjusted, applied = engine.apply(scores, meta)
        assert adjusted == scores
        assert applied == []

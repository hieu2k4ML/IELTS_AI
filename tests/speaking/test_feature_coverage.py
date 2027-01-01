"""The extractor must really produce every registry feature (regression: 13/40 were silently 0)."""
import math

import numpy as np
import pytest

from data.schemas.speaking_sample import (
    APAResponse,
    AudioTimingMetadata,
    GECResponse,
    SpeakingCriteriaScores,
    SpeakingSample,
    VocabResponse,
)
from speaking.features import feature_extractor
from speaking.features.feature_extractor import FeatureExtractor, FeatureExtractorConfig
from speaking.features.feature_registry import FEATURE_NAMES, FEATURE_REGISTRY, FeatureRegistry
from speaking.features.speech_features import SpeechFeatureExtractor
from speaking.services.apa_client import APAClient
from speaking.services.gec_client import GECClient
from speaking.services.vocab_client import VocabClient

TRANSCRIPT = (
    "I really enjoy the local park near my house. However, it is crowded "
    "because people like it. The path was repaired last year."
)


def _sample(**overrides) -> SpeakingSample:
    fields = dict(
        sample_id="s1",
        part="part2",
        prompt="Describe a place you enjoy visiting.",
        transcript=TRANSCRIPT,
        audio_path="audio/s1.wav",
        audio_duration_seconds=60.0,
        timing=AudioTimingMetadata(60.0, 50.0, [(10.0, 11.5), (30.0, 30.8)]),
        human_scores=SpeakingCriteriaScores(pr=6, fc=6, lr=6, gr=6),
        human_overall=6.0,
    )
    return SpeakingSample(**{**fields, **overrides})


class _Stub:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error
        self.calls = []

    async def _reply(self, *args, **kwargs):
        self.calls.append(args)
        if self.error:
            raise self.error
        return self.response

    assess_uri = correct = assess = _reply


def _stub_extractor(apa=None, gec=None, vocab=None) -> FeatureExtractor:
    return FeatureExtractor(
        apa or _Stub(APAResponse(overall_score=11, phoneme_accuracy=12, stress_accuracy=13,
                                 intonation_score=14, fluency_score=15)),
        gec or _Stub(GECResponse(error_count=10, token_count=50, error_density=20.0,
                                 error_types={"morphology": 4, "syntax": 3,
                                              "agreement": 2, "tense": 1})),
        vocab or _Stub(VocabResponse(ttr=0.61, cefr_distribution={"B1": 0.5, "B2": 0.2,
                                                                  "C1": 0.1, "C2": 0.05},
                                     academic_word_ratio=0.07, rare_word_ratio=0.06,
                                     semantic_similarity_to_prompt=0.77,
                                     topic_keyword_coverage=0.66,
                                     collocations_per_100w=3.5, off_topic_probability=0.04)),
    )


def test_registry_has_40_unique_features():
    assert len(FEATURE_NAMES) == 40
    assert len(set(FEATURE_NAMES)) == 40


async def test_all_40_features_are_measured():
    extractor = FeatureExtractor(config=FeatureExtractorConfig(use_mock_services=True))
    feats = await extractor.extract(_sample())
    assert list(feats) == FEATURE_NAMES
    assert [k for k, v in feats.items() if not math.isfinite(v)] == []
    assert FeatureRegistry().validate(feats) == []


async def test_service_values_reach_the_right_feature():
    feats = await _stub_extractor().extract(_sample())
    expected = {
        "apa_overall": 11, "phoneme_accuracy": 12, "stress_accuracy": 13,
        "intonation_score": 14, "fluency_score_apa": 15,
        "gec_error_density": 20, "morphology_error_ratio": 0.4, "syntax_error_ratio": 0.3,
        "agreement_error_ratio": 0.2, "tense_error_ratio": 0.1,
        "ttr": 0.61, "cefr_b2_plus_ratio": 0.35, "cefr_c1_plus_ratio": 0.15,
        "academic_word_ratio": 0.07, "rare_word_ratio": 0.06, "collocations_per_100w": 3.5,
        "semantic_sim_to_prompt": 0.77, "keyword_coverage": 0.66, "off_topic_probability": 0.04,
    }
    # Every service-sourced registry entry must be covered by this table
    assert set(expected) == {f.name for f in FEATURE_REGISTRY if f.source in {"apa", "gec", "vocab"}}
    assert {k: feats[k] for k in expected} == pytest.approx(expected)


@pytest.mark.parametrize("service", ["apa", "gec", "vocab"])
async def test_failed_service_gives_nan_not_zero(service):
    extractor = _stub_extractor(**{service: _Stub(error=ConnectionError("down"))})
    sample = _sample()
    feats = await extractor.extract(sample)
    missing = {k for k, v in feats.items() if math.isnan(v)}
    assert missing == {f.name for f in FEATURE_REGISTRY if f.source == service}
    assert getattr(sample, f"{service}_response") is None
    assert np.isnan(extractor.to_feature_matrix([sample])).sum() == len(missing)


async def test_pauses_reach_the_features():
    feats = await _stub_extractor().extract(_sample())
    expected = {"n_pauses": 2, "mean_pause_duration_s": 1.15, "max_pause_duration_s": 1.5,
                "pause_ratio": 1 / 6, "speech_ratio": 5 / 6}
    assert {k: feats[k] for k in expected} == pytest.approx(expected)


async def test_pauses_are_unknown_when_only_the_duration_is():
    feats = await _stub_extractor().extract(_sample(timing=None))
    missing = {k for k, v in feats.items() if math.isnan(v)}
    assert missing == {"n_pauses", "mean_pause_duration_s", "max_pause_duration_s",
                       "pause_ratio", "speech_ratio", "articulation_rate_wpm"}
    assert feats["audio_duration_s"] == 60 and feats["speech_rate_wpm"] > 0


async def test_a_recording_is_transcribed_and_its_pauses_measured(tmp_path, monkeypatch):
    (tmp_path / "answer.wav").write_bytes(b"audio")
    timing = AudioTimingMetadata(20.0, 15.0, [(5.0, 10.0)])
    monkeypatch.setattr(feature_extractor, "load_audio", lambda path: np.zeros(16_000))
    monkeypatch.setattr(feature_extractor, "measure_timing", lambda audio: timing)

    class Recogniser:
        def transcribe(self, audio):
            return "I like tea."

    extractor = _stub_extractor()
    extractor.asr = Recogniser()
    extractor.config.audio_base_path = str(tmp_path)
    sample = _sample(audio_path="answer.wav", transcript=None, timing=None)
    feats = await extractor.extract(sample)
    assert sample.transcript == "I like tea." and feats["total_word_count"] == 3
    assert feats["pause_ratio"] == pytest.approx(0.25)
    # Pronunciation can only be scored against the words that were said
    assert extractor.apa.calls == [(str(tmp_path / "answer.wav"), "I like tea.")]


async def test_unreadable_audio_gives_nan(tmp_path):
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    sample = _sample(audio_path=str(tmp_path / "broken.wav"), timing=None)
    feats = await _stub_extractor().extract(sample)
    assert math.isnan(feats["pause_ratio"]) and feats["total_word_count"] > 0


async def test_stress_that_was_not_measured_is_unknown():
    apa = _Stub(APAResponse(overall_score=11, phoneme_accuracy=12, intonation_score=14,
                            fluency_score=15))
    feats = await _stub_extractor(apa=apa).extract(_sample())
    assert math.isnan(feats["stress_accuracy"]) and feats["apa_overall"] == 11


def test_apa_reply_without_a_score_is_an_error():
    with pytest.raises(ValueError):
        APAClient._parse_response({"overall_score": 70})


async def test_missing_audio_duration_gives_nan():
    feats = await _stub_extractor().extract(_sample(audio_duration_seconds=None, timing=None))
    assert math.isnan(feats["pause_ratio"]) and math.isnan(feats["speech_rate_wpm"])
    assert feats["total_word_count"] > 0


async def test_error_free_transcript_has_zero_ratios():
    gec = _Stub(GECResponse(error_count=0, token_count=50, error_density=0.0))
    feats = await _stub_extractor(gec=gec).extract(_sample())
    assert feats["gec_error_density"] == 0 and feats["tense_error_ratio"] == 0


@pytest.mark.parametrize("text", ["", "it's", "one two", "123 456"])
def test_very_short_transcripts_are_not_repetitive(text):
    feats = SpeechFeatureExtractor().extract(text)
    assert feats["repetition_ratio"] == 0.0


def test_grammar_reply_without_a_count_is_an_error():
    with pytest.raises(KeyError):
        GECClient._parse_response({"corrected_text": TRANSCRIPT}, TRANSCRIPT)


async def test_unreported_vocabulary_values_are_unknown():
    vocab = _Stub(VocabClient._parse_response({"ttr": 0.5}))
    feats = await _stub_extractor(vocab=vocab).extract(_sample())
    unknown = {k for k, v in feats.items() if math.isnan(v)}
    assert unknown == {f.name for f in FEATURE_REGISTRY if f.source == "vocab"} - {"ttr"}

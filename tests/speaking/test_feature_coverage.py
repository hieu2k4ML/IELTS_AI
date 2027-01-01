"""The extractor must really produce every registry feature (regression: 13/40 were silently 0)."""
import math

import numpy as np
import pytest

from data.schemas.speaking_sample import (
    APAResponse,
    GECResponse,
    SpeakingCriteriaScores,
    SpeakingSample,
    VocabResponse,
)
from speaking.features.feature_extractor import FeatureExtractor, FeatureExtractorConfig
from speaking.features.feature_registry import FEATURE_NAMES, FEATURE_REGISTRY, FeatureRegistry
from speaking.features.speech_features import SpeechFeatureExtractor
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
        human_scores=SpeakingCriteriaScores(pr=6, fc=6, lr=6, gr=6),
        human_overall=6.0,
    )
    return SpeakingSample(**{**fields, **overrides})


class _Stub:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error

    async def _reply(self, *args, **kwargs):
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


async def test_missing_audio_duration_gives_nan():
    feats = await _stub_extractor().extract(_sample(audio_duration_seconds=None))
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


def test_vocab_client_leaves_unreported_fields_unknown():
    r = VocabClient._parse_response({"ttr": 0.5})
    assert r.collocations_per_100w is None and r.off_topic_probability is None

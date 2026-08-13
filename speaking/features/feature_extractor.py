"""
Feature Extractor: orchestrates APA/GEC/Vocab service calls and local
SpeechFeatureExtractor to produce the full ~40-feature vector.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import numpy as np

from data.schemas.speaking_sample import SpeakingSample
from speaking.features.feature_registry import FEATURE_NAMES, FeatureRegistry
from speaking.features.speech_features import AudioTimingMetadata, SpeechFeatureExtractor
from speaking.services.apa_client import APAClient, MockAPAClient
from speaking.services.gec_client import GECClient, MockGECClient
from speaking.services.vocab_client import MockVocabClient, VocabClient

logger = logging.getLogger(__name__)


@dataclass
class FeatureExtractorConfig:
    use_mock_services: bool = False
    concurrency: int = 3
    audio_base_path: str = ""  # base path prefix for relative audio_path values


class FeatureExtractor:
    """
    Full pipeline: services → local features → validated feature vector.

    Usage:
        extractor = FeatureExtractor(apa_client, gec_client, vocab_client)
        features = await extractor.extract(sample)
    """

    def __init__(
        self,
        apa_client: APAClient | MockAPAClient | None = None,
        gec_client: GECClient | MockGECClient | None = None,
        vocab_client: VocabClient | MockVocabClient | None = None,
        config: FeatureExtractorConfig | None = None,
    ) -> None:
        cfg = config or FeatureExtractorConfig()
        if cfg.use_mock_services:
            self.apa = MockAPAClient()
            self.gec = MockGECClient()
            self.vocab = MockVocabClient()
        else:
            self.apa = apa_client or APAClient()
            self.gec = gec_client or GECClient()
            self.vocab = vocab_client or VocabClient()

        self.speech_extractor = SpeechFeatureExtractor()
        self.registry = FeatureRegistry()

    async def extract(self, sample: SpeakingSample) -> dict[str, float]:
        """
        Run all extraction for a single SpeakingSample.

        Updates sample.apa_response, sample.gec_response, sample.vocab_response
        and returns the merged feature dict.
        """
        transcript = sample.transcript or ""

        # Call external services in parallel
        apa_task = self._call_apa(sample)
        gec_task = self._call_gec(transcript)
        vocab_task = self._call_vocab(sample.prompt, transcript)

        apa_resp, gec_resp, vocab_resp = await asyncio.gather(
            apa_task, gec_task, vocab_task
        )

        sample.apa_response = apa_resp
        sample.gec_response = gec_resp
        sample.vocab_response = vocab_resp

        # Local features (no network)
        timing = self._extract_timing_metadata(sample)
        local_feats = self.speech_extractor.extract(transcript, timing)

        # Merge all features
        merged = self._merge(apa_resp.__dict__, gec_resp.__dict__, vocab_resp.__dict__, local_feats)

        # Validate & log warnings
        warnings = self.registry.validate(merged)
        for w in warnings:
            logger.debug("Feature validation: %s", w)

        sample.features = {k: merged.get(k, 0.0) for k in FEATURE_NAMES}
        return sample.features

    async def extract_batch(
        self, samples: list[SpeakingSample]
    ) -> list[dict[str, float]]:
        """Extract features for a list of samples with limited concurrency."""
        sem = asyncio.Semaphore(3)

        async def _guarded(s: SpeakingSample) -> dict[str, float]:
            async with sem:
                return await self.extract(s)

        return list(await asyncio.gather(*[_guarded(s) for s in samples]))

    def to_feature_matrix(
        self, samples: list[SpeakingSample]
    ) -> np.ndarray:
        """Return feature matrix [N, n_features] from pre-extracted samples."""
        rows = []
        for s in samples:
            rows.append([s.features.get(f, 0.0) for f in FEATURE_NAMES])
        return np.array(rows, dtype=np.float32)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    async def _call_apa(self, sample: SpeakingSample):
        try:
            if sample.audio_path:
                return await self.apa.assess_uri(sample.audio_path)
        except Exception as exc:
            logger.warning("APA service failed for %s: %s", sample.sample_id, exc)
        from data.schemas.speaking_sample import APAResponse
        return APAResponse(
            overall_score=0, phoneme_accuracy=0,
            stress_accuracy=0, intonation_score=0, fluency_score=0
        )

    async def _call_gec(self, transcript: str):
        try:
            return await self.gec.correct(transcript)
        except Exception as exc:
            logger.warning("GEC service failed: %s", exc)
            from data.schemas.speaking_sample import GECResponse
            return GECResponse(error_count=0, token_count=max(len(transcript.split()), 1),
                               error_density=0.0)

    async def _call_vocab(self, prompt: str, transcript: str):
        try:
            return await self.vocab.assess(prompt, transcript)
        except Exception as exc:
            logger.warning("Vocab service failed: %s", exc)
            from data.schemas.speaking_sample import VocabResponse
            return VocabResponse(
                ttr=0.5, cefr_distribution={}, academic_word_ratio=0.0,
                rare_word_ratio=0.0, semantic_similarity_to_prompt=0.5,
                topic_keyword_coverage=0.5
            )

    @staticmethod
    def _extract_timing_metadata(sample: SpeakingSample) -> AudioTimingMetadata | None:
        if sample.audio_duration_seconds is None:
            return None
        dur = sample.audio_duration_seconds
        words = (sample.transcript or "").split()
        return AudioTimingMetadata(
            total_duration_s=dur,
            speech_duration_s=dur * 0.85,  # heuristic if no alignment
            pause_segments=[],
        )

    @staticmethod
    def _merge(*dicts: dict) -> dict[str, float]:
        """Flatten multiple response dicts into one feature dict."""
        merged: dict[str, float] = {}
        for d in dicts:
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    merged[k] = float(v)
        return merged

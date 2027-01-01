"""
Feature Extractor: listens to the audio (pauses, transcript), then orchestrates
APA/GEC/Vocab and the local SpeechFeatureExtractor to produce the full ~40-feature vector.
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.schemas.speaking_sample import (
    APAResponse,
    AudioTimingMetadata,
    GECResponse,
    SpeakingSample,
    VocabResponse,
)
from speaking.asr import WhisperASR
from speaking.audio import load_audio, measure_timing
from speaking.features.feature_registry import FEATURE_NAMES, FeatureRegistry
from speaking.features.speech_features import SpeechFeatureExtractor
from speaking.services.apa_client import APAClient, MockAPAClient
from speaking.services.gec_client import GECClient, MockGECClient
from speaking.services.local_apa import LocalAPAClient
from speaking.services.local_gec import LocalGECClient
from speaking.services.local_vocab import LocalVocabClient
from speaking.services.vocab_client import MockVocabClient, VocabClient

logger = logging.getLogger(__name__)


@dataclass
class FeatureExtractorConfig:
    use_mock_services: bool = False
    concurrency: int = 3
    audio_base_path: str = ""  # base path prefix for relative audio_path values


class FeatureExtractor:
    """
    Full pipeline: audio → services → local features → validated feature vector.

    Usage:
        extractor = FeatureExtractor(
            LocalAPAClient(), LocalGECClient(), LocalVocabClient(), asr=WhisperASR())
        features = await extractor.extract(sample)
    """

    def __init__(
        self,
        apa_client: APAClient | LocalAPAClient | MockAPAClient | None = None,
        gec_client: GECClient | LocalGECClient | MockGECClient | None = None,
        vocab_client: VocabClient | LocalVocabClient | MockVocabClient | None = None,
        config: FeatureExtractorConfig | None = None,
        asr: WhisperASR | None = None,
    ) -> None:
        cfg = self.config = config or FeatureExtractorConfig()
        self.asr = asr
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

        Updates sample.timing, sample.transcript (if it was missing), sample.apa_response,
        sample.gec_response, sample.vocab_response and returns the merged feature dict.
        """
        await asyncio.to_thread(self._listen, sample)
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
        merged = self._merge(
            self._apa_features(apa_resp),
            self._gec_features(gec_resp),
            self._vocab_features(vocab_resp),
            local_feats,
        )

        # NaN = "not measured". Never substitute 0.0: for most features 0 is a real,
        # very bad (or very good) value and would silently bias the score.
        sample.features = {k: merged.get(k, math.nan) for k in FEATURE_NAMES}

        unavailable = [k for k, v in sample.features.items() if math.isnan(v)]
        if unavailable:
            logger.warning(
                "%s: %d/%d features unavailable: %s",
                sample.sample_id, len(unavailable), len(FEATURE_NAMES), ", ".join(unavailable),
            )
        for w in self.registry.validate(sample.features):
            logger.debug("Feature validation: %s", w)
        return sample.features

    async def extract_batch(
        self, samples: list[SpeakingSample]
    ) -> list[dict[str, float]]:
        """Extract features for a list of samples with limited concurrency."""
        sem = asyncio.Semaphore(self.config.concurrency)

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
            rows.append([s.features.get(f, math.nan) for f in FEATURE_NAMES])
        return np.array(rows, dtype=np.float32)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _audio_uri(self, sample: SpeakingSample) -> str | None:
        if not sample.audio_path or "://" in sample.audio_path:
            return sample.audio_path
        return str(Path(self.config.audio_base_path) / sample.audio_path)

    def _listen(self, sample: SpeakingSample) -> None:
        """Measure pauses and, if there is no transcript, write one. Local files only."""
        uri = self._audio_uri(sample)
        transcribe = self.asr is not None and sample.transcript is None
        if not uri or not Path(uri).is_file() or not (transcribe or sample.timing is None):
            return
        try:
            audio = load_audio(uri)
            sample.timing = sample.timing or measure_timing(audio)
            if transcribe:
                sample.transcript = self.asr.transcribe(audio)
        except Exception as exc:
            logger.warning("Could not process the audio of %s: %s", sample.sample_id, exc)

    async def _call_apa(self, sample: SpeakingSample) -> APAResponse | None:
        uri = self._audio_uri(sample)
        if not uri:
            return None
        try:
            return await self.apa.assess_uri(uri, sample.transcript)
        except Exception as exc:
            logger.warning("APA service failed for %s: %s", sample.sample_id, exc)
            return None

    async def _call_gec(self, transcript: str) -> GECResponse | None:
        try:
            return await self.gec.correct(transcript)
        except Exception as exc:
            logger.warning("GEC service failed: %s", exc)
            return None

    async def _call_vocab(self, prompt: str, transcript: str) -> VocabResponse | None:
        try:
            return await self.vocab.assess(prompt, transcript)
        except Exception as exc:
            logger.warning("Vocab service failed: %s", exc)
            return None

    # Service response field names differ from registry names, so the mapping is explicit.
    @staticmethod
    def _apa_features(r: APAResponse | None) -> dict[str, float | None]:
        if r is None:
            return {}
        return {
            "apa_overall": r.overall_score,
            "phoneme_accuracy": r.phoneme_accuracy,
            "stress_accuracy": r.stress_accuracy,
            "intonation_score": r.intonation_score,
            "fluency_score_apa": r.fluency_score,
        }

    @staticmethod
    def _gec_features(r: GECResponse | None) -> dict[str, float | None]:
        if r is None:
            return {}
        feats: dict[str, float | None] = {"gec_error_density": r.error_density}
        # Errors reported without a type breakdown -> the ratios are unknown, not 0
        if r.error_count == 0 or r.error_types:
            for kind in ("morphology", "syntax", "agreement", "tense"):
                feats[f"{kind}_error_ratio"] = (
                    r.error_types.get(kind, 0) / r.error_count if r.error_count else 0.0
                )
        return feats

    @staticmethod
    def _vocab_features(r: VocabResponse | None) -> dict[str, float | None]:
        if r is None:
            return {}
        feats: dict[str, float | None] = {
            "ttr": r.ttr,
            "academic_word_ratio": r.academic_word_ratio,
            "rare_word_ratio": r.rare_word_ratio,
            "semantic_sim_to_prompt": r.semantic_similarity_to_prompt,
            "keyword_coverage": r.topic_keyword_coverage,
            "collocations_per_100w": r.collocations_per_100w,
            "off_topic_probability": r.off_topic_probability,
        }
        if r.cefr_distribution:
            c1_plus = sum(r.cefr_distribution.get(lv, 0.0) for lv in ("C1", "C2"))
            feats["cefr_c1_plus_ratio"] = c1_plus
            feats["cefr_b2_plus_ratio"] = c1_plus + r.cefr_distribution.get("B2", 0.0)
        return feats

    @staticmethod
    def _extract_timing_metadata(sample: SpeakingSample) -> AudioTimingMetadata | None:
        if sample.timing is None and sample.audio_duration_seconds is not None:
            return AudioTimingMetadata(sample.audio_duration_seconds)  # pauses stay unknown
        return sample.timing

    @staticmethod
    def _merge(*dicts: dict[str, float | None]) -> dict[str, float]:
        """Merge feature dicts, dropping values that were not measured (None)."""
        return {k: float(v) for d in dicts for k, v in d.items() if v is not None}

"""Pronunciation assessment on this machine, with the same interface as APAClient."""
from __future__ import annotations

import asyncio
import threading
from dataclasses import asdict

import numpy as np

from data.schemas.speaking_sample import APAResponse
from speaking.audio import load_audio
from speaking.pronunciation.scorer import PronunciationScorer


class LocalAPAClient:
    """
    Usage:
        client = LocalAPAClient()
        response = await client.assess_uri("answer.m4a", transcript="I usually read books")
    """

    def __init__(self, scorer: PronunciationScorer | None = None) -> None:
        self._scorer = scorer or PronunciationScorer()
        self._lock = threading.Lock()  # one recording at a time: each one uses every core

    async def assess_bytes(self, audio_bytes: bytes, transcript: str | None = None) -> APAResponse:
        return await asyncio.to_thread(self._assess, audio_bytes, transcript)

    async def assess_uri(self, audio_uri: str, transcript: str | None = None) -> APAResponse:
        return await asyncio.to_thread(self._assess, audio_uri, transcript)

    def _assess(self, source: str | bytes, transcript: str | None) -> APAResponse:
        if not transcript:
            raise ValueError("A transcript is needed: transcribe the audio first (speaking.asr).")
        return self.assess_audio(load_audio(source), transcript)

    def assess_audio(self, audio: np.ndarray, transcript: str) -> APAResponse:
        with self._lock:
            score = self._scorer.score(audio, transcript)
        return APAResponse(
            overall_score=score.total,
            phoneme_accuracy=score.phoneme_accuracy,
            stress_accuracy=None,  # the training data cannot teach it
            intonation_score=score.prosodic,
            fluency_score=score.fluency,
            raw_response=asdict(score),
        )

    async def aclose(self) -> None:
        pass

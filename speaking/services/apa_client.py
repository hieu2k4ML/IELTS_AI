"""
APA Client: wraps the Automated Pronunciation Assessment external service.
Handles request building, retry, and response parsing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from data.schemas.speaking_sample import APAResponse

logger = logging.getLogger(__name__)


@dataclass
class APAClientConfig:
    base_url: str = "https://apa-service.internal"
    api_key: str = ""
    timeout_seconds: float = 20.0
    max_retries: int = 3


class APAClient:
    """
    Client for the Automated Pronunciation Assessment (APA) service.

    The APA service accepts audio (as bytes or reference URI) and returns
    phoneme-level pronunciation scores. This client wraps the REST interface.

    Usage:
        client = APAClient(config)
        response = await client.assess(audio_bytes, transcript, sample_rate=16000)
    """

    def __init__(self, config: APAClientConfig | None = None) -> None:
        self.config = config or APAClientConfig()
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers={"X-API-Key": self.config.api_key},
            timeout=self.config.timeout_seconds,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def assess_bytes(
        self,
        audio_bytes: bytes,
        transcript: str | None = None,
        sample_rate: int = 16000,
        content_type: str = "audio/wav",
    ) -> APAResponse:
        """
        Send audio bytes to APA service.

        Args:
            audio_bytes: raw audio data
            transcript:  optional reference transcript for aligned scoring
            sample_rate: audio sample rate in Hz

        Returns:
            APAResponse with pronunciation scores
        """
        files = {"audio": ("audio.wav", audio_bytes, content_type)}
        data: dict = {"sample_rate": str(sample_rate)}
        if transcript:
            data["transcript"] = transcript

        resp = await self._client.post("/v1/assess", files=files, data=data)
        resp.raise_for_status()
        raw = resp.json()
        return self._parse_response(raw)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def assess_uri(
        self,
        audio_uri: str,
        transcript: str | None = None,
    ) -> APAResponse:
        """Send audio URI reference to APA service."""
        payload: dict = {"audio_uri": audio_uri}
        if transcript:
            payload["transcript"] = transcript

        resp = await self._client.post("/v1/assess-uri", json=payload)
        resp.raise_for_status()
        raw = resp.json()
        return self._parse_response(raw)

    @staticmethod
    def _parse_response(raw: dict) -> APAResponse:
        return APAResponse(
            overall_score=float(raw.get("overall_score", 0)),
            phoneme_accuracy=float(raw.get("phoneme_accuracy", 0)),
            stress_accuracy=float(raw.get("stress_accuracy", 0)),
            intonation_score=float(raw.get("intonation_score", 0)),
            fluency_score=float(raw.get("fluency_score", 0)),
            raw_response=raw,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------------------
# Mock for offline testing
# ---------------------------------------------------------------------------
class MockAPAClient:
    """Deterministic mock for unit tests and offline development."""

    async def assess_bytes(self, *args, **kwargs) -> APAResponse:
        return APAResponse(
            overall_score=72.0,
            phoneme_accuracy=75.0,
            stress_accuracy=68.0,
            intonation_score=70.0,
            fluency_score=74.0,
        )

    async def assess_uri(self, *args, **kwargs) -> APAResponse:
        return await self.assess_bytes()

    async def aclose(self) -> None:
        pass

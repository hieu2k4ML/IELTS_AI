"""
GEC Client: wraps the Grammar Error Correction external service.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from data.schemas.speaking_sample import GECResponse

logger = logging.getLogger(__name__)


@dataclass
class GECClientConfig:
    base_url: str = "https://gec-service.internal"
    api_key: str = ""
    timeout_seconds: float = 15.0


class GECClient:
    """
    Client for the Grammar Error Correction (GEC) service.

    Accepts a transcript string, returns error annotations including
    error count, error density, and error-type breakdown.
    """

    def __init__(self, config: GECClientConfig | None = None) -> None:
        self.config = config or GECClientConfig()
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers={"X-API-Key": self.config.api_key},
            timeout=self.config.timeout_seconds,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def correct(self, transcript: str) -> GECResponse:
        """
        Send transcript for grammar error correction.

        Args:
            transcript: raw spoken transcript

        Returns:
            GECResponse with error counts and corrected text
        """
        resp = await self._client.post(
            "/v1/correct", json={"text": transcript}
        )
        resp.raise_for_status()
        raw = resp.json()
        return self._parse_response(raw, transcript)

    @staticmethod
    def _parse_response(raw: dict, original: str) -> GECResponse:
        tokens = max(len(original.split()), 1)
        error_count = raw["error_count"]  # missing from the reply: an error, never "no mistakes"
        return GECResponse(
            error_count=error_count,
            token_count=tokens,
            error_density=error_count / tokens * 100,
            error_types=raw.get("error_types", {}),
            corrected_transcript=raw.get("corrected_text"),
            raw_response=raw,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class MockGECClient:
    async def correct(self, transcript: str) -> GECResponse:
        tokens = len(transcript.split())
        return GECResponse(
            error_count=3,
            token_count=max(tokens, 1),
            error_density=3.0 / max(tokens, 1) * 100,
            error_types={"morphology": 2, "syntax": 1},
            corrected_transcript=transcript,
        )

    async def aclose(self) -> None:
        pass

"""
Vocab Client: wraps the Vocabulary/Relevance assessment external service.
"""
from __future__ import annotations

from dataclasses import dataclass

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from data.schemas.speaking_sample import VocabResponse


@dataclass
class VocabClientConfig:
    base_url: str = "https://vocab-service.internal"
    api_key: str = ""
    timeout_seconds: float = 15.0


class VocabClient:
    """
    Client for the Vocabulary/Relevance assessment service.

    Computes TTR, CEFR distribution, academic word ratio, and
    semantic similarity between transcript and prompt.
    """

    def __init__(self, config: VocabClientConfig | None = None) -> None:
        self.config = config or VocabClientConfig()
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers={"X-API-Key": self.config.api_key},
            timeout=self.config.timeout_seconds,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def assess(self, prompt: str, transcript: str) -> VocabResponse:
        """
        Assess vocabulary and relevance of transcript relative to prompt.

        Args:
            prompt:     IELTS speaking prompt
            transcript: candidate spoken transcript

        Returns:
            VocabResponse with lexical and relevance metrics
        """
        resp = await self._client.post(
            "/v1/assess",
            json={"prompt": prompt, "transcript": transcript},
        )
        resp.raise_for_status()
        raw = resp.json()
        return self._parse_response(raw)

    @staticmethod
    def _parse_response(raw: dict) -> VocabResponse:
        # Whatever the reply leaves out stays None = unknown
        return VocabResponse(
            ttr=raw.get("ttr"),
            cefr_distribution=raw.get("cefr_distribution", {}),
            academic_word_ratio=raw.get("academic_word_ratio"),
            rare_word_ratio=raw.get("rare_word_ratio"),
            semantic_similarity_to_prompt=raw.get("semantic_similarity"),
            topic_keyword_coverage=raw.get("keyword_coverage"),
            collocations_per_100w=raw.get("collocations_per_100w"),
            off_topic_probability=raw.get("off_topic_probability"),
            raw_response=raw,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class MockVocabClient:
    async def assess(self, prompt: str, transcript: str) -> VocabResponse:
        words = transcript.split()
        unique = set(words)
        ttr = len(unique) / max(len(words), 1)
        return VocabResponse(
            ttr=min(ttr, 1.0),
            cefr_distribution={"A2": 0.3, "B1": 0.4, "B2": 0.2, "C1": 0.1},
            academic_word_ratio=0.08,
            rare_word_ratio=0.05,
            semantic_similarity_to_prompt=0.75,
            topic_keyword_coverage=0.60,
            collocations_per_100w=3.0,
            off_topic_probability=0.05,
        )

    async def aclose(self) -> None:
        pass

"""Vocabulary and relevance on this machine, with the same interface as VocabClient."""
from __future__ import annotations

import asyncio
import threading
from dataclasses import asdict

from data.schemas.speaking_sample import VocabResponse
from speaking.language.relevance import RelevanceModel, keyword_coverage, off_topic_probability
from speaking.language.vocabulary import profile


class LocalVocabClient:
    """
    Usage:
        client = LocalVocabClient()
        response = await client.assess("Describe a book you liked.", "I'd like to talk about...")
    """

    def __init__(self, relevance: RelevanceModel | None = None) -> None:
        self._relevance = relevance or RelevanceModel()
        self._lock = threading.Lock()  # one answer at a time: each one uses every core

    async def assess(self, prompt: str, transcript: str) -> VocabResponse:
        return await asyncio.to_thread(self._assess, prompt, transcript)

    def _assess(self, prompt: str, transcript: str) -> VocabResponse:
        with self._lock:
            words = profile(transcript)
            if not words.words:
                raise ValueError("The transcript has no words.")
            similarity = self._relevance.similarity(prompt, transcript)
            return VocabResponse(
                ttr=words.ttr,
                cefr_distribution=words.cefr,
                academic_word_ratio=words.academic,
                rare_word_ratio=words.rare,
                semantic_similarity_to_prompt=similarity,
                topic_keyword_coverage=keyword_coverage(prompt, transcript),
                collocations_per_100w=None,  # no list of collocations with a clear licence
                off_topic_probability=off_topic_probability(similarity),
                raw_response=asdict(words),
            )

    async def aclose(self) -> None:
        pass

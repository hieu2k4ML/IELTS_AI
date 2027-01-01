"""Grammar checking on this machine, with the same interface as GECClient."""
from __future__ import annotations

import asyncio
import threading
from collections import Counter
from dataclasses import asdict

from data.schemas.speaking_sample import GECResponse
from speaking.language.grammar import WORD_CHOICE, GrammarChecker


class LocalGECClient:
    """
    Usage:
        client = LocalGECClient()
        response = await client.correct("She like reading book.")
    """

    def __init__(self, checker: GrammarChecker | None = None) -> None:
        self._checker = checker or GrammarChecker()
        self._lock = threading.Lock()  # one answer at a time: each one uses every core

    async def correct(self, transcript: str) -> GECResponse:
        return await asyncio.to_thread(self._correct, transcript)

    def _correct(self, transcript: str) -> GECResponse:
        with self._lock:
            sentences = self._checker.check(transcript)
        words = sum(s.words for s in sentences)
        if not words:
            raise ValueError("The transcript has no words.")
        kinds = Counter(m.kind for s in sentences for m in s.mistakes)
        word_choice = kinds.pop(WORD_CHOICE, 0)  # a matter of vocabulary, reported separately
        return GECResponse(
            error_count=kinds.total(),
            token_count=words,
            error_density=100 * kinds.total() / words,
            error_types=dict(kinds),
            corrected_transcript=" ".join(s.corrected for s in sentences),
            raw_response={"word_choice": word_choice, "sentences": [asdict(s) for s in sentences]},
        )

    async def aclose(self) -> None:
        pass

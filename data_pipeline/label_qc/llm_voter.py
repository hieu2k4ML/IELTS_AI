"""
LLM Voter: calls multiple LLMs independently to score an IELTS essay.
Each LLM is called M times to account for stochasticity.

Usage:
    voter = LLMVoter(config=LLMVoterConfig())
    votes = await voter.vote_essay(sample)
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from data.schemas.writing_sample import LLMVoteRecord, WritingCriteriaScores, WritingSample

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
IELTS_RUBRIC_PROMPT = """You are an expert IELTS examiner. Score the following essay on four criteria.
Return ONLY a JSON object with this exact structure:
{
  "tr": <float 0-9, step 0.5>,
  "cc": <float 0-9, step 0.5>,
  "lr": <float 0-9, step 0.5>,
  "gr": <float 0-9, step 0.5>,
  "overall": <float 0-9, step 0.5>,
  "reasoning": "<one sentence>"
}

Criteria:
- TR (Task Response/Achievement): Does the essay address the task fully?
- CC (Coherence & Cohesion): Logical flow, paragraphing, cohesive devices.
- LR (Lexical Resource): Range and accuracy of vocabulary.
- GR (Grammatical Range & Accuracy): Range and accuracy of grammar.

Band descriptors follow official IELTS public band descriptors.
"""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class LLMClientConfig:
    model_name: str
    api_key: str
    base_url: str | None = None
    temperature: float = 0.3
    max_tokens: int = 256
    timeout_seconds: float = 30.0


@dataclass
class LLMVoterConfig:
    """Configuration for LLM voting ensemble."""
    runs_per_model: int = 3          # M: how many times each LLM is called
    clients: list[LLMClientConfig] = field(default_factory=list)
    concurrency_limit: int = 10      # max parallel LLM calls
    cost_tracking: bool = True


# ---------------------------------------------------------------------------
# Base LLM caller (provider-agnostic via httpx)
# ---------------------------------------------------------------------------
class LLMCaller:
    def __init__(self, cfg: LLMClientConfig) -> None:
        self.cfg = cfg
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url or "https://api.openai.com",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            timeout=cfg.timeout_seconds,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def score(self, prompt: str, essay: str) -> dict:
        """Call LLM and parse JSON response. Retries up to 3 times."""
        import json

        user_content = f"PROMPT:\n{prompt}\n\nESSAY:\n{essay}"
        payload = {
            "model": self.cfg.model_name,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": IELTS_RUBRIC_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        resp = await self._client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]

        # Strip markdown code fences if present
        content = content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        return json.loads(content.strip())

    async def aclose(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------------------
# LLM Voter
# ---------------------------------------------------------------------------
class LLMVoter:
    """
    Orchestrates N LLMs × M runs to produce a vote matrix for one essay.

    Vote matrix shape: [N_models × M_runs] → each cell is a WritingCriteriaScores.
    """

    def __init__(self, config: LLMVoterConfig) -> None:
        self.config = config
        self._callers: list[LLMCaller] = [
            LLMCaller(c) for c in config.clients
        ]
        self._semaphore = asyncio.Semaphore(config.concurrency_limit)

    async def _single_vote(
        self,
        caller: LLMCaller,
        run_index: int,
        prompt: str,
        essay: str,
    ) -> LLMVoteRecord | None:
        async with self._semaphore:
            try:
                raw = await caller.score(prompt, essay)
                criteria = WritingCriteriaScores(
                    tr=raw["tr"], cc=raw["cc"],
                    lr=raw["lr"], gr=raw["gr"],
                )
                return LLMVoteRecord(
                    model_name=caller.cfg.model_name,
                    run_index=run_index,
                    criteria=criteria,
                    overall=float(raw["overall"]),
                    reasoning=raw.get("reasoning"),
                )
            except Exception as exc:
                logger.warning(
                    "LLM vote failed [model=%s run=%d]: %s",
                    caller.cfg.model_name, run_index, exc
                )
                return None

    async def vote_essay(self, sample: WritingSample) -> list[LLMVoteRecord]:
        """
        Run all LLMs × runs concurrently for a single essay.

        Returns:
            list of LLMVoteRecord (failures excluded, logged as warnings).
        """
        tasks = [
            self._single_vote(caller, run_i, sample.prompt, sample.essay)
            for caller in self._callers
            for run_i in range(self.config.runs_per_model)
        ]
        results = await asyncio.gather(*tasks)
        votes = [r for r in results if r is not None]
        logger.info(
            "Essay %s: %d/%d votes collected",
            sample.sample_id, len(votes),
            len(self._callers) * self.config.runs_per_model
        )
        return votes

    async def vote_batch(
        self, samples: list[WritingSample], max_concurrency: int = 4
    ) -> dict[str, list[LLMVoteRecord]]:
        """
        Vote a batch of essays with limited concurrency across essays.

        Returns:
            dict mapping sample_id → list of votes
        """
        sem = asyncio.Semaphore(max_concurrency)

        async def _guarded(s: WritingSample):
            async with sem:
                return s.sample_id, await self.vote_essay(s)

        pairs = await asyncio.gather(*[_guarded(s) for s in samples])
        return dict(pairs)

    async def aclose(self) -> None:
        await asyncio.gather(*[c.aclose() for c in self._callers])

"""
LLM Generator: uses an LLM to synthesize high-band IELTS essays
for underrepresented bands (typically 7.5, 8.0, 8.5).

The generated essays are labelled with the target band and require
QC validation before being added to the training set.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from data.schemas.writing_sample import WritingCriteriaScores, WritingSample

logger = logging.getLogger(__name__)


GENERATION_SYSTEM_PROMPT = """You are an expert IELTS examiner and skilled academic writer.
Generate a realistic IELTS Writing Task 2 essay that would score at band {band} across all four criteria:
TR (Task Response), CC (Coherence & Cohesion), LR (Lexical Resource), GR (Grammatical Range & Accuracy).

Rules:
- The essay must directly address the prompt.
- Length: 250–350 words for Task 1, 280–380 words for Task 2.
- Style must be consistent with a non-native English speaker at the given band.
- Do NOT include any preamble or explanation — output ONLY the essay text.
"""


@dataclass
class LLMGeneratorConfig:
    model_name: str = "gpt-4o"
    api_key: str = ""
    base_url: str = "https://api.openai.com"
    temperature: float = 0.9          # higher temp for diversity
    max_tokens: int = 600
    timeout_seconds: float = 45.0
    concurrency_limit: int = 5
    min_word_count: int = 200
    max_word_count: int = 450
    bands_to_generate: list[float] = field(
        default_factory=lambda: [7.0, 7.5, 8.0, 8.5]
    )


class LLMGenerator:
    """
    Generates synthetic high-band IELTS essays via an LLM.

    Usage:
        gen = LLMGenerator(config)
        samples = await gen.generate(prompts=prompt_list, band=8.0, n=20)
    """

    def __init__(self, config: LLMGeneratorConfig) -> None:
        self.config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=config.timeout_seconds,
        )
        self._semaphore = asyncio.Semaphore(config.concurrency_limit)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def _generate_one(self, prompt: str, band: float) -> str | None:
        """Call LLM to generate one essay. Returns essay text or None on failure."""
        system = GENERATION_SYSTEM_PROMPT.format(band=band)
        payload = {
            "model": self.config.model_name,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"PROMPT:\n{prompt}"},
            ],
        }
        async with self._semaphore:
            resp = await self._client.post("/v1/chat/completions", json=payload)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
        return text if text else None

    def _is_valid_essay(self, text: str) -> bool:
        words = len(text.split())
        return self.config.min_word_count <= words <= self.config.max_word_count

    def _make_sample(
        self, essay_text: str, prompt: str, band: float, task_type: str
    ) -> WritingSample:
        """Wrap generated text in a WritingSample with target band scores."""
        scores = WritingCriteriaScores(tr=band, cc=band, lr=band, gr=band)
        return WritingSample(
            sample_id=f"llmgen_{uuid.uuid4().hex[:8]}",
            task_type=task_type,  # type: ignore[arg-type]
            prompt=prompt,
            essay=essay_text,
            human_scores=scores,
            human_overall=band,
            is_augmented=True,
            augmentation_method="llm_generated",
        )

    async def generate(
        self,
        prompts: list[str],
        band: float,
        n: int,
        task_type: str = "task2",
    ) -> list[WritingSample]:
        """
        Generate n essays for a given band, sampling prompts cyclically.

        Args:
            prompts: pool of IELTS writing prompts to use
            band: target band score (e.g. 7.5)
            n: number of essays to generate
            task_type: "task1" or "task2"

        Returns:
            list of validated WritingSample (may be < n if some fail validation)
        """
        if not prompts:
            raise ValueError("prompts list must not be empty.")

        tasks = [
            self._generate_one(prompts[i % len(prompts)], band)
            for i in range(n)
        ]
        raw_texts = await asyncio.gather(*tasks, return_exceptions=True)

        samples: list[WritingSample] = []
        for i, result in enumerate(raw_texts):
            if isinstance(result, Exception):
                logger.warning("Generation failed for item %d: %s", i, result)
                continue
            if result and self._is_valid_essay(result):
                samples.append(
                    self._make_sample(result, prompts[i % len(prompts)], band, task_type)
                )
            else:
                logger.debug("Generated essay %d failed word-count validation, skipping.", i)

        logger.info(
            "Generated %d/%d valid essays for band %.1f",
            len(samples), n, band
        )
        return samples

    async def generate_for_deficit_bands(
        self,
        prompts: list[str],
        deficits: dict[float, int],
        task_type: str = "task2",
    ) -> list[WritingSample]:
        """Generate essays for all deficit bands at once."""
        all_samples: list[WritingSample] = []
        for band, n_needed in deficits.items():
            if band not in self.config.bands_to_generate:
                logger.info("Band %.1f not in generator config, skipping.", band)
                continue
            samples = await self.generate(prompts, band, n_needed, task_type)
            all_samples.extend(samples)
        return all_samples

    async def aclose(self) -> None:
        await self._client.aclose()

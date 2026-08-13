"""
Essay Mixer: creates augmented samples by blending parts of high and
low quality essays to produce intermediate-band training examples.

Strategy:
    - Take a high-band essay (band ≥ high_threshold) and a low-band essay
      (band ≤ low_threshold) and splice them at the paragraph level.
    - The mixed essay gets scores interpolated from the two parents
      weighted by the proportion of paragraphs from each source.
"""
from __future__ import annotations

import random
import uuid
from dataclasses import dataclass

from data.schemas.writing_sample import WritingCriteriaScores, WritingSample


@dataclass
class EssayMixerConfig:
    high_band_threshold: float = 7.0
    low_band_threshold: float = 5.0
    n_pairs: int = 100             # how many pairs to mix per call
    min_paragraphs: int = 2        # skip essays shorter than this
    seed: int = 42


def _split_paragraphs(text: str) -> list[str]:
    """Split essay into non-empty paragraphs."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _interpolate_scores(
    scores_a: WritingCriteriaScores,
    scores_b: WritingCriteriaScores,
    alpha: float,  # weight for scores_a
) -> WritingCriteriaScores:
    """Linearly interpolate two criterion score sets."""
    def interp(va: float, vb: float) -> float:
        raw = alpha * va + (1 - alpha) * vb
        return round(raw * 2) / 2  # snap to 0.5

    return WritingCriteriaScores(
        tr=interp(scores_a.tr, scores_b.tr),
        cc=interp(scores_a.cc, scores_b.cc),
        lr=interp(scores_a.lr, scores_b.lr),
        gr=interp(scores_a.gr, scores_b.gr),
    )


class EssayMixer:
    """
    Generates augmented essays by splicing paragraphs from two parent essays.

    Usage:
        mixer = EssayMixer()
        new_samples = mixer.mix(all_samples, band=6.0, n_needed=50)
    """

    def __init__(self, config: EssayMixerConfig | None = None) -> None:
        self.config = config or EssayMixerConfig()
        random.seed(self.config.seed)

    def _pick_pools(
        self, samples: list[WritingSample]
    ) -> tuple[list[WritingSample], list[WritingSample]]:
        """Return (high_pool, low_pool) filtered by band thresholds."""
        cfg = self.config
        high = [s for s in samples if s.human_overall >= cfg.high_band_threshold]
        low = [s for s in samples if s.human_overall <= cfg.low_band_threshold]
        return high, low

    def _mix_pair(
        self,
        high: WritingSample,
        low: WritingSample,
        target_band: float | None = None,
    ) -> WritingSample | None:
        """Mix one high+low pair into a new sample."""
        cfg = self.config
        paras_h = _split_paragraphs(high.essay)
        paras_l = _split_paragraphs(low.essay)

        if len(paras_h) < cfg.min_paragraphs or len(paras_l) < cfg.min_paragraphs:
            return None

        # Randomly splice: first N paragraphs from high, rest from low
        n_from_high = random.randint(1, len(paras_h) - 1)
        mixed_paras = paras_h[:n_from_high] + paras_l[1:]  # skip intro of low
        alpha = n_from_high / (n_from_high + max(1, len(paras_l) - 1))

        mixed_essay = "\n\n".join(mixed_paras)
        mixed_scores = _interpolate_scores(high.human_scores, low.human_scores, alpha)
        mixed_overall = round((alpha * high.human_overall + (1 - alpha) * low.human_overall) * 2) / 2

        new_id = f"mix_{uuid.uuid4().hex[:8]}"
        return WritingSample(
            sample_id=new_id,
            task_type=high.task_type,
            prompt=high.prompt,
            essay=mixed_essay,
            human_scores=mixed_scores,
            human_overall=mixed_overall,
            is_augmented=True,
            augmentation_method="essay_mix",
            source_sample_ids=[high.sample_id, low.sample_id],
        )

    def mix(
        self,
        samples: list[WritingSample],
        band: float | None = None,
        n_needed: int | None = None,
    ) -> list[WritingSample]:
        """
        Generate mixed essays.

        Args:
            samples: full dataset to draw parents from
            band: if provided, pairs are weighted toward producing this band
            n_needed: max number of mixed samples to produce

        Returns:
            list of new augmented WritingSample
        """
        high_pool, low_pool = self._pick_pools(samples)
        if not high_pool or not low_pool:
            return []

        n_target = n_needed or self.config.n_pairs
        results: list[WritingSample] = []

        attempts = 0
        while len(results) < n_target and attempts < n_target * 5:
            h = random.choice(high_pool)
            l = random.choice(low_pool)
            mixed = self._mix_pair(h, l, target_band=band)
            if mixed is not None:
                results.append(mixed)
            attempts += 1

        return results

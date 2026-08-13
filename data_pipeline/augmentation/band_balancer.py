"""
Band Balancer: analyses band distribution and resamples to achieve
a more uniform or target distribution.

Strategy:
    1. Compute current histogram of human_overall across samples.
    2. Identify minority bands (count < target_count_per_band).
    3. Upsample minority band samples via:
       - Random duplication (fast, baseline)
       - Pointer list for essay_mixer / llm_generator (deferred to other modules)
"""
from __future__ import annotations

import collections
import logging
import random
from dataclasses import dataclass, field
from typing import Callable

from data.schemas.writing_sample import WritingSample

logger = logging.getLogger(__name__)

# Valid IELTS band endpoints for rounding to 0.5
VALID_BANDS: list[float] = [b / 2 for b in range(0, 19)]  # 0.0 .. 9.0


def round_to_half(score: float) -> float:
    return round(score * 2) / 2


@dataclass
class BandBalancerConfig:
    """Configuration for band distribution balancing."""
    target_count_per_band: int = 200        # desired sample count per band
    upsample_by_duplication: bool = True    # quick duplicate for deficit
    max_duplication_ratio: float = 3.0      # never upsample > 3× original
    seed: int = 42
    min_band: float = 3.0                   # ignore bands below this (very rare in practice)
    max_band: float = 8.5                   # ignore bands above this


@dataclass
class BalancerReport:
    """Summary of balancing operation."""
    original_distribution: dict[float, int]
    final_distribution: dict[float, int]
    n_added: int
    n_original: int
    upsample_ids: list[str] = field(default_factory=list)
    deficit_bands: list[float] = field(default_factory=list)


class BandBalancer:
    """
    Analyses and rebalances IELTS band distribution.

    Usage:
        balancer = BandBalancer()
        balanced_samples, report = balancer.balance(samples)
    """

    def __init__(self, config: BandBalancerConfig | None = None) -> None:
        self.config = config or BandBalancerConfig()
        random.seed(self.config.seed)

    def get_distribution(self, samples: list[WritingSample]) -> dict[float, int]:
        """Return {band: count} for the overall scores."""
        dist: dict[float, int] = collections.Counter(
            round_to_half(s.human_overall) for s in samples
        )
        return dict(sorted(dist.items()))

    def get_deficit_bands(
        self, dist: dict[float, int]
    ) -> dict[float, int]:
        """Return {band: deficit_count} for bands within [min_band, max_band]."""
        cfg = self.config
        deficits = {}
        for band in VALID_BANDS:
            if not (cfg.min_band <= band <= cfg.max_band):
                continue
            count = dist.get(band, 0)
            if count < cfg.target_count_per_band:
                deficits[band] = cfg.target_count_per_band - count
        return deficits

    def _duplicate_upsample(
        self,
        pool: list[WritingSample],
        n_needed: int,
        band: float,
    ) -> list[WritingSample]:
        """Simple random duplication with augmentation metadata."""
        cfg = self.config
        max_extra = int(len(pool) * (cfg.max_duplication_ratio - 1))
        n_actual = min(n_needed, max_extra)
        if n_actual < n_needed:
            logger.warning(
                "Band %.1f: can only add %d via duplication (needed %d, max_ratio=%.1f).",
                band, n_actual, n_needed, cfg.max_duplication_ratio
            )

        chosen = random.choices(pool, k=n_actual)
        new_samples = []
        for i, s in enumerate(chosen):
            # Shallow copy + mark as augmented
            ns = s.model_copy(deep=True)
            ns.sample_id = f"{s.sample_id}_dup{i}"
            ns.is_augmented = True
            ns.augmentation_method = "upsample_duplicate"
            ns.source_sample_ids = [s.sample_id]
            new_samples.append(ns)
        return new_samples

    def balance(
        self,
        samples: list[WritingSample],
        extra_generator: Callable[[float, int], list[WritingSample]] | None = None,
    ) -> tuple[list[WritingSample], BalancerReport]:
        """
        Balance band distribution.

        Args:
            samples: original sample list
            extra_generator: optional callback(band, n_needed) → list[WritingSample]
                Used by essay_mixer or llm_generator to produce richer augmentations.

        Returns:
            (balanced_samples, report)
        """
        cfg = self.config
        original_dist = self.get_distribution(samples)
        deficits = self.get_deficit_bands(original_dist)

        # Group samples by band
        band_pools: dict[float, list[WritingSample]] = collections.defaultdict(list)
        for s in samples:
            band_pools[round_to_half(s.human_overall)].append(s)

        added: list[WritingSample] = []
        upsample_ids: list[str] = []

        for band, deficit in sorted(deficits.items()):
            pool = band_pools.get(band, [])
            if not pool:
                logger.warning("Band %.1f has 0 samples, cannot upsample.", band)
                continue

            if extra_generator is not None:
                try:
                    generated = extra_generator(band, deficit)
                    added.extend(generated)
                    upsample_ids.extend(s.sample_id for s in generated)
                    remaining = max(0, deficit - len(generated))
                except Exception as exc:
                    logger.warning("extra_generator failed for band %.1f: %s", band, exc)
                    remaining = deficit
            else:
                remaining = deficit

            if remaining > 0 and cfg.upsample_by_duplication:
                duped = self._duplicate_upsample(pool, remaining, band)
                added.extend(duped)
                upsample_ids.extend(s.sample_id for s in duped)

        balanced = samples + added
        final_dist = self.get_distribution(balanced)

        report = BalancerReport(
            original_distribution=original_dist,
            final_distribution=final_dist,
            n_added=len(added),
            n_original=len(samples),
            upsample_ids=upsample_ids,
            deficit_bands=list(deficits.keys()),
        )
        logger.info(
            "Balancing complete: %d → %d samples (%d added)",
            len(samples), len(balanced), len(added)
        )
        return balanced, report

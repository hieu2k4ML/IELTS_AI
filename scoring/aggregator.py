"""
IELTS Score Aggregator: implements the official IELTS band aggregation formula.

Writing:
    overall = round_half((task1_mean + 2 * task2_mean) / 3)
    where task_mean = mean(TR, CC, LR, GR) for that task

Speaking:
    overall = round_half(mean(PR, FC, LR, GR))
    NOTE: Part 3 is weighted higher than Part 1 in internal weighting
    (see PART_WEIGHTS below — this is an internal heuristic, not IELTS official)

IELTS Rounding Rule:
    x.25+ → x.5, x.75+ → (x+1).0
    Equivalently: round to nearest 0.5
    e.g. 6.24 → 6.0, 6.25 → 6.5, 6.74 → 6.5, 6.75 → 7.0
"""
from __future__ import annotations

import math

from dataclasses import dataclass


# Internal heuristic weights for Speaking parts
# Part 3 (Discussion) is considered more diagnostic → higher weight
PART_WEIGHTS: dict[str, float] = {
    "part1": 0.25,
    "part2": 0.35,
    "part3": 0.40,
}

# Writing task weights (IELTS official)
TASK_WEIGHTS: dict[str, float] = {
    "task1": 1.0,
    "task2": 2.0,
}


def round_half(score: float) -> float:
    """
    IELTS standard rounding to nearest 0.5 band.

    Uses floor-based rounding (NOT Python banker's round) so that:
        6.24 → 6.0   (6.24*2=12.48, floor(12.48+0.5)=floor(12.98)=12 → 6.0)
        6.25 → 6.5   (6.25*2=12.50, floor(12.50+0.5)=floor(13.00)=13 → 6.5)
        6.74 → 6.5   (6.74*2=13.48, floor(13.48+0.5)=floor(13.98)=13 → 6.5)
        6.75 → 7.0   (6.75*2=13.50, floor(13.50+0.5)=floor(14.00)=14 → 7.0)
        9.1  → 9.0   (clipped)
    """
    score = max(0.0, min(9.0, score))
    return math.floor(score * 2 + 0.5) / 2


@dataclass
class WritingOverallResult:
    task1_overall: float        # mean of task1 criteria
    task2_overall: float        # mean of task2 criteria
    band_overall: float         # IELTS official aggregated & rounded
    task1_criteria: dict[str, float]
    task2_criteria: dict[str, float]


@dataclass
class SpeakingOverallResult:
    part_scores: dict[str, dict[str, float]]  # {part: {criterion: score}}
    weighted_criteria: dict[str, float]        # weighted mean per criterion
    band_overall: float                         # rounded overall


class IELTSAggregator:
    """
    Aggregates per-criterion, per-task/part scores into IELTS band overall.
    """

    # ── Writing ──────────────────────────────────────────────────────────────
    @staticmethod
    def aggregate_writing(
        task1_criteria: dict[str, float],
        task2_criteria: dict[str, float],
    ) -> WritingOverallResult:
        """
        Compute IELTS Writing overall.

        IELTS formula:
            task_mean = mean(TR, CC, LR, GR)
            overall = round_half( (task1_mean * 1 + task2_mean * 2) / 3 )
        """
        criteria = ("tr", "cc", "lr", "gr")

        task1_mean = sum(task1_criteria[c] for c in criteria) / len(criteria)
        task2_mean = sum(task2_criteria[c] for c in criteria) / len(criteria)

        w1 = TASK_WEIGHTS["task1"]
        w2 = TASK_WEIGHTS["task2"]
        raw_overall = (task1_mean * w1 + task2_mean * w2) / (w1 + w2)
        band = round_half(raw_overall)

        return WritingOverallResult(
            task1_overall=round_half(task1_mean),
            task2_overall=round_half(task2_mean),
            band_overall=band,
            task1_criteria=task1_criteria,
            task2_criteria=task2_criteria,
        )

    @staticmethod
    def aggregate_speaking(
        part_scores: dict[str, dict[str, float]],
        part_weights: dict[str, float] | None = None,
    ) -> SpeakingOverallResult:
        """
        Compute IELTS Speaking overall.

        Args:
            part_scores:   {"part1": {"pr": x, "fc": x, ...}, "part2": ..., "part3": ...}
            part_weights:  override default PART_WEIGHTS if needed

        Returns:
            SpeakingOverallResult with weighted criterion means and rounded overall
        """
        weights = part_weights or PART_WEIGHTS
        criteria = ("pr", "fc", "lr", "gr")

        # Normalise weights to sum to 1
        available_parts = [p for p in part_scores if p in weights]
        total_weight = sum(weights[p] for p in available_parts)
        norm_weights = {p: weights[p] / total_weight for p in available_parts}

        # Weighted mean per criterion
        weighted_criteria: dict[str, float] = {}
        for c in criteria:
            weighted_criteria[c] = sum(
                norm_weights[p] * part_scores[p].get(c, 0.0)
                for p in available_parts
            )

        raw_overall = sum(weighted_criteria[c] for c in criteria) / len(criteria)
        band = round_half(raw_overall)

        return SpeakingOverallResult(
            part_scores=part_scores,
            weighted_criteria=weighted_criteria,
            band_overall=band,
        )

    @staticmethod
    def aggregate_speaking_single_part(
        criteria_scores: dict[str, float],
    ) -> float:
        """
        Aggregate Speaking overall when only one combined result is available
        (no per-part breakdown). Used for single-submission inference.
        """
        criteria = ("pr", "fc", "lr", "gr")
        raw = sum(criteria_scores[c] for c in criteria) / len(criteria)
        return round_half(raw)

    @staticmethod
    def ielts_overall_from_writing_speaking(
        writing_band: float,
        speaking_band: float,
    ) -> float:
        """
        Compute IELTS Academic overall from Writing + Speaking only.
        (Placeholder — full IELTS includes Listening and Reading.)
        Returns rounded mean.
        """
        return round_half((writing_band + speaking_band) / 2)

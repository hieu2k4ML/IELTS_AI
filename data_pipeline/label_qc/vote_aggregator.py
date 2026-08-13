"""
Vote Aggregator: summarises LLMVoteRecord lists into divergence scores
and consensus estimates.

Key outputs per essay:
    - mean_scores   : mean across all votes per criterion
    - std_scores    : std across all votes (within-ensemble disagreement)
    - divergence    : scalar divergence relative to human label
    - consensus_band: rounded consensus estimate
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

import numpy as np

from data.schemas.writing_sample import LLMVoteRecord, WritingCriteriaScores


CRITERIA = ("tr", "cc", "lr", "gr")


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------
@dataclass
class VoteStats:
    """Per-criterion aggregated statistics across all LLM votes."""
    mean: WritingCriteriaScores
    std: dict[str, float]            # std per criterion
    inter_model_std: dict[str, float]  # std between model means
    intra_model_std: dict[str, float]  # average within-model std
    overall_mean: float
    overall_std: float
    n_votes: int


@dataclass
class DivergenceReport:
    """
    Divergence between LLM consensus and human label.
    Used by QCFilter to decide AGREE / REVIEW / REJECT.
    """
    vote_stats: VoteStats
    human_scores: WritingCriteriaScores
    human_overall: float

    # Scalar distances
    mean_abs_delta: float            # mean |llm_mean - human| across criteria
    max_abs_delta: float             # max  |llm_mean - human| across criteria
    within_ensemble_dispersion: float  # mean std across criteria

    # Combined divergence score (higher = more suspicious)
    divergence_score: float

    def to_dict(self) -> dict:
        return {
            "n_votes": self.vote_stats.n_votes,
            "mean_abs_delta": self.mean_abs_delta,
            "max_abs_delta": self.max_abs_delta,
            "within_ensemble_dispersion": self.within_ensemble_dispersion,
            "divergence_score": self.divergence_score,
            "llm_mean_tr": self.vote_stats.mean.tr,
            "llm_mean_cc": self.vote_stats.mean.cc,
            "llm_mean_lr": self.vote_stats.mean.lr,
            "llm_mean_gr": self.vote_stats.mean.gr,
            "llm_mean_overall": self.vote_stats.overall_mean,
        }


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------
class VoteAggregator:
    """
    Aggregates a list of LLMVoteRecords into VoteStats and DivergenceReport.

    divergence_score = w_delta * mean_abs_delta + w_disp * within_ensemble_dispersion
    Both weights tunable; defaults calibrated on internal validation.
    """

    def __init__(
        self,
        weight_delta: float = 0.7,
        weight_dispersion: float = 0.3,
    ) -> None:
        self.weight_delta = weight_delta
        self.weight_dispersion = weight_dispersion

    # ------------------------------------------------------------------
    # Core stats
    # ------------------------------------------------------------------
    def compute_vote_stats(self, votes: list[LLMVoteRecord]) -> VoteStats:
        if not votes:
            raise ValueError("Cannot aggregate empty vote list.")

        all_scores: dict[str, list[float]] = {c: [] for c in CRITERIA}
        all_overall: list[float] = []

        model_groups: dict[str, dict[str, list[float]]] = {}

        for v in votes:
            for c in CRITERIA:
                all_scores[c].append(getattr(v.criteria, c))
            all_overall.append(v.overall)
            mg = model_groups.setdefault(v.model_name, {c: [] for c in CRITERIA})
            for c in CRITERIA:
                mg[c].append(getattr(v.criteria, c))

        # Global mean & std
        mean_vals = {c: statistics.mean(all_scores[c]) for c in CRITERIA}
        std_vals = {
            c: statistics.stdev(all_scores[c]) if len(all_scores[c]) > 1 else 0.0
            for c in CRITERIA
        }

        # Inter-model std (std of per-model means)
        model_means: dict[str, dict[str, float]] = {
            m: {c: statistics.mean(scores) for c, scores in crit_map.items()}
            for m, crit_map in model_groups.items()
        }
        inter_model_std = {}
        intra_model_std = {}
        for c in CRITERIA:
            m_means_c = [model_means[m][c] for m in model_means]
            inter_model_std[c] = statistics.stdev(m_means_c) if len(m_means_c) > 1 else 0.0
            intra_stds = [
                statistics.stdev(model_groups[m][c]) if len(model_groups[m][c]) > 1 else 0.0
                for m in model_groups
            ]
            intra_model_std[c] = statistics.mean(intra_stds) if intra_stds else 0.0

        return VoteStats(
            mean=WritingCriteriaScores(**{c: round(mean_vals[c] * 2) / 2 for c in CRITERIA}),
            std=std_vals,
            inter_model_std=inter_model_std,
            intra_model_std=intra_model_std,
            overall_mean=statistics.mean(all_overall),
            overall_std=statistics.stdev(all_overall) if len(all_overall) > 1 else 0.0,
            n_votes=len(votes),
        )

    # ------------------------------------------------------------------
    # Divergence relative to human label
    # ------------------------------------------------------------------
    def compute_divergence(
        self,
        votes: list[LLMVoteRecord],
        human_scores: WritingCriteriaScores,
        human_overall: float,
    ) -> DivergenceReport:
        stats = self.compute_vote_stats(votes)

        deltas = [
            abs(getattr(stats.mean, c) - getattr(human_scores, c))
            for c in CRITERIA
        ]
        mean_abs_delta = float(np.mean(deltas))
        max_abs_delta = float(np.max(deltas))
        within_dispersion = float(np.mean(list(stats.std.values())))

        divergence_score = (
            self.weight_delta * mean_abs_delta
            + self.weight_dispersion * within_dispersion
        )

        return DivergenceReport(
            vote_stats=stats,
            human_scores=human_scores,
            human_overall=human_overall,
            mean_abs_delta=mean_abs_delta,
            max_abs_delta=max_abs_delta,
            within_ensemble_dispersion=within_dispersion,
            divergence_score=divergence_score,
        )

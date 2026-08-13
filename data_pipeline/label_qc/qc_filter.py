"""
QC Filter: applies divergence thresholds to label each sample
AGREE / REVIEW / REJECT and exports a QC report.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from data.schemas.writing_sample import WritingQCLabel, WritingSample
from data_pipeline.label_qc.vote_aggregator import DivergenceReport, VoteAggregator

logger = logging.getLogger(__name__)


@dataclass
class QCFilterConfig:
    """Thresholds for label quality control."""
    reject_divergence: float = 1.5   # divergence_score above this → REJECT
    review_divergence: float = 0.8   # divergence_score above this → REVIEW
    reject_max_delta: float = 2.0    # max |llm_mean - human| above this → REJECT
    review_max_delta: float = 1.0    # max |llm_mean - human| above this → REVIEW
    min_votes_required: int = 3      # fewer votes → REVIEW (not enough confidence)


@dataclass
class QCReport:
    """Summary statistics of a QC run."""
    total: int
    n_agree: int
    n_review: int
    n_reject: int
    mean_divergence_all: float
    mean_divergence_agree: float
    flagged_ids: list[str] = field(default_factory=list)
    rejected_ids: list[str] = field(default_factory=list)

    def print_summary(self) -> None:
        print(
            f"\n{'='*50}\n"
            f"QC Report\n"
            f"  Total   : {self.total}\n"
            f"  AGREE   : {self.n_agree} ({100*self.n_agree/self.total:.1f}%)\n"
            f"  REVIEW  : {self.n_review} ({100*self.n_review/self.total:.1f}%)\n"
            f"  REJECT  : {self.n_reject} ({100*self.n_reject/self.total:.1f}%)\n"
            f"  Mean divergence (all)   : {self.mean_divergence_all:.3f}\n"
            f"  Mean divergence (agree) : {self.mean_divergence_agree:.3f}\n"
            f"{'='*50}"
        )


class QCFilter:
    """
    Applies thresholds to DivergenceReports to assign WritingQCLabel.

    Usage:
        qc = QCFilter(config=QCFilterConfig())
        labelled_samples, report = qc.filter_dataset(samples, divergence_map)
    """

    def __init__(self, config: QCFilterConfig | None = None) -> None:
        self.config = config or QCFilterConfig()
        self.aggregator = VoteAggregator()

    def _classify(self, report: DivergenceReport, n_votes: int) -> WritingQCLabel:
        cfg = self.config

        if n_votes < cfg.min_votes_required:
            return WritingQCLabel.REVIEW

        if (
            report.divergence_score >= cfg.reject_divergence
            or report.max_abs_delta >= cfg.reject_max_delta
        ):
            return WritingQCLabel.REJECT

        if (
            report.divergence_score >= cfg.review_divergence
            or report.max_abs_delta >= cfg.review_max_delta
        ):
            return WritingQCLabel.REVIEW

        return WritingQCLabel.AGREE

    def label_sample(
        self,
        sample: WritingSample,
        divergence_report: DivergenceReport,
    ) -> WritingSample:
        """Assign qc_label and qc_divergence_score in-place (returns modified sample)."""
        label = self._classify(divergence_report, divergence_report.vote_stats.n_votes)
        sample.qc_label = label
        sample.qc_divergence_score = divergence_report.divergence_score
        return sample

    def filter_dataset(
        self,
        samples: list[WritingSample],
        divergence_map: dict[str, DivergenceReport],
    ) -> tuple[list[WritingSample], QCReport]:
        """
        Label all samples and return (labelled_samples, report).

        Args:
            samples: list of WritingSample (mutated in-place with labels)
            divergence_map: sample_id → DivergenceReport from VoteAggregator
        """
        labelled = []
        all_div, agree_div = [], []
        flagged_ids, rejected_ids = [], []

        for s in samples:
            if s.sample_id not in divergence_map:
                logger.warning("No divergence report for %s, marking REVIEW", s.sample_id)
                s.qc_label = WritingQCLabel.REVIEW
                s.qc_divergence_score = None
                labelled.append(s)
                flagged_ids.append(s.sample_id)
                continue

            rep = divergence_map[s.sample_id]
            self.label_sample(s, rep)
            all_div.append(rep.divergence_score)

            if s.qc_label == WritingQCLabel.AGREE:
                agree_div.append(rep.divergence_score)
            elif s.qc_label == WritingQCLabel.REVIEW:
                flagged_ids.append(s.sample_id)
            else:
                rejected_ids.append(s.sample_id)

            labelled.append(s)

        n = len(labelled)
        report = QCReport(
            total=n,
            n_agree=sum(s.qc_label == WritingQCLabel.AGREE for s in labelled),
            n_review=sum(s.qc_label == WritingQCLabel.REVIEW for s in labelled),
            n_reject=sum(s.qc_label == WritingQCLabel.REJECT for s in labelled),
            mean_divergence_all=sum(all_div) / len(all_div) if all_div else 0.0,
            mean_divergence_agree=sum(agree_div) / len(agree_div) if agree_div else 0.0,
            flagged_ids=flagged_ids,
            rejected_ids=rejected_ids,
        )
        return labelled, report

    def to_dataframe(
        self,
        samples: list[WritingSample],
        divergence_map: dict[str, DivergenceReport],
    ) -> pd.DataFrame:
        """Export a DataFrame for analysis / manual review."""
        rows = []
        for s in samples:
            row: dict = {
                "sample_id": s.sample_id,
                "task_type": s.task_type,
                "qc_label": s.qc_label.value if hasattr(s.qc_label, "value") else s.qc_label,
                "qc_divergence": s.qc_divergence_score,
                "human_tr": s.human_scores.tr,
                "human_cc": s.human_scores.cc,
                "human_lr": s.human_scores.lr,
                "human_gr": s.human_scores.gr,
                "human_overall": s.human_overall,
            }
            if s.sample_id in divergence_map:
                rep = divergence_map[s.sample_id]
                row.update({
                    "llm_mean_tr": rep.vote_stats.mean.tr,
                    "llm_mean_cc": rep.vote_stats.mean.cc,
                    "llm_mean_lr": rep.vote_stats.mean.lr,
                    "llm_mean_gr": rep.vote_stats.mean.gr,
                    "mean_abs_delta": rep.mean_abs_delta,
                    "max_abs_delta": rep.max_abs_delta,
                    "within_dispersion": rep.within_ensemble_dispersion,
                })
            rows.append(row)
        return pd.DataFrame(rows)

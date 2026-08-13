"""Tests for QC filter logic."""
import pytest
import numpy as np

from data.schemas.writing_sample import WritingCriteriaScores, WritingSample, WritingQCLabel
from data_pipeline.label_qc.vote_aggregator import DivergenceReport, VoteAggregator, VoteStats
from data_pipeline.label_qc.qc_filter import QCFilter, QCFilterConfig


def _make_sample(sid: str, overall: float = 6.0) -> WritingSample:
    scores = WritingCriteriaScores(tr=overall, cc=overall, lr=overall, gr=overall)
    return WritingSample(
        sample_id=sid,
        task_type="task2",
        prompt="Discuss the advantages and disadvantages.",
        essay="This is a test essay with enough words to pass. " * 20,
        human_scores=scores,
        human_overall=overall,
    )


def _make_report(divergence: float, max_delta: float, n_votes: int = 5) -> DivergenceReport:
    scores = WritingCriteriaScores(tr=6.0, cc=6.0, lr=6.0, gr=6.0)
    stats = VoteStats(
        mean=scores,
        std={"tr": 0.2, "cc": 0.2, "lr": 0.2, "gr": 0.2},
        inter_model_std={"tr": 0.1, "cc": 0.1, "lr": 0.1, "gr": 0.1},
        intra_model_std={"tr": 0.05, "cc": 0.05, "lr": 0.05, "gr": 0.05},
        overall_mean=6.0,
        overall_std=0.2,
        n_votes=n_votes,
    )
    return DivergenceReport(
        vote_stats=stats,
        human_scores=scores,
        human_overall=6.0,
        mean_abs_delta=divergence * 0.7,
        max_abs_delta=max_delta,
        within_ensemble_dispersion=divergence * 0.3,
        divergence_score=divergence,
    )


class TestQCFilter:
    def setup_method(self):
        self.config = QCFilterConfig(
            reject_divergence=1.5,
            review_divergence=0.8,
            reject_max_delta=2.0,
            review_max_delta=1.0,
            min_votes_required=3,
        )
        self.filter = QCFilter(self.config)

    def test_agree_low_divergence(self):
        sample = _make_sample("s1")
        report = _make_report(divergence=0.3, max_delta=0.4)
        labelled = self.filter.label_sample(sample, report)
        assert labelled.qc_label == WritingQCLabel.AGREE

    def test_review_medium_divergence(self):
        sample = _make_sample("s2")
        report = _make_report(divergence=1.0, max_delta=0.8)
        labelled = self.filter.label_sample(sample, report)
        assert labelled.qc_label == WritingQCLabel.REVIEW

    def test_reject_high_divergence(self):
        sample = _make_sample("s3")
        report = _make_report(divergence=2.0, max_delta=1.5)
        labelled = self.filter.label_sample(sample, report)
        assert labelled.qc_label == WritingQCLabel.REJECT

    def test_review_if_not_enough_votes(self):
        sample = _make_sample("s4")
        report = _make_report(divergence=0.1, max_delta=0.1, n_votes=2)
        labelled = self.filter.label_sample(sample, report)
        assert labelled.qc_label == WritingQCLabel.REVIEW

    def test_reject_on_max_delta(self):
        sample = _make_sample("s5")
        report = _make_report(divergence=0.5, max_delta=2.5)
        labelled = self.filter.label_sample(sample, report)
        assert labelled.qc_label == WritingQCLabel.REJECT

    def test_filter_dataset_counts(self):
        samples = [_make_sample(f"s{i}") for i in range(5)]
        divergence_map = {
            "s0": _make_report(0.2, 0.3),   # AGREE
            "s1": _make_report(0.2, 0.3),   # AGREE
            "s2": _make_report(1.0, 0.8),   # REVIEW
            "s3": _make_report(2.0, 1.5),   # REJECT
            "s4": _make_report(0.2, 0.3),   # AGREE
        }
        labelled, report = self.filter.filter_dataset(samples, divergence_map)
        assert report.total == 5
        assert report.n_agree == 3
        assert report.n_review == 1
        assert report.n_reject == 1

    def test_missing_report_marked_review(self):
        samples = [_make_sample("s99")]
        labelled, report = self.filter.filter_dataset(samples, divergence_map={})
        assert labelled[0].qc_label == WritingQCLabel.REVIEW

    def test_divergence_score_stored(self):
        sample = _make_sample("s10")
        report = _make_report(0.5, 0.4)
        labelled = self.filter.label_sample(sample, report)
        assert labelled.qc_divergence_score == pytest.approx(0.5, abs=1e-6)

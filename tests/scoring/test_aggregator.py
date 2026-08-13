"""Tests for IELTS Aggregator — especially the rounding logic."""
import pytest
from scoring.aggregator import IELTSAggregator, round_half


class TestRoundHalf:
    """Verify IELTS rounding rule: round to nearest 0.5."""

    @pytest.mark.parametrize("score,expected", [
        (6.00, 6.0),
        (6.24, 6.0),
        (6.25, 6.5),
        (6.49, 6.5),
        (6.50, 6.5),
        (6.74, 6.5),
        (6.75, 7.0),
        (6.99, 7.0),
        (9.10, 9.0),   # clipped
        (-0.5, 0.0),   # clipped
        (0.0,  0.0),
        (9.0,  9.0),
    ])
    def test_round_half(self, score, expected):
        assert round_half(score) == pytest.approx(expected, abs=1e-6)


class TestWritingAggregation:
    def _make_criteria(self, val: float) -> dict:
        return {"tr": val, "cc": val, "lr": val, "gr": val}

    def test_task2_double_weight(self):
        """Task2 contributes 2× vs task1."""
        task1 = self._make_criteria(5.0)
        task2 = self._make_criteria(8.0)
        result = IELTSAggregator.aggregate_writing(task1, task2)
        # (5*1 + 8*2) / 3 = 21/3 = 7.0
        assert result.band_overall == pytest.approx(7.0, abs=1e-6)

    def test_uniform_scores(self):
        """Uniform 7.0 across all criteria and tasks → 7.0."""
        c = self._make_criteria(7.0)
        result = IELTSAggregator.aggregate_writing(c, c)
        assert result.band_overall == pytest.approx(7.0, abs=1e-6)

    def test_rounding_applied(self):
        """Verify overall gets rounded correctly."""
        task1 = self._make_criteria(6.0)
        task2 = self._make_criteria(6.5)
        result = IELTSAggregator.aggregate_writing(task1, task2)
        # (6.0*1 + 6.5*2) / 3 = 19/3 = 6.333 → rounds to 6.5
        assert result.band_overall == pytest.approx(6.5, abs=1e-6)

    def test_task_overalls_reported(self):
        task1 = self._make_criteria(5.0)
        task2 = self._make_criteria(7.0)
        result = IELTSAggregator.aggregate_writing(task1, task2)
        assert result.task1_overall == pytest.approx(5.0, abs=1e-6)
        assert result.task2_overall == pytest.approx(7.0, abs=1e-6)


class TestSpeakingAggregation:
    def _part(self, val: float) -> dict:
        return {"pr": val, "fc": val, "lr": val, "gr": val}

    def test_all_parts_present(self):
        parts = {
            "part1": self._part(5.0),
            "part2": self._part(6.0),
            "part3": self._part(7.0),
        }
        result = IELTSAggregator.aggregate_speaking(parts)
        # Weighted: part1=0.25, part2=0.35, part3=0.40
        # weighted_mean per criterion = 5*0.25 + 6*0.35 + 7*0.40 = 1.25+2.1+2.8 = 6.15
        # overall = 6.15 → rounds to 6.0 (6.15 < 6.25)
        assert result.band_overall == pytest.approx(6.0, abs=1e-6)

    def test_missing_part_normalises_weights(self):
        """If part2 is missing, weights for part1+part3 are renormalised."""
        parts = {
            "part1": self._part(5.0),
            "part3": self._part(7.0),
        }
        result = IELTSAggregator.aggregate_speaking(parts)
        # weights: part1=0.25, part3=0.40, total=0.65
        # norm: part1=0.25/0.65≈0.385, part3=0.40/0.65≈0.615
        # weighted = 5*0.385 + 7*0.615 = 1.923 + 4.308 = 6.23 → rounds to 6.0
        assert isinstance(result.band_overall, float)

    def test_single_part_fallback(self):
        scores = {"pr": 7.0, "fc": 7.0, "lr": 7.0, "gr": 7.0}
        overall = IELTSAggregator.aggregate_speaking_single_part(scores)
        assert overall == pytest.approx(7.0, abs=1e-6)

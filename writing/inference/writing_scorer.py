"""
Writing Scorer Inference: high-level API combining T5WritingScorer
and DeBERTa indicators into a single scoring call.

Returns:
    WritingScoreResult with per-criterion scores, indicator flags,
    and a raw (uncalibrated) overall band.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from writing.model.deberta_indicators import DeBERTaIndicatorConfig, DeBERTaIndicatorModels, IndicatorOutput, TaskResponseFlag
from writing.model.t5_scorer import T5ScorerConfig, T5WritingScorer

CRITERIA = ("tr", "cc", "lr", "gr")


@dataclass
class WritingScoreResult:
    """Raw (pre-calibration) scoring output for one Writing submission."""
    sample_id: str
    task_type: Literal["task1", "task2"]

    # T5 scores (continuous, pre-calibration)
    tr: float
    cc: float
    lr: float
    gr: float

    # Derived
    raw_overall: float = 0.0          # mean of 4 criteria

    # DeBERTa indicators
    indicator: IndicatorOutput | None = None

    # Metadata
    word_count: int | None = None

    def to_dict(self) -> dict:
        d = {
            "sample_id": self.sample_id,
            "task_type": self.task_type,
            "tr": self.tr,
            "cc": self.cc,
            "lr": self.lr,
            "gr": self.gr,
            "raw_overall": self.raw_overall,
            "word_count": self.word_count,
        }
        if self.indicator:
            d.update({
                "has_intro_conclusion": self.indicator.has_intro_conclusion,
                "idea_development_score": self.indicator.idea_development_score,
                "task_response_flag": self.indicator.task_response_flag.value
                    if hasattr(self.indicator.task_response_flag, "value")
                    else self.indicator.task_response_flag,
            })
        return d


class WritingScorer:
    """
    High-level Writing scorer for inference.

    Combines:
    1. T5WritingScorer  → 4 raw criterion scores in one forward pass
    2. DeBERTaIndicatorModels → structural/task-response indicators

    Calibration and safety rules are applied downstream (in scoring/).
    """

    def __init__(
        self,
        t5_config: T5ScorerConfig | None = None,
        deberta_config: DeBERTaIndicatorConfig | None = None,
        run_indicators: bool = True,
    ) -> None:
        self.t5_scorer = T5WritingScorer(t5_config)
        self.indicator_models = DeBERTaIndicatorModels(deberta_config) if run_indicators else None
        self.run_indicators = run_indicators

    def score_batch(
        self,
        sample_ids: list[str],
        prompts: list[str],
        essays: list[str],
        task_types: list[Literal["task1", "task2"]],
    ) -> list[WritingScoreResult]:
        """
        Score a batch of essays.

        Args:
            sample_ids: unique IDs for each sample
            prompts:    IELTS task prompts
            essays:     candidate essay texts
            task_types: "task1" or "task2" per sample

        Returns:
            list of WritingScoreResult (one per sample)
        """
        # T5 scores — single forward pass for whole batch
        t5_scores = self.t5_scorer.score_batch(prompts, essays, task_types)

        # DeBERTa indicators (optional)
        indicators: list[IndicatorOutput | None] = [None] * len(sample_ids)
        if self.run_indicators and self.indicator_models:
            try:
                indicators = self.indicator_models.predict_batch(prompts, essays)
            except Exception as exc:
                # Fail soft: indicators are supplementary, not blocking
                import logging
                logging.getLogger(__name__).warning(
                    "DeBERTa indicator prediction failed: %s", exc
                )

        results: list[WritingScoreResult] = []
        for i, sid in enumerate(sample_ids):
            tr = t5_scores["tr"][i]
            cc = t5_scores["cc"][i]
            lr = t5_scores["lr"][i]
            gr = t5_scores["gr"][i]
            raw_overall = (tr + cc + lr + gr) / 4.0

            results.append(WritingScoreResult(
                sample_id=sid,
                task_type=task_types[i],
                tr=tr, cc=cc, lr=lr, gr=gr,
                raw_overall=raw_overall,
                indicator=indicators[i],
                word_count=len(essays[i].split()),
            ))

        return results

    def score_one(
        self,
        sample_id: str,
        prompt: str,
        essay: str,
        task_type: Literal["task1", "task2"] = "task2",
    ) -> WritingScoreResult:
        """Convenience wrapper for single-sample scoring."""
        return self.score_batch([sample_id], [prompt], [essay], [task_type])[0]

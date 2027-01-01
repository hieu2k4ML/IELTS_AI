"""
Speaking Scorer: high-level inference API for Speaking scoring.
Orchestrates feature extraction + criterion regressors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data.schemas.speaking_sample import SpeakingSample
from speaking.features.feature_extractor import FeatureExtractor, FeatureExtractorConfig
from speaking.features.feature_registry import FEATURE_NAMES
from speaking.model.criterion_regressors import CriterionRegressorSuite

CRITERIA = ("pr", "fc", "lr", "gr")


@dataclass
class SpeakingScoreResult:
    sample_id: str
    part: str

    pr: float
    fc: float
    lr: float
    gr: float
    raw_overall: float = 0.0

    # Uncertainty (optional)
    pr_std: float | None = None
    fc_std: float | None = None
    lr_std: float | None = None
    gr_std: float | None = None

    # Features used (for explainability)
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "part": self.part,
            "pr": self.pr, "fc": self.fc, "lr": self.lr, "gr": self.gr,
            "raw_overall": self.raw_overall,
        }


class SpeakingScorer:
    """
    End-to-end Speaking scorer:
        Audio/Transcript → FeatureExtractor → CriterionRegressorSuite → scores

    Usage:
        scorer = SpeakingScorer(regressors=suite, extractor=extractor)
        results = await scorer.score_batch(samples)
    """

    def __init__(
        self,
        regressors: CriterionRegressorSuite,
        extractor: FeatureExtractor | None = None,
        extractor_config: FeatureExtractorConfig | None = None,
    ) -> None:
        self.regressors = regressors
        self.extractor = extractor or FeatureExtractor(config=extractor_config)

    async def score_batch(
        self, samples: list[SpeakingSample], with_uncertainty: bool = False
    ) -> list[SpeakingScoreResult]:
        """Score a batch of SpeakingSamples."""

        # Extract features (may call external services)
        await self.extractor.extract_batch(samples)

        # Build feature matrix
        X = np.array(
            [[s.features.get(f, np.nan) for f in FEATURE_NAMES] for s in samples],
            dtype=np.float32,
        )

        if with_uncertainty:
            preds_with_std = self.regressors.predict_with_uncertainty(X)
            preds = {c: preds_with_std[c][0] for c in CRITERIA}
            stds = {c: preds_with_std[c][1] for c in CRITERIA}
        else:
            preds = self.regressors.predict(X)
            stds = {c: None for c in CRITERIA}

        results: list[SpeakingScoreResult] = []
        for i, s in enumerate(samples):
            pr, fc, lr, gr = (preds[c][i] for c in CRITERIA)
            raw_overall = (pr + fc + lr + gr) / 4.0

            results.append(SpeakingScoreResult(
                sample_id=s.sample_id,
                part=s.part.value if hasattr(s.part, "value") else str(s.part),
                pr=float(pr), fc=float(fc), lr=float(lr), gr=float(gr),
                raw_overall=float(raw_overall),
                pr_std=float(stds["pr"][i]) if stds["pr"] is not None else None,
                fc_std=float(stds["fc"][i]) if stds["fc"] is not None else None,
                lr_std=float(stds["lr"][i]) if stds["lr"] is not None else None,
                gr_std=float(stds["gr"][i]) if stds["gr"] is not None else None,
                features=s.features,
            ))

        return results

    async def score_one(
        self, sample: SpeakingSample, with_uncertainty: bool = False
    ) -> SpeakingScoreResult:
        return (await self.score_batch([sample], with_uncertainty))[0]

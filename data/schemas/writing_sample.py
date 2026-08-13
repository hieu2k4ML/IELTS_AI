"""
Pydantic schemas for Writing data samples.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class IELTSBand(float, Enum):
    """Valid IELTS band scores (0.0 – 9.0, step 0.5)."""
    B0_0 = 0.0; B0_5 = 0.5; B1_0 = 1.0; B1_5 = 1.5
    B2_0 = 2.0; B2_5 = 2.5; B3_0 = 3.0; B3_5 = 3.5
    B4_0 = 4.0; B4_5 = 4.5; B5_0 = 5.0; B5_5 = 5.5
    B6_0 = 6.0; B6_5 = 6.5; B7_0 = 7.0; B7_5 = 7.5
    B8_0 = 8.0; B8_5 = 8.5; B9_0 = 9.0


class WritingCriteriaScores(BaseModel):
    """
    Scores for the four IELTS Writing criteria.
    TR  = Task Response (Task 2) / Task Achievement (Task 1)
    CC  = Coherence & Cohesion
    LR  = Lexical Resource
    GR  = Grammatical Range & Accuracy
    """
    tr: float = Field(..., ge=0.0, le=9.0, description="Task Response / Task Achievement")
    cc: float = Field(..., ge=0.0, le=9.0, description="Coherence & Cohesion")
    lr: float = Field(..., ge=0.0, le=9.0, description="Lexical Resource")
    gr: float = Field(..., ge=0.0, le=9.0, description="Grammatical Range & Accuracy")

    @field_validator("tr", "cc", "lr", "gr", mode="before")
    @classmethod
    def must_be_half_point(cls, v: float) -> float:
        rounded = round(v * 2) / 2
        if abs(rounded - v) > 1e-6:
            raise ValueError(f"Score {v} is not a valid IELTS half-point band.")
        return rounded

    def to_dict(self) -> dict[str, float]:
        return {"tr": self.tr, "cc": self.cc, "lr": self.lr, "gr": self.gr}

    def mean(self) -> float:
        return (self.tr + self.cc + self.lr + self.gr) / 4


class LLMVoteRecord(BaseModel):
    """A single LLM scoring vote for one essay."""
    model_name: str
    run_index: int = Field(..., ge=0)
    criteria: WritingCriteriaScores
    overall: float = Field(..., ge=0.0, le=9.0)
    reasoning: str | None = None


class WritingQCLabel(str, Enum):
    AGREE = "agree"          # LLM votes align with human label
    REVIEW = "review"        # Flagged for human review
    REJECT = "reject"        # Excluded from training set


class WritingSample(BaseModel):
    """
    A single IELTS Writing training/evaluation sample.
    Covers both Task 1 and Task 2.
    """
    sample_id: str = Field(..., description="Unique identifier (e.g. exam_id + task)")
    task_type: Literal["task1", "task2"]
    prompt: str = Field(..., min_length=10, description="The IELTS writing prompt")
    essay: str = Field(..., min_length=10, description="Candidate essay text")

    # Human annotation
    human_scores: WritingCriteriaScores
    human_overall: float = Field(..., ge=0.0, le=9.0)
    annotator_id: str | None = None

    # LLM-voting QC
    llm_votes: list[LLMVoteRecord] = Field(default_factory=list)
    qc_label: WritingQCLabel = WritingQCLabel.AGREE
    qc_divergence_score: float | None = None  # higher = more disagreement

    # Augmentation metadata
    is_augmented: bool = False
    augmentation_method: str | None = None     # "mix", "llm_generated", "upsample"
    source_sample_ids: list[str] = Field(default_factory=list)

    # Derived features (populated lazily)
    word_count: int | None = None
    paragraph_count: int | None = None

    @model_validator(mode="after")
    def check_task2_has_tr(self) -> WritingSample:
        return self

    def is_usable_for_training(self) -> bool:
        return self.qc_label != WritingQCLabel.REJECT

    model_config = ConfigDict(use_enum_values=False)

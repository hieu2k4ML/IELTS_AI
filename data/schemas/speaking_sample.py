"""
Pydantic schemas for Speaking data samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, Field, field_validator


@dataclass
class AudioTimingMetadata:
    """Speaking time and pauses. None = not measured (kept distinct from "no pauses")."""
    total_duration_s: float
    speech_duration_s: float | None = None
    pause_segments: list[tuple[float, float]] | None = None  # [(start, end), ...]


class SpeakingCriteriaScores(BaseModel):
    """
    Scores for the four IELTS Speaking criteria.
    PR = Pronunciation
    FC = Fluency & Coherence
    LR = Lexical Resource
    GR = Grammatical Range & Accuracy
    """
    pr: float = Field(..., ge=0.0, le=9.0, description="Pronunciation")
    fc: float = Field(..., ge=0.0, le=9.0, description="Fluency & Coherence")
    lr: float = Field(..., ge=0.0, le=9.0, description="Lexical Resource")
    gr: float = Field(..., ge=0.0, le=9.0, description="Grammatical Range & Accuracy")

    @field_validator("pr", "fc", "lr", "gr", mode="before")
    @classmethod
    def must_be_half_point(cls, v: float) -> float:
        rounded = round(v * 2) / 2
        if abs(rounded - v) > 1e-6:
            raise ValueError(f"Score {v} is not a valid IELTS half-point band.")
        return rounded

    def to_dict(self) -> dict[str, float]:
        return {"pr": self.pr, "fc": self.fc, "lr": self.lr, "gr": self.gr}

    def mean(self) -> float:
        return (self.pr + self.fc + self.lr + self.gr) / 4


class SpeakingPart(str, Enum):
    PART1 = "part1"   # Interview (4-5 min)
    PART2 = "part2"   # Long turn monologue (3-4 min)
    PART3 = "part3"   # Discussion (4-5 min)


class APAResponse(BaseModel):
    """Response from Automated Pronunciation Assessment service."""
    overall_score: float = Field(..., ge=0.0, le=100.0)
    phoneme_accuracy: float = Field(..., ge=0.0, le=100.0)
    stress_accuracy: float | None = Field(None, ge=0.0, le=100.0)  # None = not measured
    intonation_score: float = Field(..., ge=0.0, le=100.0)
    fluency_score: float = Field(..., ge=0.0, le=100.0)
    raw_response: dict | None = None


class GECResponse(BaseModel):
    """Response from Grammar Error Correction service."""
    error_count: int = Field(..., ge=0)
    token_count: int = Field(..., ge=1)
    error_density: float = Field(..., ge=0.0)  # errors per 100 tokens
    error_types: dict[str, int] = Field(default_factory=dict)  # morphology, syntax, ...
    corrected_transcript: str | None = None
    raw_response: dict | None = None


class VocabResponse(BaseModel):
    """Response from Vocabulary/Relevance assessment service. None = not measured, never 0."""
    ttr: float | None = Field(None, ge=0.0, le=1.0, description="Type-Token Ratio")
    cefr_distribution: dict[str, float] = Field(
        default_factory=dict,
        description="Fraction of content words at each CEFR level (A1..C2)"
    )
    academic_word_ratio: float | None = Field(None, ge=0.0, le=1.0)
    rare_word_ratio: float | None = Field(None, ge=0.0, le=1.0)
    semantic_similarity_to_prompt: float | None = Field(None, ge=0.0, le=1.0)
    topic_keyword_coverage: float | None = Field(None, ge=0.0, le=1.0)
    collocations_per_100w: float | None = Field(None, ge=0.0)
    off_topic_probability: float | None = Field(None, ge=0.0, le=1.0)
    raw_response: dict | None = None


class SpeakingQCLabel(str, Enum):
    USABLE = "usable"
    REVIEW = "review"
    REJECT = "reject"


class SpeakingSample(BaseModel):
    """
    A single IELTS Speaking training/evaluation sample.
    Represents one Part (1, 2, or 3) of a speaking test.
    """
    sample_id: str
    candidate_id: str | None = None
    part: SpeakingPart
    prompt: str = Field(..., min_length=5)

    # Audio reference (path or URI)
    audio_path: str | None = None
    audio_duration_seconds: float | None = Field(None, ge=0)
    transcript: str | None = None
    timing: AudioTimingMetadata | None = None  # measured by the feature extractor if absent

    # Human annotation
    human_scores: SpeakingCriteriaScores
    human_overall: float = Field(..., ge=0.0, le=9.0)
    annotator_id: str | None = None

    # External service responses (populated after service calls)
    apa_response: APAResponse | None = None
    gec_response: GECResponse | None = None
    vocab_response: VocabResponse | None = None

    # Derived numeric features (populated by feature extractor)
    features: dict[str, float] = Field(
        default_factory=dict,
        description="~40 numeric features for Speaking scorer"
    )

    # QC
    qc_label: SpeakingQCLabel = SpeakingQCLabel.USABLE
    is_augmented: bool = False

    def has_all_service_responses(self) -> bool:
        return all([self.apa_response, self.gec_response, self.vocab_response])

    def is_usable_for_training(self) -> bool:
        return self.qc_label != SpeakingQCLabel.REJECT

    class Config:
        use_enum_values = False

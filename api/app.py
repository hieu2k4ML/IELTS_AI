"""
Writing Task 2 scoring API and demo page.

    uvicorn api.app:app --port 8000      # demo at http://localhost:8000
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from writing.inference.task2_scorer import Task2Scorer

LABEL_NOTICE = (
    "Experimental. Trained on bands from an automatic grader, not IELTS examiners; "
    "do not use for real decisions."
)
MIN_WORDS = 20

app = FastAPI(title="IELTS Writing Task 2 scorer", version="0.1.0")


class ScoreRequest(BaseModel):
    prompt: str = Field(min_length=10, max_length=2_000)
    essay: str = Field(max_length=20_000)

    @field_validator("essay")
    @classmethod
    def enough_words(cls, v: str) -> str:
        if len(v.split()) < MIN_WORDS:
            raise ValueError(f"The essay must have at least {MIN_WORDS} words.")
        return v


class Criteria(BaseModel):
    tr: float
    cc: float
    lr: float
    gr: float


class ScoreResponse(BaseModel):
    overall: float
    criteria: Criteria
    word_count: int
    model: str
    applied_rules: list[str]
    notice: str = LABEL_NOTICE


@lru_cache(maxsize=1)
def _load_scorer() -> Task2Scorer:
    return Task2Scorer.load_shipped()


def get_scorer() -> Task2Scorer:
    try:
        return _load_scorer()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


Scorer = Annotated[Task2Scorer, Depends(get_scorer)]


@app.get("/health")
def health(scorer: Scorer) -> dict[str, str]:
    return {"status": "ok", "model": scorer.name}


@app.post("/v1/writing/task2/score")
def score(request: ScoreRequest, scorer: Scorer) -> ScoreResponse:
    result = scorer.score(request.prompt, request.essay)
    return ScoreResponse(
        overall=result.overall, criteria=Criteria(**result.criteria),
        word_count=result.word_count, model=result.model, applied_rules=result.applied_rules,
    )


@app.get("/", include_in_schema=False)
def demo() -> FileResponse:
    return FileResponse(Path(__file__).parent / "demo.html")

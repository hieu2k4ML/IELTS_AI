"""Shared on-disk format: one parquet of raw criterion scores per (model, split)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CRITERIA = ("tr", "cc", "lr", "gr")
DATA_DIR = Path("data/processed/writing_task2")
PRED_DIR = Path("reports/writing_task2/predictions")
ENSEMBLE_MEMBERS = ("tfidf", "lgbm", "t5")  # unweighted mean of raw scores


def load_split(split: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / f"{split}.parquet")


def save_predictions(model: str, split: str, sample_ids, scores: np.ndarray) -> None:
    """`scores` is [N, 4] in CRITERIA order, raw (uncalibrated, unrounded)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(np.clip(scores, 0.0, 9.0), columns=list(CRITERIA))
    df.insert(0, "sample_id", list(sample_ids))
    df.to_parquet(PRED_DIR / f"{model}__{split}.parquet", index=False)


def load_predictions(model: str, split: str) -> pd.DataFrame:
    """Predictions aligned row-by-row with load_split(split)."""
    preds = pd.read_parquet(PRED_DIR / f"{model}__{split}.parquet").set_index("sample_id")
    return preds.loc[load_split(split).sample_id].reset_index(drop=True)


def save_ensemble() -> None:
    """Write the "ensemble" predictions, if every member has been trained."""
    if not set(ENSEMBLE_MEMBERS) <= set(available_models()):
        return
    for split in ("val", "calib", "test", "external"):
        scores = np.mean([load_predictions(m, split).to_numpy() for m in ENSEMBLE_MEMBERS], axis=0)
        save_predictions("ensemble", split, load_split(split).sample_id, scores)


def available_models() -> list[str]:
    return sorted({p.stem.split("__")[0] for p in PRED_DIR.glob("*__test.parquet")})

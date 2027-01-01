"""
Train every baseline and write its predictions.

    python -m writing.baseline.run_baseline
"""
from __future__ import annotations

from pathlib import Path

import joblib

from evaluation.predictions import load_split, save_predictions
from writing.baseline.models import CRITERIA, INPUT_COLUMNS, build_baselines

CHECKPOINT_DIR = Path("checkpoints/writing_baselines")


def main() -> None:
    train = load_split("train")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in build_baselines().items():
        model.fit(train[INPUT_COLUMNS], train[list(CRITERIA)])
        joblib.dump(model, CHECKPOINT_DIR / f"{name}.joblib", compress=3)
        for split in ("val", "calib", "test", "external"):
            df = load_split(split)
            save_predictions(name, split, df.sample_id, model.predict(df[INPUT_COLUMNS]))
        print(f"trained {name}")


if __name__ == "__main__":
    main()

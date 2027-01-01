"""
Fine-tune T5WritingScorer on Writing Task 2 and write its predictions.

    python -m writing.training.run_train [--config ...] [--max-steps N] [--resume]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from transformers import TrainingArguments, set_seed

from evaluation.predictions import load_split, save_predictions
from writing.model.t5_scorer import CRITERIA, T5ScorerConfig, T5WritingScorer
from writing.training.loss import LossConfig
from writing.training.trainer import ResumableEarlyStopping, WritingDataset, WritingTrainer


def make_dataset(scorer: T5WritingScorer, df: pd.DataFrame) -> WritingDataset:
    return WritingDataset.from_samples(
        scorer, df.prompt.tolist(), df.essay.tolist(), ["task2"] * len(df),
        df[list(CRITERIA)].to_dict("records"),
    )


def predict(scorer: T5WritingScorer, df: pd.DataFrame, batch_size: int = 16) -> np.ndarray:
    """[N, 4] raw scores. Runs in length order to minimise padding, returns in df order."""
    order = df.essay.str.len().to_numpy().argsort()
    out = np.zeros((len(df), len(CRITERIA)))
    for start in range(0, len(df), batch_size):
        idx = order[start:start + batch_size]
        part = df.iloc[idx]
        scores = scorer.score_batch(
            part.prompt.tolist(), part.essay.tolist(), ["task2"] * len(part))
        out[idx] = np.column_stack([scores[c] for c in CRITERIA])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/writing_task2_config.yaml")
    ap.add_argument("--model-name", default="t5", help="name used for the prediction files")
    ap.add_argument("--max-steps", type=int, default=-1, help="benchmark/smoke run; no outputs")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    smoke = args.max_steps > 0
    training = dict(cfg["training"])
    if smoke:
        training.update(max_steps=args.max_steps, eval_strategy="no", save_strategy="no",
                        load_best_model_at_end=False, logging_steps=5)
    set_seed(training["seed"])
    scorer = T5WritingScorer(T5ScorerConfig(
        model_name_or_path=cfg["model"]["name_or_path"],
        max_input_length=cfg["model"]["max_input_length"],
    ))
    train, val = make_dataset(scorer, load_split("train")), make_dataset(scorer, load_split("val"))
    truncated = np.mean([len(x) >= scorer.config.max_input_length for x in train.input_ids])
    print(f"device={scorer.device} train={len(train)} val={len(val)} truncated={truncated:.1%}")

    trainer = WritingTrainer(
        scorer=scorer,
        loss_config=LossConfig(**cfg["loss"]),
        args=TrainingArguments(**training, remove_unused_columns=False),
        train_dataset=train,
        eval_dataset=val,
        callbacks=[] if smoke else [ResumableEarlyStopping(cfg["early_stopping_patience"])],
    )
    trainer.train(resume_from_checkpoint=args.resume or None)
    if smoke:
        return

    best = Path(training["output_dir"]) / "best"
    scorer.save(str(best))
    (best / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    for split in ("val", "calib", "test", "external"):
        df = load_split(split)
        save_predictions(args.model_name, split, df.sample_id, predict(scorer, df))
    print(f"best checkpoint: {trainer.state.best_model_checkpoint} "
          f"({training['metric_for_best_model']}={trainer.state.best_metric:.4f})")


if __name__ == "__main__":
    main()

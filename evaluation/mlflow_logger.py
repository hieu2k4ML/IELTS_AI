"""
MLflow Experiment Logger: structured logging of training runs,
metrics, artifacts, and model checkpoints.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MLflowExperimentLogger:
    """
    Handles MLflow experiment lifecycle for IELTS AES training runs.

    Usage:
        with MLflowExperimentLogger("ielts-writing-v1") as exp:
            exp.log_params(config)
            exp.log_metrics(metrics_dict)
            exp.log_artifacts({"conf_matrix.png": path})
            exp.log_model(scorer, "t5_scorer")
    """

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.tags = tags or {}
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self._run: mlflow.ActiveRun | None = None

    def __enter__(self) -> "MLflowExperimentLogger":
        self._run = mlflow.start_run(tags=self.tags)
        logger.info("MLflow run started: %s", mlflow.active_run().info.run_id)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        status = "FAILED" if exc_type else "FINISHED"
        mlflow.end_run(status=status)
        logger.info("MLflow run ended: %s", status)

    def log_params(self, params: dict[str, Any]) -> None:
        """Log flat dict of hyperparameters (values auto-converted to str)."""
        flat = self._flatten(params)
        # MLflow param values must be strings ≤ 500 chars
        mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        """Log scalar metrics, optionally at a training step."""
        mlflow.log_metrics(metrics, step=step)

    def log_artifact_file(self, local_path: str, artifact_path: str | None = None) -> None:
        """Log a single file as an artifact."""
        mlflow.log_artifact(local_path, artifact_path)

    def log_artifact_dict(
        self,
        data: dict,
        filename: str,
        artifact_subdir: str = "",
    ) -> None:
        """Serialise dict to JSON and log as artifact."""
        tmp = Path(f"/tmp/{filename}")
        tmp.write_text(json.dumps(data, indent=2, default=str))
        mlflow.log_artifact(str(tmp), artifact_subdir)
        tmp.unlink()

    def log_dataframe(
        self,
        df: pd.DataFrame,
        filename: str,
        artifact_subdir: str = "tables",
    ) -> None:
        """Log a pandas DataFrame as CSV artifact."""
        tmp = Path(f"/tmp/{filename}")
        df.to_csv(tmp, index=False)
        mlflow.log_artifact(str(tmp), artifact_subdir)
        tmp.unlink()

    def log_model_checkpoint(
        self,
        checkpoint_path: str,
        artifact_subdir: str = "model",
    ) -> None:
        """Log model checkpoint directory as artifacts."""
        mlflow.log_artifacts(checkpoint_path, artifact_path=artifact_subdir)

    def log_full_training_run(
        self,
        config: dict,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
        test_metrics: dict[str, float] | None = None,
        checkpoint_path: str | None = None,
    ) -> str:
        """
        One-shot: log everything for a complete training run.

        Returns:
            MLflow run_id
        """
        self.log_params(config)
        self.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        self.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        if test_metrics:
            self.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        if checkpoint_path:
            self.log_model_checkpoint(checkpoint_path)

        return mlflow.active_run().info.run_id

    @staticmethod
    def compare_runs(
        experiment_name: str,
        metric_key: str = "val_overall_qwk",
    ) -> pd.DataFrame:
        """
        Retrieve all runs from an experiment sorted by metric_key.

        Returns:
            DataFrame with run_id, params, and metrics columns
        """
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            return pd.DataFrame()

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric_key} DESC"],
        )
        rows = []
        for run in runs:
            row = {"run_id": run.info.run_id}
            row.update({f"param_{k}": v for k, v in run.data.params.items()})
            row.update(run.data.metrics)
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _flatten(d: dict, parent_key: str = "", sep: str = ".") -> dict:
        """Recursively flatten a nested dict."""
        items: list = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(MLflowExperimentLogger._flatten(v, new_key, sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

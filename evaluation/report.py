"""
Evaluation Report: generates comprehensive evaluation reports with
visualizations for band distribution, confusion matrices, and calibration curves.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from evaluation.metrics import (
    full_evaluation_report,
    multi_criterion_report,
    to_integer_bands,
)

sns.set_theme(style="whitegrid", palette="muted")


@dataclass
class EvaluationReport:
    """Container for a full evaluation run."""
    split: str
    criteria: list[str]
    metrics: dict[str, float]
    n_samples: int
    output_dir: str

    def print_summary(self) -> None:
        print(f"\n{'='*60}")
        print(f"Evaluation Report — {self.split} ({self.n_samples} samples)")
        print(f"{'='*60}")
        for k, v in sorted(self.metrics.items()):
            print(f"  {k:40s}: {v:.4f}")
        print(f"{'='*60}\n")


class ReportGenerator:
    """
    Generates plots and metric tables for IELTS AES evaluation.

    Usage:
        gen = ReportGenerator(output_dir="reports/run_001")
        report = gen.generate(y_true_dict, y_pred_dict, split="test")
    """

    def __init__(self, output_dir: str = "reports") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        y_true_dict: dict[str, np.ndarray],
        y_pred_dict: dict[str, np.ndarray],
        split: str = "test",
    ) -> EvaluationReport:
        """
        Full pipeline: compute metrics + generate all plots.

        Returns:
            EvaluationReport
        """
        metrics = multi_criterion_report(y_true_dict, y_pred_dict)
        criteria = list(y_true_dict.keys())
        n = len(next(iter(y_true_dict.values())))

        # Generate plots
        self.plot_band_distribution(y_true_dict, y_pred_dict, split)
        self.plot_confusion_matrices(y_true_dict, y_pred_dict, split)
        self.plot_calibration_curve(y_true_dict, y_pred_dict, split)
        self.plot_error_distribution(y_true_dict, y_pred_dict, split)

        return EvaluationReport(
            split=split,
            criteria=criteria,
            metrics=metrics,
            n_samples=n,
            output_dir=str(self.output_dir),
        )

    def plot_band_distribution(
        self,
        y_true_dict: dict[str, np.ndarray],
        y_pred_dict: dict[str, np.ndarray],
        split: str,
    ) -> Path:
        """Side-by-side bar chart of true vs predicted band distribution."""
        n_criteria = len(y_true_dict)
        fig, axes = plt.subplots(1, n_criteria, figsize=(5 * n_criteria, 4))
        if n_criteria == 1:
            axes = [axes]

        bands = np.arange(0, 9.5, 0.5)

        for ax, (c, y_true) in zip(axes, y_true_dict.items()):
            y_pred = y_pred_dict[c]
            true_counts, _ = np.histogram(y_true, bins=np.arange(-0.25, 9.75, 0.5))
            pred_counts, _ = np.histogram(y_pred, bins=np.arange(-0.25, 9.75, 0.5))
            x = np.arange(len(true_counts))
            ax.bar(x - 0.2, true_counts, 0.4, label="Human", color="#4C72B0")
            ax.bar(x + 0.2, pred_counts, 0.4, label="Predicted", color="#DD8452")
            ax.set_title(f"{c.upper()} Band Distribution")
            ax.set_xticks(x[::2])
            ax.set_xticklabels([f"{b:.1f}" for b in bands[::2]], rotation=45)
            ax.legend(fontsize=8)

        plt.suptitle(f"Band Distribution — {split}", y=1.02)
        plt.tight_layout()
        path = self.output_dir / f"{split}_band_distribution.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_confusion_matrices(
        self,
        y_true_dict: dict[str, np.ndarray],
        y_pred_dict: dict[str, np.ndarray],
        split: str,
        coarse: bool = True,
    ) -> Path:
        """
        Confusion matrices per criterion.
        If coarse=True, collapse to integer bands (0..9) for readability.
        """
        n = len(y_true_dict)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        if n == 1:
            axes = [axes]

        for ax, (c, y_true) in zip(axes, y_true_dict.items()):
            y_pred = y_pred_dict[c]
            if coarse:
                # Round to integer bands
                yt = np.round(np.asarray(y_true)).astype(int)
                yp = np.clip(np.round(np.asarray(y_pred)).astype(int), 0, 9)
                labels = list(range(0, 10))
            else:
                yt = to_integer_bands(y_true)
                yp = to_integer_bands(y_pred)
                labels = list(range(0, 19))

            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(yt, yp, labels=labels)
            sns.heatmap(
                cm, ax=ax, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, annot=len(labels) <= 10
            )
            ax.set_title(f"{c.upper()}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Human")

        plt.suptitle(f"Confusion Matrices — {split}")
        plt.tight_layout()
        path = self.output_dir / f"{split}_confusion_matrices.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_calibration_curve(
        self,
        y_true_dict: dict[str, np.ndarray],
        y_pred_dict: dict[str, np.ndarray],
        split: str,
        n_bins: int = 10,
    ) -> Path:
        """Calibration curve: mean predicted vs mean true per bin."""
        n = len(y_true_dict)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1:
            axes = [axes]

        for ax, (c, y_true) in zip(axes, y_true_dict.items()):
            y_pred = y_pred_dict[c]
            bins = np.linspace(0, 9, n_bins + 1)
            bin_means_true, bin_means_pred = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (np.asarray(y_pred) >= lo) & (np.asarray(y_pred) < hi)
                if mask.sum() > 0:
                    bin_means_pred.append(float(np.mean(np.asarray(y_pred)[mask])))
                    bin_means_true.append(float(np.mean(np.asarray(y_true)[mask])))

            ax.plot([0, 9], [0, 9], "k--", label="Perfect calibration", lw=1)
            ax.plot(bin_means_pred, bin_means_true, "o-", color="#4C72B0", label=c.upper())
            ax.set_title(f"{c.upper()} Calibration")
            ax.set_xlabel("Mean Predicted")
            ax.set_ylabel("Mean True")
            ax.set_xlim(0, 9); ax.set_ylim(0, 9)
            ax.legend(fontsize=8)

        plt.suptitle(f"Calibration Curves — {split}")
        plt.tight_layout()
        path = self.output_dir / f"{split}_calibration.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_error_distribution(
        self,
        y_true_dict: dict[str, np.ndarray],
        y_pred_dict: dict[str, np.ndarray],
        split: str,
    ) -> Path:
        """Distribution of prediction errors (y_pred - y_true)."""
        n = len(y_true_dict)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1:
            axes = [axes]

        for ax, (c, y_true) in zip(axes, y_true_dict.items()):
            errors = np.asarray(y_pred_dict[c]) - np.asarray(y_true)
            ax.hist(errors, bins=30, color="#4C72B0", edgecolor="white", alpha=0.8)
            ax.axvline(0, color="red", linestyle="--", lw=1.5)
            ax.axvline(0.5, color="orange", linestyle=":", lw=1, label="±0.5 band")
            ax.axvline(-0.5, color="orange", linestyle=":", lw=1)
            ax.set_title(f"{c.upper()} Error Distribution")
            ax.set_xlabel("Predicted − True")
            ax.set_ylabel("Count")

        plt.suptitle(f"Error Distributions — {split}")
        plt.tight_layout()
        path = self.output_dir / f"{split}_error_distribution.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def to_csv(self, report: EvaluationReport, filename: str | None = None) -> Path:
        """Export metrics to CSV."""
        path = self.output_dir / (filename or f"{report.split}_metrics.csv")
        pd.DataFrame([report.metrics]).T.reset_index().rename(
            columns={"index": "metric", 0: "value"}
        ).to_csv(path, index=False)
        return path

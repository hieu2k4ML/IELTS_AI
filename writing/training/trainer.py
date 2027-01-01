"""
Writing Trainer: wraps HuggingFace Trainer for fine-tuning T5WritingScorer.
Integrates the MultiCriteriaLoss and per-epoch QWK/MAE.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import EarlyStoppingCallback, EvalPrediction, Trainer

from evaluation.metrics import mae, quadratic_weighted_kappa, round_half_array, to_integer_bands
from writing.model.t5_scorer import CRITERIA, T5WritingScorer
from writing.training.loss import LossConfig, MultiCriteriaLoss

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class WritingDataset(Dataset):
    """
    PyTorch Dataset wrapping encoded Writing samples.

    Each item: {
        "input_ids": Tensor[seq_len],
        "attention_mask": Tensor[seq_len],
        "labels": dict[str, float]   # {"tr": x, "cc": x, ...}
    }
    """

    def __init__(
        self,
        input_ids: list[torch.Tensor],
        attention_masks: list[torch.Tensor],
        labels: list[dict[str, float]],
    ) -> None:
        assert len(input_ids) == len(labels)
        self.input_ids = input_ids
        self.attention_masks = attention_masks
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_masks[idx],
            **{f"label_{c}": torch.tensor(self.labels[idx][c], dtype=torch.float32)
               for c in CRITERIA},
        }

    @classmethod
    def from_samples(
        cls,
        scorer: T5WritingScorer,
        prompts: list[str],
        essays: list[str],
        task_types: list[str],
        labels: list[dict[str, float]],
    ) -> "WritingDataset":
        """Encode a list of samples using the scorer's tokenizer (unpadded; see collate)."""
        enc = scorer.tokenizer(
            [f"score writing: {tt} {p} [SEP] {e}"
             for tt, p, e in zip(task_types, prompts, essays)],
            max_length=scorer.config.max_input_length,
            truncation=True,
        )
        return cls(
            [torch.tensor(x) for x in enc["input_ids"]],
            [torch.tensor(x) for x in enc["attention_mask"]],
            labels,
        )


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad to the longest sequence in the batch (T5 pad id and mask value are both 0)."""
    out = {
        k: pad_sequence([item[k] for item in batch], batch_first=True, padding_value=0)
        for k in ("input_ids", "attention_mask")
    }
    for c in CRITERIA:
        out[f"label_{c}"] = torch.stack([item[f"label_{c}"] for item in batch])
    return out


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    """QWK/MAE on half-band rounded scores. Overall = rounded mean of the four criteria."""
    pred = np.stack(eval_pred.predictions, axis=1)
    true = np.stack(eval_pred.label_ids, axis=1)
    columns = {c: (true[:, i], pred[:, i]) for i, c in enumerate(CRITERIA)}
    columns["overall"] = (true.mean(axis=1), pred.mean(axis=1))
    metrics: dict[str, float] = {}
    for name, (t, p) in columns.items():
        t, p = round_half_array(t), round_half_array(p)
        metrics[f"qwk_{name}"] = quadratic_weighted_kappa(
            to_integer_bands(t), to_integer_bands(p))
        metrics[f"mae_{name}"] = mae(t, p)
    return metrics


# ---------------------------------------------------------------------------
# Custom Trainer
# ---------------------------------------------------------------------------
class ResumableEarlyStopping(EarlyStoppingCallback):
    """Early stopping that can be added when resuming a run that was started without it.

    Trainer replaces its state with the checkpoint's, which has no entry for a new callback, and
    then raises KeyError at the next save.
    """

    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        state.stateful_callbacks.setdefault(type(self).__name__, self.state())


class WritingTrainer(Trainer):
    """
    Custom Trainer that uses MultiCriteriaLoss instead of default CE loss.
    """

    def __init__(
        self,
        scorer: T5WritingScorer,
        loss_config: LossConfig | None = None,
        **kwargs: Any,
    ) -> None:
        self.scorer = scorer
        self.loss_fn = MultiCriteriaLoss(loss_config or LossConfig())
        super().__init__(
            model=scorer.model, data_collator=collate, compute_metrics=compute_metrics, **kwargs
        )

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        target_scores = {
            c: inputs[f"label_{c}"].to(self.scorer.device)
            for c in CRITERIA
        }

        # Forward through scorer (not raw model) to get criterion scores
        pred_scores = self.scorer(input_ids, attention_mask)
        total_loss, components = self.loss_fn(pred_scores, target_scores)

        if self.state.global_step % 50 == 0:
            loss_str = " | ".join(
                f"{k}={v.item():.4f}" for k, v in components.items()
            )
            logger.debug("Step %d losses: %s", self.state.global_step, loss_str)

        return (total_loss, pred_scores) if return_outputs else total_loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss, scores = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return loss, None, None
        return (
            loss,
            tuple(scores[c] for c in CRITERIA),
            tuple(inputs[f"label_{c}"] for c in CRITERIA),
        )

"""
Writing Trainer: wraps HuggingFace Trainer for fine-tuning T5WritingScorer.
Integrates the MultiCriteriaLoss and MLflow logging.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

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
        """Encode a list of samples using the scorer's tokenizer."""
        enc = scorer.tokenizer(
            [f"score writing: {tt} {p} [SEP] {e}"
             for tt, p, e in zip(task_types, prompts, essays)],
            max_length=scorer.config.max_input_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = list(enc["input_ids"])
        masks = list(enc["attention_mask"])
        return cls(input_ids, masks, labels)


# ---------------------------------------------------------------------------
# Custom Trainer
# ---------------------------------------------------------------------------
@dataclass
class WritingTrainerConfig:
    output_dir: str = "checkpoints/writing"
    num_train_epochs: int = 10
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    learning_rate: float = 3e-5
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_qwk_overall"
    greater_is_better: bool = True
    logging_steps: int = 50
    fp16: bool = True
    dataloader_num_workers: int = 4
    mlflow_experiment: str = "ielts-writing-aes"
    extra_loss_config: LossConfig = field(default_factory=LossConfig)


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
        super().__init__(model=scorer.model, **kwargs)

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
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

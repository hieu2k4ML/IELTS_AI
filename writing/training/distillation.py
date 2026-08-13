"""
Knowledge Distillation pipeline: distils a large T5 teacher into the
smaller distilled student T5WritingScorer.

Distillation loss:
    L_distil = α * KL(student_logits || teacher_logits)
             + (1-α) * L_hard(student_logits, true_labels)

    where KL is computed on the score sub-vocabulary at each criterion position.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from writing.model.logit_extractor import CRITERION_SCORE_POSITIONS
from writing.training.loss import MultiCriteriaLoss, LossConfig

if TYPE_CHECKING:
    from writing.model.t5_scorer import T5WritingScorer

logger = logging.getLogger(__name__)

CRITERIA = ("tr", "cc", "lr", "gr")


@dataclass
class DistillationConfig:
    alpha: float = 0.5            # weight for soft KL loss vs hard label loss
    temperature: float = 4.0     # temperature for softening teacher logits
    hard_loss_config: LossConfig | None = None


class DistillationLoss(torch.nn.Module):
    """
    Combined distillation loss:
        L = alpha * KL_soft + (1-alpha) * L_hard_multi_criteria
    """

    def __init__(self, config: DistillationConfig | None = None) -> None:
        super().__init__()
        self.config = config or DistillationConfig()
        self.hard_loss = MultiCriteriaLoss(config.hard_loss_config or LossConfig())
        self.T = self.config.temperature

    def _kl_on_score_vocab(
        self,
        student_logits: torch.Tensor,  # [B, seq_len, vocab]
        teacher_logits: torch.Tensor,  # [B, seq_len, vocab]
        score_token_ids: list[int],
    ) -> torch.Tensor:
        """
        Compute KL divergence over score sub-vocabulary at all criterion positions.
        """
        total_kl = torch.tensor(0.0, device=student_logits.device)
        for criterion, pos in CRITERION_SCORE_POSITIONS.items():
            s_sub = student_logits[:, pos, :][:, score_token_ids]   # [B, N_bands]
            t_sub = teacher_logits[:, pos, :][:, score_token_ids]   # [B, N_bands]

            s_log_probs = F.log_softmax(s_sub / self.T, dim=-1)
            t_probs = F.softmax(t_sub / self.T, dim=-1)

            kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean")
            total_kl = total_kl + kl * (self.T ** 2)  # scale per Hinton et al.

        return total_kl / len(CRITERIA)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        pred_scores: dict[str, torch.Tensor],   # from student extractor
        target_scores: dict[str, torch.Tensor], # ground truth
        score_token_ids: list[int],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.config

        # Soft KL distillation
        kl_loss = self._kl_on_score_vocab(
            student_logits, teacher_logits.detach(), score_token_ids
        )

        # Hard label multi-criteria loss
        hard_loss, components = self.hard_loss(pred_scores, target_scores)

        total = cfg.alpha * kl_loss + (1 - cfg.alpha) * hard_loss
        components["kl_distil"] = kl_loss
        components["distil_total"] = total
        return total, components


class KnowledgeDistiller:
    """
    Manages the distillation training loop.

    Usage:
        distiller = KnowledgeDistiller(teacher, student, config)
        distiller.distil(train_loader, optimizer, n_epochs)
    """

    def __init__(
        self,
        teacher: "T5WritingScorer",
        student: "T5WritingScorer",
        config: DistillationConfig | None = None,
    ) -> None:
        self.teacher = teacher
        self.student = student
        self.config = config or DistillationConfig()
        self.loss_fn = DistillationLoss(self.config)

        # Teacher is frozen
        for p in self.teacher.model.parameters():
            p.requires_grad = False
        self.teacher.eval()

    def distil_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_scores: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Single distillation step. Returns (loss, components)."""
        self.teacher.eval()
        self.student.train()

        # Teacher forward (no grad)
        with torch.no_grad():
            teacher_out = self.teacher.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=self.teacher._criterion_input_ids.expand(
                    input_ids.size(0), -1
                ),
            )

        # Student forward
        student_out = self.student.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=self.student._criterion_input_ids.expand(
                input_ids.size(0), -1
            ),
        )
        pred_scores = self.student.extractor.extract_from_logits(
            student_out.logits, CRITERION_SCORE_POSITIONS
        )

        loss, components = self.loss_fn(
            student_logits=student_out.logits,
            teacher_logits=teacher_out.logits,
            pred_scores=pred_scores,
            target_scores=target_scores,
            score_token_ids=self.student.extractor.score_token_ids,
        )
        return loss, components

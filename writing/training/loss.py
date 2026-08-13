"""
Multi-Criteria Loss for T5 Writing Scorer.

L = Σ_c [λ_c * MSE(ŷ_c, y_c)] + λ_qwk * QWK_proxy(ŷ_overall, y_overall)

QWK proxy: differentiable approximation using soft confusion matrix
(Rk loss / neural QWK by Beckham & Pal, 2017).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

CRITERIA = ("tr", "cc", "lr", "gr")


@dataclass
class LossConfig:
    # Per-criterion MSE weights (should sum to 1.0)
    lambda_tr: float = 0.25
    lambda_cc: float = 0.25
    lambda_lr: float = 0.25
    lambda_gr: float = 0.25

    # QWK proxy loss weight (applied on mean overall score)
    lambda_qwk: float = 0.5

    # Number of ordinal classes for QWK proxy (19 classes: 0.0..9.0 step 0.5)
    n_classes: int = 19
    max_band: float = 9.0


class DifferentiableQWKLoss(nn.Module):
    """
    Differentiable proxy for Quadratic Weighted Kappa.

    Builds soft confusion matrix via outer product of soft label distributions,
    then applies quadratic weight matrix.

    Reference: Beckham & Pal (2017), "Unimodal Probability Distributions for
    Deep Ordinal Classification."
    """

    def __init__(self, n_classes: int = 19, max_band: float = 9.0) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.max_band = max_band
        step = max_band / (n_classes - 1)
        self.bands = torch.arange(n_classes, dtype=torch.float32) * step  # [0.0, 0.5, ..., 9.0]

        # Quadratic weight matrix W[i,j] = (i-j)^2 / (n-1)^2
        W = torch.zeros(n_classes, n_classes)
        for i in range(n_classes):
            for j in range(n_classes):
                W[i, j] = (i - j) ** 2 / (n_classes - 1) ** 2
        self.register_buffer("W", W)
        self.register_buffer("bands_buf", self.bands)

    def _to_soft_labels(self, scores: torch.Tensor) -> torch.Tensor:
        """
        Convert continuous scores [B] to soft class distributions [B, K]
        using a triangular distribution centred on the nearest class.
        """
        # scores: [B], bands: [K]
        bands = self.bands_buf.to(scores.device)  # type: ignore[attr-defined]
        diffs = scores.unsqueeze(1) - bands.unsqueeze(0)  # [B, K]
        # Soft assignment: inverse-distance weighting
        probs = F.softmax(-diffs.abs() * 4.0, dim=-1)  # [B, K]
        return probs

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   continuous predictions [B] in [0, 9]
            target: continuous targets     [B] in [0, 9]

        Returns:
            scalar QWK proxy loss (lower = better alignment)
        """
        W = self.W.to(pred.device)  # type: ignore[attr-defined]
        p = self._to_soft_labels(pred)    # [B, K]
        q = self._to_soft_labels(target)  # [B, K]

        # Soft confusion matrix E[i,j] = mean over batch of p_i * q_j
        E = torch.einsum("bi,bj->ij", p, q) / pred.size(0)  # [K, K]

        # Normalise rows and columns
        p_mean = p.mean(0)  # [K]
        q_mean = q.mean(0)  # [K]
        O_expected = torch.outer(p_mean, q_mean)  # [K, K]

        numerator = (W * E).sum()
        denominator = (W * O_expected).sum() + 1e-8

        qwk_proxy = numerator / denominator
        return qwk_proxy  # minimising this ≈ maximising QWK


class MultiCriteriaLoss(nn.Module):
    """
    Combined loss for multi-criterion IELTS Writing scoring.

    Loss = Σ_c [λ_c * MSE(ŷ_c, y_c)] + λ_qwk * QWKProxy(ŷ_overall, y_overall)
    """

    def __init__(self, config: LossConfig | None = None) -> None:
        super().__init__()
        self.config = config or LossConfig()
        self.qwk_loss = DifferentiableQWKLoss(
            n_classes=self.config.n_classes,
            max_band=self.config.max_band,
        )
        self.criterion_weights = {
            "tr": self.config.lambda_tr,
            "cc": self.config.lambda_cc,
            "lr": self.config.lambda_lr,
            "gr": self.config.lambda_gr,
        }

    def forward(
        self,
        pred_scores: dict[str, torch.Tensor],   # {criterion: [B]}
        target_scores: dict[str, torch.Tensor], # {criterion: [B]}
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Returns:
            (total_loss, component_losses_dict)
        """
        component_losses: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=next(iter(pred_scores.values())).device)

        for c in CRITERIA:
            mse = F.mse_loss(pred_scores[c], target_scores[c])
            component_losses[f"mse_{c}"] = mse
            total = total + self.criterion_weights[c] * mse

        # Overall = mean of 4 criteria
        pred_overall = torch.stack([pred_scores[c] for c in CRITERIA], dim=1).mean(dim=1)
        tgt_overall = torch.stack([target_scores[c] for c in CRITERIA], dim=1).mean(dim=1)

        qwk_proxy = self.qwk_loss(pred_overall, tgt_overall)
        component_losses["qwk_proxy"] = qwk_proxy
        total = total + self.config.lambda_qwk * qwk_proxy

        component_losses["total"] = total
        return total, component_losses

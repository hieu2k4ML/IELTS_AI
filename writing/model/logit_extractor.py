"""
Logit Extractor: reads per-criterion scores directly from T5 decoder logits
at designated score token positions.

Approach:
    - Define a vocabulary of score tokens: "0.0", "0.5", ..., "9.0" (19 tokens)
    - During a special "scoring pass", the decoder is conditioned on a
      criterion prefix (e.g. "<tr>") and the logits at the NEXT position
      are collected and softmax'd over the score sub-vocabulary only.
    - Expected value = Σ score_i × P(score_i)  gives a continuous prediction.

Two scoring modes are supported:
    - CLASSIFICATION: argmax over 19 classes (bands 0.0..9.0 in 0.5 steps)
    - REGRESSION: expected value (soft prediction)
"""
from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# IELTS band scores as strings
BAND_STRINGS: list[str] = [f"{b / 2:.1f}" for b in range(0, 19)]  # "0.0" .. "9.0"
BAND_VALUES: list[float] = [b / 2 for b in range(0, 19)]
N_BANDS = len(BAND_STRINGS)  # 19

# Criterion prefix tokens expected in decoder input
CRITERION_PREFIXES: dict[str, str] = {
    "tr": "<tr>",
    "cc": "<cc>",
    "lr": "<lr>",
    "gr": "<gr>",
}


class ScoringMode(str, Enum):
    CLASSIFICATION = "classification"   # argmax
    REGRESSION = "regression"           # expected value (soft)


class LogitExtractor:
    """
    Extracts IELTS criterion scores from T5 decoder logits.

    Args:
        tokenizer: the T5 tokenizer (must have score tokens in vocab)
        mode: REGRESSION (default) gives soft expected values;
              CLASSIFICATION gives hard 0.5-step predictions.
    """

    def __init__(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        mode: ScoringMode = ScoringMode.REGRESSION,
    ) -> None:
        self.tokenizer = tokenizer
        self.mode = mode
        self._score_token_ids: list[int] = self._build_score_token_ids()
        self._band_tensor = torch.tensor(BAND_VALUES, dtype=torch.float32)

    def _build_score_token_ids(self) -> list[int]:
        """Map each band string to its token ID in the tokenizer vocab."""
        ids = []
        for band_str in BAND_STRINGS:
            enc = self.tokenizer.encode(band_str, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError(
                    f"Band token '{band_str}' encodes to {len(enc)} tokens; "
                    f"expected exactly 1. Add it to the tokenizer special tokens."
                )
            ids.append(enc[0])
        return ids

    @property
    def score_token_ids(self) -> list[int]:
        return self._score_token_ids

    def extract_from_logits(
        self,
        logits: torch.Tensor,  # shape: [batch, seq_len, vocab_size]
        score_positions: dict[str, int],  # {"tr": pos_idx, "cc": pos_idx, ...}
    ) -> dict[str, torch.Tensor]:
        """
        Extract per-criterion score distributions from logits at specified positions.

        Args:
            logits: raw decoder logits (float32)
            score_positions: mapping criterion → position index in seq_len

        Returns:
            dict criterion → tensor of shape [batch] (expected values)
        """
        device = logits.device
        band_t = self._band_tensor.to(device)
        score_ids = torch.tensor(self._score_token_ids, device=device)

        results: dict[str, torch.Tensor] = {}
        for criterion, pos in score_positions.items():
            # [batch, vocab_size] → [batch, N_BANDS]
            pos_logits = logits[:, pos, :]
            sub_logits = pos_logits[:, score_ids]
            probs = F.softmax(sub_logits, dim=-1)  # [batch, N_BANDS]

            if self.mode == ScoringMode.REGRESSION:
                scores = (probs * band_t).sum(dim=-1)  # [batch]
            else:  # CLASSIFICATION
                idx = probs.argmax(dim=-1)  # [batch]
                scores = band_t[idx]

            results[criterion] = scores

        return results

    def snap_to_half(self, scores: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Round continuous scores to nearest 0.5 band."""
        return {k: (v * 2).round() / 2 for k, v in scores.items()}

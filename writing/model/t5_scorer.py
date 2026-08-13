"""
T5 Writing Scorer: distilled T5 encoder-decoder model that scores IELTS
Writing essays on four criteria (TR, CC, LR, GR) in a single forward pass.

Architecture:
    - Encoder: processes the concatenation [task_prefix] + [prompt] + [essay]
    - Decoder: conditioned on criterion prefix tokens, emits score logits
    - LogitExtractor: reads expected band value from score token positions
    - All 4 criteria are scored in ONE batched forward pass (no autoregressive generation)

Input format:
    "score writing: [task1|task2] <prompt> [SEP] <essay>"

Decoder input:
    "<tr> <cc> <lr> <gr>"  (4 criterion tokens as decoder input IDs)
    We read logits at positions 0,1,2,3 of the decoder output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, T5TokenizerFast

from writing.model.logit_extractor import LogitExtractor, ScoringMode

CRITERIA = ("tr", "cc", "lr", "gr")
CRITERION_SCORE_POSITIONS = {c: i for i, c in enumerate(CRITERIA)}  # {tr:0, cc:1, lr:2, gr:3}

# Special tokens to add to the tokenizer
SPECIAL_TOKENS: list[str] = ["<tr>", "<cc>", "<lr>", "<gr>", "[SEP]"]
# Plus score tokens: "0.0", "0.5", ..., "9.0"
SCORE_TOKENS: list[str] = [f"{b/2:.1f}" for b in range(0, 19)]


@dataclass
class T5ScorerConfig:
    model_name_or_path: str = "google/flan-t5-base"  # distilled checkpoint
    max_input_length: int = 512
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    scoring_mode: ScoringMode = ScoringMode.REGRESSION
    dropout_rate: float = 0.1


class T5WritingScorer(nn.Module):
    """
    Distilled T5 model for IELTS Writing scoring.

    Scores all 4 criteria in a single forward pass by:
    1. Encoding prompt+essay via the T5 encoder
    2. Feeding criterion prefix tokens as decoder input
    3. Extracting expected band values from decoder logits at criterion positions
    """

    def __init__(self, config: T5ScorerConfig | None = None) -> None:
        super().__init__()
        self.config = config or T5ScorerConfig()
        self.device = torch.device(self.config.device)

        # Load tokenizer & add special tokens
        self.tokenizer = T5TokenizerFast.from_pretrained(self.config.model_name_or_path)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": SPECIAL_TOKENS + SCORE_TOKENS}
        )

        # Load model & resize embeddings to match new vocab
        self.model = T5ForConditionalGeneration.from_pretrained(
            self.config.model_name_or_path
        )
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.to(self.device)

        # Logit extractor
        self.extractor = LogitExtractor(self.tokenizer, mode=self.config.scoring_mode)

        # Pre-build decoder input IDs for criterion tokens (shape: [1, 4])
        self._criterion_input_ids: torch.Tensor = self._build_criterion_input_ids()

    def _build_criterion_input_ids(self) -> torch.Tensor:
        """Build the fixed decoder input: "<tr> <cc> <lr> <gr>"."""
        token_strs = [f"<{c}>" for c in CRITERIA]
        ids = [
            self.tokenizer.convert_tokens_to_ids(t)
            for t in token_strs
        ]
        return torch.tensor([ids], dtype=torch.long, device=self.device)  # [1, 4]

    def encode_input(
        self,
        prompts: list[str],
        essays: list[str],
        task_types: list[Literal["task1", "task2"]],
    ) -> dict[str, torch.Tensor]:
        """Tokenize and encode batch of (prompt, essay) pairs."""
        texts = [
            f"score writing: {tt} {p} [SEP] {e}"
            for tt, p, e in zip(task_types, prompts, essays)
        ]
        enc = self.tokenizer(
            texts,
            max_length=self.config.max_input_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass. Returns dict of criterion → score tensor [batch].

        The decoder input is the fixed criterion token sequence <tr><cc><lr><gr>.
        We read logits at those 4 positions — no autoregressive generation needed.
        """
        batch_size = input_ids.size(0)

        # Expand criterion input IDs to batch size
        dec_input = self._criterion_input_ids.expand(batch_size, -1)  # [B, 4]

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=dec_input,
        )
        # logits: [B, 4, vocab_size]
        logits = outputs.logits

        scores = self.extractor.extract_from_logits(logits, CRITERION_SCORE_POSITIONS)
        return scores  # {"tr": [B], "cc": [B], "lr": [B], "gr": [B]}

    @torch.inference_mode()
    def score_batch(
        self,
        prompts: list[str],
        essays: list[str],
        task_types: list[Literal["task1", "task2"]],
    ) -> dict[str, list[float]]:
        """
        Convenience method for inference. Returns Python float lists.
        """
        self.eval()
        enc = self.encode_input(prompts, essays, task_types)
        raw = self(enc["input_ids"], enc["attention_mask"])
        return {c: raw[c].cpu().tolist() for c in CRITERIA}

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str, config: T5ScorerConfig | None = None) -> "T5WritingScorer":
        cfg = config or T5ScorerConfig(model_name_or_path=path)
        instance = cls(cfg)
        return instance

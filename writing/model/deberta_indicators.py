"""
DeBERTa Indicator Models: fine-tuned DeBERTa-v3 models for detailed
writing quality indicators used by the calibration and safety layers.

Indicators:
    - has_intro_conclusion: bool (paragraphing quality)
    - idea_development_score: 0-3 ordinal
    - task_response_flag: on_topic / off_topic / partial
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import torch
import torch.nn as nn
from transformers import DebertaV2ForSequenceClassification, DebertaV2Tokenizer


class TaskResponseFlag(str, Enum):
    ON_TOPIC = "on_topic"
    PARTIAL = "partial"
    OFF_TOPIC = "off_topic"


@dataclass
class IndicatorOutput:
    has_intro_conclusion: bool
    idea_development_score: int         # 0, 1, 2, or 3
    task_response_flag: TaskResponseFlag
    # Raw logits for downstream use
    intro_logits: list[float] | None = None
    idea_dev_logits: list[float] | None = None
    task_resp_logits: list[float] | None = None


@dataclass
class DeBERTaIndicatorConfig:
    intro_model_path: str = "models/deberta_intro"
    idea_dev_model_path: str = "models/deberta_idea_dev"
    task_resp_model_path: str = "models/deberta_task_resp"
    max_length: int = 512
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class SingleDeBERTaClassifier(nn.Module):
    """
    Thin wrapper around DeBERTa-v3 for sequence classification.
    Supports binary (2-class) and multiclass (N-class) tasks.
    """

    def __init__(self, model_path: str, num_labels: int, device: str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        self.model = DebertaV2ForSequenceClassification.from_pretrained(
            model_path, num_labels=num_labels, ignore_mismatched_sizes=True
        ).to(self.device)
        self.tokenizer = DebertaV2Tokenizer.from_pretrained(model_path)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, texts: list[str], max_length: int = 512) -> torch.Tensor:
        """Returns logits [batch, num_labels]."""
        enc = self.tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc)
        return out.logits.cpu()


class DeBERTaIndicatorModels:
    """
    Orchestrates three DeBERTa indicator models and returns IndicatorOutput
    for a batch of (prompt, essay) pairs.
    """

    def __init__(self, config: DeBERTaIndicatorConfig | None = None) -> None:
        self.config = config or DeBERTaIndicatorConfig()

    def _lazy_load(self) -> None:
        """Load models on first use to avoid startup overhead."""
        if hasattr(self, "_loaded"):
            return
        cfg = self.config
        self._intro_clf = SingleDeBERTaClassifier(
            cfg.intro_model_path, num_labels=2, device=cfg.device
        )
        self._idea_dev_clf = SingleDeBERTaClassifier(
            cfg.idea_dev_model_path, num_labels=4, device=cfg.device  # 0,1,2,3
        )
        self._task_resp_clf = SingleDeBERTaClassifier(
            cfg.task_resp_model_path, num_labels=3, device=cfg.device  # 3 flags
        )
        self._flag_map = {
            0: TaskResponseFlag.ON_TOPIC,
            1: TaskResponseFlag.PARTIAL,
            2: TaskResponseFlag.OFF_TOPIC,
        }
        self._loaded = True

    def predict_batch(
        self,
        prompts: list[str],
        essays: list[str],
    ) -> list[IndicatorOutput]:
        """Run all three classifiers and return IndicatorOutput per sample."""
        self._lazy_load()
        cfg = self.config
        # Combine prompt + essay for context
        texts = [f"{p} [SEP] {e}" for p, e in zip(prompts, essays)]

        intro_logits = self._intro_clf.predict(texts, cfg.max_length)
        idea_logits = self._idea_dev_clf.predict(texts, cfg.max_length)
        task_logits = self._task_resp_clf.predict(texts, cfg.max_length)

        outputs: list[IndicatorOutput] = []
        for i in range(len(texts)):
            has_intro = bool(intro_logits[i].argmax().item())
            idea_dev = int(idea_logits[i].argmax().item())
            task_resp = self._flag_map[int(task_logits[i].argmax().item())]

            outputs.append(IndicatorOutput(
                has_intro_conclusion=has_intro,
                idea_development_score=idea_dev,
                task_response_flag=task_resp,
                intro_logits=intro_logits[i].tolist(),
                idea_dev_logits=idea_logits[i].tolist(),
                task_resp_logits=task_logits[i].tolist(),
            ))
        return outputs

    def predict_one(self, prompt: str, essay: str) -> IndicatorOutput:
        return self.predict_batch([prompt], [essay])[0]

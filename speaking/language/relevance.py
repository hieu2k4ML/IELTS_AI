"""Does an answer fit the question? Compares both with a sentence embedding model."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from speaking.language.text import english
from speaking.pretrained import EMBEDDING_DIR

MAX_TOKENS = 1024  # about 750 words
# Logistic curve fitted by evaluation.run_language_eval to answers of learners, half of them paired
# with a question on another topic. At MIDPOINT both kinds of answer are equally likely.
MIDPOINT, STEEPNESS = 0.804, 80.0
# Words that tell the candidate what to do, not what to talk about
_INSTRUCTIONS = frozenset(
    "describe explain say tell talk discuss give include mention answer question topic "
    "example reason opinion think".split())


class RelevanceModel:
    """ibm-granite/granite-embedding-small-english-r2. Most similarities lie in 0.7-0.95."""

    def __init__(self, path: Path = EMBEDDING_DIR, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not (path / "config.json").exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m speaking.pretrained")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, dtype=torch.float32).to(self.device).eval()

    def embed(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        """One vector of length 1 per text."""
        import torch

        vectors = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for first in range(0, len(texts), batch_size):
            batch = by_length[first:first + batch_size]
            inputs = self.tokenizer(
                [texts[i] for i in batch], return_tensors="pt", padding=True, truncation=True,
                max_length=MAX_TOKENS).to(self.device)
            with torch.inference_mode():
                output = self.model(**inputs).last_hidden_state[:, 0]
            vectors[batch] = torch.nn.functional.normalize(output, dim=-1).cpu().numpy()
        return vectors

    def similarity(self, question: str, answer: str) -> float:
        a, b = self.embed([question, answer])
        return float(np.clip(a @ b, 0, 1))


def off_topic_probability(similarity: float) -> float:
    """If half of all answers were off topic, how likely would this one be?"""
    return 1 / (1 + math.exp(STEEPNESS * (similarity - MIDPOINT)))


def keywords(question: str) -> set[str]:
    return {
        t.lemma_.lower() for t in english()(question)
        if t.is_alpha and not t.is_stop and t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ")
    } - _INSTRUCTIONS


def keyword_coverage(question: str, answer: str) -> float | None:
    """Share of the question's content words that the answer uses. None if it has none."""
    asked = keywords(question)
    used = {t.lemma_.lower() for t in english()(answer)}
    return len(asked & used) / len(asked) if asked else None

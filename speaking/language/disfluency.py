"""
Find the words that a speaker repeated or took back.

"I go back to home, go back home" -> "I go back home". The abandoned words tell how fluent the
speaker is. Left in the text, they would look like mistakes of grammar.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

CHECKPOINT = Path("checkpoints/disfluency")


class DisfluencyTagger:
    """A small ModernBERT, trained by speaking.language.train_disfluency."""

    def __init__(
        self, path: Path = CHECKPOINT, device: str | None = None, batch_size: int = 32
    ) -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        if not (path / "config.json").exists():
            raise FileNotFoundError(
                f"{path} is missing. Run: python -m speaking.language.train_disfluency")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForTokenClassification.from_pretrained(path, dtype=torch.float32)
        self.model.to(self.device).eval()

    def __call__(self, sentences: list[str]) -> list[list[float]]:
        """For every word (text between spaces): how likely is it that the speaker abandoned it?"""
        import torch

        result: list[list[float]] = [[] for _ in sentences]
        by_length = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
        for start in range(0, len(by_length), self.batch_size):
            batch = by_length[start:start + self.batch_size]
            inputs, first = encode(self.tokenizer, [sentences[i] for i in batch])
            with torch.inference_mode():
                logits = self.model(**inputs.to(self.device)).logits
            abandoned = logits.softmax(-1)[..., 1].cpu().numpy()
            for row, (i, positions) in enumerate(zip(batch, first)):
                result[i] = [
                    0.0 if p is None else float(abandoned[row, p]) for p in positions]
        return result


@lru_cache(maxsize=1)
def default_tagger() -> DisfluencyTagger:
    return DisfluencyTagger()


def encode(tokenizer, sentences: list[str], max_length: int = 256):
    """Model inputs, and where the first token of each word is (None: beyond max_length)."""
    inputs = tokenizer(
        sentences, return_tensors="pt", padding=True, truncation=True, max_length=max_length,
        return_offsets_mapping=True)
    first = []
    for sentence, offsets in zip(sentences, inputs.pop("offset_mapping").tolist()):
        words = [m.span() for m in re.finditer(r"\S+", sentence)]
        word_of = {c: w for w, span in enumerate(words) for c in range(*span)}
        positions: dict[int, int] = {}
        for token, (start, end) in enumerate(offsets):
            if end > start and end - 1 in word_of:  # a token may start with the space before it
                positions.setdefault(word_of[end - 1], token)
        first.append([positions.get(w) for w in range(len(words))])
    return inputs, first

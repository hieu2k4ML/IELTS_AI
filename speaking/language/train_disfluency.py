"""
Train the DisfluencyTagger on the NICT JLE corpus, where repeated and abandoned words are marked.

    python -m speaking.language.train_disfluency

The 167 interviews with corrected grammar are left out: evaluation.run_language_eval tests on them.
"""
from __future__ import annotations

import json
import random
import re
import time

import numpy as np

from data_pipeline.nict_jle.load import CORRECTED, Interview, iter_interviews
from speaking.language.disfluency import CHECKPOINT, encode
from speaking.pretrained import EMBEDDING_DIR

EPOCHS, BATCH, LEARNING_RATE = 2, 48, 1e-4
VALIDATION = 100  # interviews


def _key(word: str) -> str:
    return re.sub(r"\W", "", word).lower()


def mark_abandoned(spoken: str, clean: str) -> list[bool] | None:
    """
    Which words of `spoken` are not in `clean`? Of a repeated word, the last copy is the one that
    counts. None if `clean` has words that are not in `spoken`.
    """
    kept = [_key(w) for w in clean.split() if _key(w)]
    marks = []
    for word in map(_key, reversed(spoken.split())):
        keep = not word or bool(kept) and word == kept[-1]
        if keep and word:
            kept.pop()
        marks.append(not keep)
    return None if kept else marks[::-1]


def examples(interviews: list[Interview]) -> list[tuple[str, list[bool]]]:
    """(sentence, is each word abandoned?)"""
    rows = [(s.spoken, mark_abandoned(s.spoken, s.clean)) for i in interviews for s in i.sentences]
    return [(text, marks) for text, marks in rows if marks and len(marks) > 1]


def scores(marked: list[bool], predicted: list[bool]) -> dict[str, float]:
    marked, predicted = np.array(marked), np.array(predicted)
    hits = (marked & predicted).sum()
    precision, recall = hits / max(predicted.sum(), 1), hits / marked.sum()
    return {"precision": float(precision), "recall": float(recall),
            "f1": float(2 * precision * recall / max(precision + recall, 1e-9))}


def main() -> None:
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(0)
    torch.manual_seed(0)
    tested = {i.name.removeprefix("E_") for i in iter_interviews(CORRECTED)}
    interviews = [i for i in iter_interviews() if i.name not in tested]
    random.shuffle(interviews)
    train, validation = examples(interviews[VALIDATION:]), examples(interviews[:VALIDATION])
    print(f"{len(train)} training sentences, {len(validation)} for validation", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_DIR)
    model = AutoModelForTokenClassification.from_pretrained(
        EMBEDDING_DIR, num_labels=2, dtype=torch.float32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps = EPOCHS * -(-len(train) // BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 20, steps)
    started, step, losses = time.time(), 0, []
    for _ in range(EPOCHS):
        random.shuffle(train)
        pools = [train[i:i + 50 * BATCH] for i in range(0, len(train), 50 * BATCH)]
        batches = []
        for pool in pools:  # sentences of similar length together
            pool.sort(key=lambda row: len(row[0]))
            batches += [pool[i:i + BATCH] for i in range(0, len(pool), BATCH)]
        random.shuffle(batches)
        for batch in batches:
            inputs, first = encode(tokenizer, [text for text, _ in batch])
            labels = torch.full(inputs.input_ids.shape, -100)
            for row, ((_, marks), positions) in enumerate(zip(batch, first)):
                for mark, position in zip(marks, positions):
                    if position is not None:
                        labels[row, position] = int(mark)
            loss = model(**inputs.to(device), labels=labels.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{steps}, loss {np.mean(losses[-200:]):.3f}, "
                      f"{time.time() - started:.0f} s", flush=True)
    model.save_pretrained(CHECKPOINT)
    tokenizer.save_pretrained(CHECKPOINT)

    from speaking.language.disfluency import DisfluencyTagger

    predicted = DisfluencyTagger(device=device)([text for text, _ in validation])
    result = scores([m for _, marks in validation for m in marks],
                    [p > 0.5 for row in predicted for p in row])
    (CHECKPOINT / "validation.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    main()

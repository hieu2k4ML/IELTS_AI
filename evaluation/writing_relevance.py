"""
Task 2 off-topic and partial off-topic (topic drift) helpers and benchmark cache.

    python -m evaluation.writing_relevance   # computes reports/writing_task2/relevance.json

Thresholds are chosen on `val`, never on `test`:
    - whole-essay similarity < OFF_TOPIC_SIM (0.785)         -> "off_topic"
    - second-half similarity < PARTIAL_SECOND_HALF_SIM (0.78) -> "partial" (essays >= 100 words)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluation.predictions import load_split
from speaking.language.relevance import RelevanceModel

CACHE_PATH = Path("reports/writing_task2/relevance.json")
OFF_TOPIC_SIM = 0.785
PARTIAL_SECOND_HALF_SIM = 0.78
PARTIAL_MIN_WORDS = 100


def second_half(text: str) -> str:
    """The second half of an essay by whitespace words."""
    words = text.split()
    return " ".join(words[len(words) // 2:])


def classify_topic(
    whole_sim: float, second_half_sim: float | None = None, word_count: int = 9999
) -> str:
    """Return 'off_topic', 'partial', or 'on_topic' from RelevanceModel cosine similarities."""
    if whole_sim < OFF_TOPIC_SIM:
        return "off_topic"
    if (
        second_half_sim is not None
        and word_count >= PARTIAL_MIN_WORDS
        and second_half_sim < PARTIAL_SECOND_HALF_SIM
    ):
        return "partial"
    return "on_topic"


def _auc(own: np.ndarray, other: np.ndarray) -> float:
    return float(roc_auc_score(np.repeat([1, 0], [len(own), len(other)]), np.r_[own, other]))


def _benchmark_split(rel: RelevanceModel, df, p_emb: np.ndarray, e_emb: np.ndarray,
                     own_2nd: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    groups = df.group.to_numpy()
    essays = df.essay.tolist()
    own = (p_emb * e_emb).sum(1)

    other_idx = np.array([rng.choice(np.flatnonzero(groups != g)) for g in groups])
    unrelated = (p_emb * e_emb[other_idx]).sum(1)

    p_sim = p_emb @ p_emb.T
    nearest_idx = np.array([
        cand[np.argmax(p_sim[i, cand])]
        for i, g in enumerate(groups)
        for cand in [np.flatnonzero(groups != g)]
    ])
    nearest_other = (p_emb * e_emb[nearest_idx]).sum(1)

    half_mixed = [
        " ".join(essays[i].split()[: len(essays[i].split()) // 2]
                 + essays[j].split()[len(essays[j].split()) // 2:])
        for i, j in enumerate(other_idx)
    ]
    quarter_mixed = [
        " ".join(essays[i].split()[: len(essays[i].split()) // 4]
                 + essays[j].split()[len(essays[j].split()) // 4:])
        for i, j in enumerate(other_idx)
    ]
    half_whole = (p_emb * rel.embed(half_mixed, batch_size=16)).sum(1)
    quarter_whole = (p_emb * rel.embed(quarter_mixed, batch_size=16)).sum(1)
    half_2nd = (p_emb * rel.embed([second_half(t) for t in half_mixed], batch_size=16)).sum(1)

    wc = np.array([len(e.split()) for e in essays])
    own_flags = np.array([classify_topic(float(w), float(s), int(n))
                          for w, s, n in zip(own, own_2nd, wc)])
    return {
        "n": len(df),
        "own_mean": float(own.mean()),
        "off_topic_rate": float((own_flags == "off_topic").mean()),
        "partial_rate": float((own_flags == "partial").mean()),
        "scenarios": {
            "unrelated_whole": {
                "neg_mean": float(unrelated.mean()),
                "auc": _auc(own, unrelated),
                "caught": float((unrelated < OFF_TOPIC_SIM).mean()),
            },
            "nearest_prompt_whole": {
                "neg_mean": float(nearest_other.mean()),
                "auc": _auc(own, nearest_other),
                "caught": float((nearest_other < OFF_TOPIC_SIM).mean()),
            },
            "quarter_own_whole": {
                "neg_mean": float(quarter_whole.mean()),
                "auc": _auc(own, quarter_whole),
                "caught": float((quarter_whole < OFF_TOPIC_SIM).mean()),
            },
            "half_own_whole": {
                "neg_mean": float(half_whole.mean()),
                "auc": _auc(own, half_whole),
                "caught": float((half_whole < OFF_TOPIC_SIM).mean()),
            },
            "half_own_second_half": {
                "neg_mean": float(half_2nd.mean()),
                "auc": _auc(own_2nd, half_2nd),
                "caught": float((half_2nd < PARTIAL_SECOND_HALF_SIM).mean()),
            },
        },
    }


def compute_and_save(cache_path: Path = CACHE_PATH) -> dict:
    rel = RelevanceModel()
    splits = {}
    benchmarks = {}
    for name in ("val", "calib", "test", "external"):
        df = load_split(name)
        p_emb = rel.embed(df.prompt.tolist(), batch_size=16)
        e_emb = rel.embed(df.essay.tolist(), batch_size=16)
        own = (p_emb * e_emb).sum(1)
        own_2nd = (p_emb * rel.embed([second_half(e) for e in df.essay], batch_size=16)).sum(1)
        splits[name] = {
            "sample_id": df.sample_id.tolist(),
            "whole": [round(float(x), 6) for x in own],
            "second_half": [round(float(x), 6) for x in own_2nd],
        }
        if name in ("val", "test"):
            benchmarks[name] = _benchmark_split(rel, df, p_emb, e_emb, own_2nd)
        print(f"relevance {name}: n={len(df)} own_mean={own.mean():.3f}", flush=True)

    payload = {
        "thresholds": {
            "off_topic_sim": OFF_TOPIC_SIM,
            "partial_second_half_sim": PARTIAL_SECOND_HALF_SIM,
            "partial_min_words": PARTIAL_MIN_WORDS,
        },
        "splits": splits,
        "benchmarks": benchmarks,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def load_cache(cache_path: Path = CACHE_PATH) -> dict:
    if not cache_path.exists():
        return compute_and_save(cache_path)
    return json.loads(cache_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    data = compute_and_save()
    print(json.dumps(data["benchmarks"], indent=2))

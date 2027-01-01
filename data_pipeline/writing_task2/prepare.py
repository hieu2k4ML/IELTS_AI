"""
Clean the raw Task 2 data and split it by PROMPT, so no test prompt is seen in training.

    python -m data_pipeline.writing_task2.prepare

Why the published overall band is not used: Writing9 computes it as the rounded criterion mean
minus a penalty that depends only on word count (-1 to -5 bands below 250 words). A model scored on
it is rewarded for counting words, so `overall` is recomputed here with the IELTS formula.

Output: data/processed/writing_task2/{train,val,calib,test,external}.parquet + data_report.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import radius_neighbors_graph

from data_pipeline.writing_task2.download import RAW_DIR
from evaluation.metrics import (
    mae,
    quadratic_weighted_kappa,
    round_half_array,
    to_integer_bands,
)

OUT_DIR = Path("data/processed/writing_task2")
CRITERIA = ("tr", "cc", "lr", "gr")
SPLIT_FRACTIONS = {"train": 0.65, "val": 0.10, "calib": 0.10, "test": 0.15}
SEED = 42
MIN_WORDS = 50
PROMPT_SIMILARITY = 0.6    # prompts at least this similar are treated as the same prompt
ESSAY_SIMILARITY = 0.8


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def similarity_groups(texts: list[str], threshold: float, **tfidf_kwargs) -> np.ndarray:
    """Connected components of the graph linking texts with cosine similarity >= threshold."""
    X = TfidfVectorizer(**tfidf_kwargs).fit_transform(texts)
    graph = radius_neighbors_graph(X, radius=1 - threshold, metric="cosine", n_jobs=-1)
    return connected_components(graph, directed=False)[1]


def label_agreement(df: pd.DataFrame, min_similarity: float = 0.95) -> dict:
    """How consistently near-identical essays were labelled (some pairs are revised drafts)."""
    X = TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform(df.essay.map(normalise))
    pairs = radius_neighbors_graph(X, radius=1 - min_similarity, metric="cosine").tocoo()
    once = pairs.row < pairs.col
    a, b = (df.overall.to_numpy()[idx[once]] for idx in (pairs.row, pairs.col))
    return {"min_similarity": min_similarity, "pairs": int(once.sum()),
            "overall_qwk": round(quadratic_weighted_kappa(
                to_integer_bands(a), to_integer_bands(b)), 3),
            "overall_mae": round(mae(a, b), 3)}


def merge_groups(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest partition in which rows sharing a group in `a` OR in `b` stay together."""
    from scipy.sparse import coo_matrix

    n_a, n_b = a.max() + 1, b.max() + 1
    bipartite = coo_matrix((np.ones(len(a)), (a, n_a + b)), shape=(n_a + n_b, n_a + n_b))
    return connected_components(bipartite, directed=False)[1][a]


def assign_splits(groups: np.ndarray, fractions: dict[str, float], seed: int) -> np.ndarray:
    """Assign whole groups to splits. Groups too big for a held-out split go to train."""
    rng = np.random.default_rng(seed)
    ids, counts = np.unique(groups, return_counts=True)
    target = {s: f * len(groups) for s, f in fractions.items()}
    filled = dict.fromkeys(fractions, 0)
    held_out = [s for s in fractions if s != "train"]
    # One prompt may fill at most 10% of a held-out split, so no single prompt dominates it
    max_size = 0.1 * min(target[s] for s in held_out)
    split_of: dict[int, str] = {}
    for i in rng.permutation(len(ids)):
        size = counts[i]
        split = "train"
        if size <= max_size:
            open_splits = [s for s in held_out if filled[s] + size <= target[s]]
            if open_splits:
                split = min(open_splits, key=lambda s: filled[s] / target[s])
        split_of[ids[i]] = split
        filled[split] += size
    return np.array([split_of[g] for g in groups])


def load_writing9() -> pd.DataFrame:
    return pd.read_parquet(RAW_DIR / "writing9_task2.parquet").rename(columns={
        "essay_id": "sample_id", "question": "prompt", "essay_text": "essay",
        "task_achievement_band": "tr", "coherence_cohesion_band": "cc",
        "lexical_resource_band": "lr", "grammatical_range_band": "gr",
        "overall_band": "published_overall",
    })[["sample_id", "prompt", "essay", *CRITERIA, "published_overall"]].astype(
        {c: float for c in (*CRITERIA, "published_overall")}
    )


def load_external() -> pd.DataFrame:
    # IDs restart in each source file, so keep the file name in the sample id
    df = pd.concat([pd.read_parquet(RAW_DIR / f"sgrades_{s}.parquet").assign(file=s)
                    for s in ("train", "validation")], ignore_index=True)
    df = df[df.Task_Type == 2].rename(
        columns={"Question": "prompt", "Essay": "essay", "Overall_Score": "overall"})
    df["sample_id"] = "sgrades_" + df.file + "_" + df.ID.astype(str)
    return df[["sample_id", "prompt", "essay", "overall"]]


def main() -> None:
    report: dict = {"seed": SEED}
    df = load_writing9()
    report["raw"] = len(df)
    df = df[df.essay.str.split().str.len() >= MIN_WORDS]
    df = df[~df.essay.map(normalise).duplicated()].reset_index(drop=True)
    report["after_length_and_exact_dedup"] = len(df)

    df["overall"] = round_half_array(df[list(CRITERIA)].mean(axis=1))
    report["published_overall_lowered_by_length_rule"] = int(
        (df.published_overall < df.overall).sum())

    report["near_duplicate_label_agreement"] = label_agreement(df)

    external = load_external()
    external = external[~external.essay.map(normalise).duplicated()]
    if df.sample_id.duplicated().any() or external.sample_id.duplicated().any():
        raise ValueError("sample_id must be unique")
    report["external_raw"] = len(external)

    # Group over both sources together, so external rows leaking into training can be dropped
    prompts = pd.concat([df.prompt, external.prompt]).map(normalise).tolist()
    essays = pd.concat([df.essay, external.essay]).map(normalise).tolist()
    unique_prompts, inverse = np.unique(prompts, return_inverse=True)
    prompt_groups = similarity_groups(
        list(unique_prompts), PROMPT_SIMILARITY, stop_words="english", sublinear_tf=True
    )[inverse]
    essay_groups = similarity_groups(essays, ESSAY_SIMILARITY, sublinear_tf=True, min_df=2)
    groups = merge_groups(prompt_groups, essay_groups)
    df["group"] = groups[: len(df)]
    external["group"] = groups[len(df):]
    sizes = df.group.value_counts()
    report["prompt_groups"] = len(sizes)
    report["largest_group"] = int(sizes.iloc[0])

    df["split"] = assign_splits(df.group.to_numpy(), SPLIT_FRACTIONS, SEED)

    seen_essays = set(essay_groups[: len(groups) - len(external)])
    external = external[~pd.Series(essay_groups[-len(external):],
                                   index=external.index).isin(seen_essays)]
    external["prompt_seen_in_train"] = external.group.isin(df[df.split == "train"].group)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report["splits"] = {}
    for split, part in df.groupby("split"):
        part.drop(columns="split").to_parquet(OUT_DIR / f"{split}.parquet", index=False)
        report["splits"][split] = {
            "essays": len(part), "prompt_groups": int(part.group.nunique()),
            "overall_mean": round(part.overall.mean(), 3),
        }
    external.to_parquet(OUT_DIR / "external.parquet", index=False)
    report["external"] = {"essays": len(external),
                          "prompt_seen_in_train": int(external.prompt_seen_in_train.sum())}
    (OUT_DIR / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

import numpy as np

from data_pipeline.writing_task2.prepare import (
    SPLIT_FRACTIONS,
    assign_splits,
    merge_groups,
    normalise,
    similarity_groups,
)


def test_no_group_is_shared_between_splits():
    rng = np.random.default_rng(0)
    groups = np.concatenate([np.zeros(400, int), rng.integers(1, 200, 1600)])
    splits = assign_splits(groups, SPLIT_FRACTIONS, seed=1)
    assert all(len(set(splits[groups == g])) == 1 for g in np.unique(groups))
    assert set(splits[groups == 0]) == {"train"}  # one dominant prompt stays out of held-out sets
    for split, fraction in SPLIT_FRACTIONS.items():
        assert abs((splits == split).mean() - fraction) < 0.03


def test_split_is_reproducible():
    groups = np.repeat(np.arange(100), 5)
    first, second = (assign_splits(groups, SPLIT_FRACTIONS, seed=7) for _ in range(2))
    assert (first == second).all()


def test_merge_groups_is_transitive():
    a = np.array([0, 0, 1, 2, 3])
    b = np.array([0, 1, 1, 2, 2])
    merged = merge_groups(a, b)
    assert merged[0] == merged[1] == merged[2]
    assert merged[3] == merged[4] != merged[0]


def test_near_identical_prompts_share_a_group():
    texts = [normalise(t) for t in (
        "Some people say History is one of the most important school subjects.",
        "8. some people say history is one of the MOST important school subjects",
        "Governments should spend more money on railways than roads.",
    )]
    g = similarity_groups(texts, 0.6)
    assert g[0] == g[1] != g[2]

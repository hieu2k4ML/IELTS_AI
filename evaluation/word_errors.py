"""Word error rate, with the alignment kept so that each kind of error can be counted."""
from __future__ import annotations

from collections.abc import Iterable

Pair = tuple[str | None, str | None]  # (reference, hypothesis); None = missing on that side


def align_words(reference: list[str], hypothesis: list[str]) -> list[Pair]:
    """Cheapest way to edit one word list into the other."""
    n, m = len(reference), len(hypothesis)
    cost = [[i + j if i * j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
            )
    pairs: list[Pair] = []
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((reference[i], hypothesis[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            pairs.append((reference[i], None))
        else:
            j -= 1
            pairs.append((None, hypothesis[j]))
    return pairs[::-1]


def error_rates(pairs: Iterable[Pair]) -> dict[str, float]:
    """Substitutions, deletions, insertions and their sum, per reference word."""
    pairs = list(pairs)
    words = max(sum(r is not None for r, _ in pairs), 1)
    substituted = sum(r is not None and h is not None and r != h for r, h in pairs)
    deleted = sum(h is None for _, h in pairs)
    inserted = sum(r is None for r, _ in pairs)
    return {
        "wer": (substituted + deleted + inserted) / words,
        "substituted": substituted / words,
        "deleted": deleted / words,
        "inserted": inserted / words,
        "words": words,
    }

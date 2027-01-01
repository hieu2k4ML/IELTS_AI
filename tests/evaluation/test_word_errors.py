import pytest

from evaluation.word_errors import align_words, error_rates


def test_alignment_keeps_each_kind_of_error():
    pairs = align_words("i i think um it is good".split(), "i think it is very bad".split())
    assert [p for p in pairs if p[0] != p[1]] == [
        ("i", None), ("um", None), (None, "very"), ("good", "bad"),
    ]
    rates = error_rates(pairs)
    assert rates["wer"] == pytest.approx(4 / 7)
    assert (rates["substituted"], rates["deleted"], rates["inserted"]) == pytest.approx(
        (1 / 7, 2 / 7, 1 / 7))


@pytest.mark.parametrize("reference, hypothesis, wer", [
    ([], [], 0.0), (["a"], [], 1.0), ([], ["a"], 1.0), (["a", "b"], ["a", "b"], 0.0),
])
def test_empty_sides(reference, hypothesis, wer):
    assert error_rates(align_words(reference, hypothesis))["wer"] == wer

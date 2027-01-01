"""The reports in results/speaking must match the numbers stored next to them."""
import json

import numpy as np
import pytest

from evaluation import run_apa_eval, run_asr_eval, run_language_eval
from evaluation.run_asr_eval import RESULTS_DIR
from speaking.language import relevance
from speaking.language.grammar import Mistake
from speaking.pronunciation.dataset import Clip
from speaking.pronunciation.model import ASPECTS, Prediction


@pytest.mark.parametrize("module, name", [
    (run_asr_eval, "ASR"), (run_apa_eval, "PRONUNCIATION"), (run_language_eval, "LANGUAGE")])
def test_reports_were_generated_not_edited(module, name):
    metrics = json.loads((RESULTS_DIR / f"{name.lower()}_metrics.json").read_text("utf-8"))
    assert (RESULTS_DIR / f"{name}.md").read_text("utf-8") == module.markdown(metrics)


def test_the_off_topic_curve_is_the_fitted_one():
    metrics = json.loads((RESULTS_DIR / "language_metrics.json").read_text("utf-8"))
    curve = metrics["relevance"]["curve"]
    assert curve["midpoint"] == pytest.approx(relevance.MIDPOINT, abs=0.002)
    assert curve["steepness"] == pytest.approx(relevance.STEEPNESS, rel=0.05)


def test_true_words_get_the_punctuation_of_the_recogniser():
    said = run_language_eval.punctuated("so i mean i'm not sure is it", "I mean, I'm sure. Is it big?")
    assert said == "so I mean, I'm not sure. is it?"


def test_when_two_corrections_agree():
    ours = Mistake(4, 8, "likes", "agreement")
    liked, later, missing = (
        Mistake(4, 8, "liked", "tense"), Mistake(9, 12, "", "syntax"), Mistake(8, 8, "to", "syntax"))
    assert run_language_eval.same_place(ours, liked) and run_language_eval.same_place(ours, missing)
    assert not run_language_eval.same_place(ours, later)
    assert run_language_eval.same_correction(ours, ours)
    assert not run_language_eval.same_correction(ours, liked)


def test_spoken_spellings_are_not_errors():
    assert run_asr_eval._words("I'm gonna go, 'cause... Erm, OK!") == (
        run_asr_eval._words("I'm going to go because, uh, okay."))


def _scored(rng, noise):
    """Clips of 8 speakers and predictions that are off by `noise`."""
    clips, predictions = [], []
    for i in range(80):
        expert = {"utterance": rng.uniform(0, 10, len(ASPECTS)), "words": rng.uniform(0, 10, 3),
                  "phones": rng.uniform(0, 2, 7)}
        clips.append(Clip(None, f"s{i % 8}", 20, **expert))
        predictions.append(Prediction(*(
            100 * (expert[k] / top + rng.normal(0, noise, len(expert[k])))
            for k, top in (("utterance", 10), ("words", 10), ("phones", 2)))))
    return clips, predictions


def test_compare_matches_numpy_and_brackets_it():
    clips, predictions = _scored(np.random.default_rng(0), noise=0.2)
    result = run_apa_eval.compare(clips, predictions)
    for level in ("words", "phones"):
        expected = np.corrcoef(np.concatenate([getattr(c, level) for c in clips]),
                               np.concatenate([getattr(p, level) for p in predictions]))[0, 1]
        assert result[level]["pcc"] == pytest.approx(expected)
    for aspect in result.values():
        assert aspect["ci95"][0] < aspect["pcc"] < aspect["ci95"][1]


def test_rater_marks():
    assert run_apa_eval._phone_scores("W {IY0} (TH) [T] K") == [2, 1, 0, 2]

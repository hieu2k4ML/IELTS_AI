"""
Do the grammar, vocabulary and relevance measures agree with people?

    python -m evaluation.run_asr_eval transcribe   # first: the recognised text of the meetings
    python -m evaluation.run_language_eval run     # the models: about 45 min on a 2 GB laptop GPU
    python -m evaluation.run_language_eval report  # results/speaking/{LANGUAGE.md,...}: 5 min

What the models answered is kept in reports/speaking/language: delete it after changing them.
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.schemas.speaking_sample import VocabResponse
from data_pipeline.fetch import fetch_all
from data_pipeline.nict_jle.load import CORRECTED, NATIVES, Interview, iter_interviews
from evaluation.run_asr_eval import CACHE_DIR as ASR_CACHE
from evaluation.run_asr_eval import RESULTS_DIR
from evaluation.run_eval import _table
from evaluation.word_errors import align_words
from speaking.features.feature_extractor import FeatureExtractor
from speaking.features.speech_features import SpeechFeatureExtractor
from speaking.language.disfluency import DisfluencyTagger
from speaking.language.grammar import (
    KINDS,
    MIN_WORDS,
    WORD_CHOICE,
    GrammarChecker,
    GrammarCorrector,
    Mistake,
    find_mistakes,
)
from speaking.language.relevance import (
    MIDPOINT,
    RelevanceModel,
    keyword_coverage,
)
from speaking.language.text import fluent_sentences, split_sentences
from speaking.language.train_disfluency import mark_abandoned, scores
from speaking.language.vocabulary import profile
from speaking.pretrained import GRAMMAR_DIR, GRAMMAR_T5, GRAMMAR_T5_DIR
from speaking.pronunciation.lexicon import split_words
from speaking.services.local_gec import LocalGECClient

CACHE_DIR = Path("reports/speaking/language")
ESSAYS = Path("data/processed/writing_task2/test.parquet")
MODELS = {"bart": (GRAMMAR_DIR, ""), "t5": (GRAMMAR_T5_DIR, "gec: ")}
DEFAULT, TAGGER = "bart", "disfluency"
GRAMMAR = tuple(k for k in KINDS if k != WORD_CHOICE)
ANSWER_WORDS = 200  # about two minutes of speech


# ---------------------------------------------------------------------------
# What people said
# ---------------------------------------------------------------------------
def opening(interview: Interview, limit: int) -> str | None:
    """The first `limit` words, up to the end of a sentence. None if the speaker said less."""
    said: list[str] = []
    words = 0
    for sentence in interview.sentences:
        said.append(sentence.spoken)
        words += len(split_words(sentence.spoken))
        if words >= limit:
            return " ".join(said)
    return None


def whole(interview: Interview) -> str:
    return " ".join(s.spoken for s in interview.sentences)


def punctuated(words: str, recognised: str) -> str:
    """The words that were really said, with the punctuation that the recogniser wrote."""
    tokens = recognised.split()
    marks = iter([re.sub(r"^.*[\w']", "", t) for t in tokens])
    said: list[str] = []
    for word, token in align_words(
        words.lower().split(), [re.sub(r"[^\w']", "", t.lower()) for t in tokens]
    ):
        mark = "" if token is None else next(marks)
        if word is not None:
            said.append(re.sub(r"^i\b", "I", word) + mark)
        elif mark and said and said[-1][-1].isalnum():
            said[-1] += mark
    return " ".join(said)


def meetings() -> dict[str, list[str]]:
    clips = json.loads((ASR_CACHE / "ami__small.json").read_text(encoding="utf-8"))["clips"]
    return {
        "true": [punctuated(c["text"], c["hypothesis"]) for c in clips],
        "recognised": [c["hypothesis"] for c in clips],
    }


# ---------------------------------------------------------------------------
# What the models answered
# ---------------------------------------------------------------------------
class Saved:
    """The answers of a model to many sentences. Stands in for the model when it is called."""

    def __init__(self, name: str) -> None:
        self.path = CACHE_DIR / f"{name}.json"
        self.answers: dict = (
            json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {})

    def __call__(self, sentences: list[str]) -> list:
        return [self.answers[s] for s in sentences]

    def add(self, sentences: list[str], model, chunk: int = 2000) -> None:
        new = [s for s in dict.fromkeys(sentences) if s not in self.answers]
        started = time.time()
        for first in range(0, len(new), chunk):
            part = new[first:first + chunk]
            self.answers |= zip(part, model(part))
            self.path.write_text(json.dumps(self.answers), encoding="utf-8")
            print(f"{self.path.stem}: {first + len(part)}/{len(new)} sentences, "
                  f"{time.time() - started:.0f} s", flush=True)


def keep_everything(sentences: list[str]) -> list[list[float]]:
    """A tagger that finds no abandoned words."""
    return [[0.0] * len(s.split()) for s in sentences]


def run() -> None:
    fetch_all(GRAMMAR_T5)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    corrected = list(iter_interviews(CORRECTED))
    clean = [s.clean for i in corrected for s in i.sentences]
    spoken = [whole(i) for i in corrected]
    natives = [opening(i, 1000) for i in iter_interviews(NATIVES)]
    others = [opening(i, ANSWER_WORDS) for i in iter_interviews()]
    transcripts = [*natives, *spoken, *sum(meetings().values(), []), *filter(None, others)]

    tagger = Saved(TAGGER)
    tagger.add([s for t in transcripts for s in split_sentences(t)], DisfluencyTagger())
    fluent = [s for t in transcripts for s in fluent_sentences(t, tagger)]
    unchanged = [s for t in spoken for s in fluent_sentences(t, keep_everything)]
    for name, sentences in (
        ("bart", clean + fluent + unchanged),
        ("t5", clean + [s for t in natives for s in fluent_sentences(t, tagger)]),
    ):
        path, prefix = MODELS[name]
        Saved(name).add([s for s in sentences if len(split_words(s)) >= MIN_WORDS],
                        GrammarCorrector(path, prefix=prefix, batch_size=48))


@lru_cache(maxsize=None)
def _checker(model: str, tagger: str = TAGGER) -> GrammarChecker:
    return GrammarChecker(Saved(model), Saved(tagger) if tagger else keep_everything)


# ---------------------------------------------------------------------------
# Grammar
# ---------------------------------------------------------------------------
def _rate(job: tuple) -> tuple[float, int]:
    """Grammar mistakes per 100 words of one transcript, and its number of words."""
    *settings, transcript = job
    sentences = _checker(*settings).check(transcript)
    words = sum(s.words for s in sentences)
    return 100 * sum(m.kind in GRAMMAR for s in sentences for m in s.mistakes) / words, words


def _differences(job: tuple[str, str]) -> list[Mistake]:
    return find_mistakes(*job)


def with_interval(x: np.ndarray, y: np.ndarray, ranks: bool = False) -> dict:
    """Correlation (of ranks: Spearman's) with a 95% interval from resampling speakers."""
    def correlation(rows) -> float:
        return float(spearmanr(x[rows], y[rows])[0] if ranks else
                     np.corrcoef(x[rows], y[rows])[0, 1])

    picks = np.random.default_rng(0).integers(0, len(x), (1000, len(x)))
    low, high = np.percentile([correlation(p) for p in picks], [2.5, 97.5])
    return {"r": correlation(slice(None)), "ci95": [float(low), float(high)]}


def same_place(a: Mistake, b: Mistake) -> bool:
    return a.start <= b.end and b.start <= a.end


def same_correction(a: Mistake, b: Mistake) -> bool:
    return (a.start, a.end, a.better.lower()) == (b.start, b.end, b.better.lower())


class Annotated:
    """The interviews that were corrected by hand, sentence by sentence."""

    def __init__(self, pool: ProcessPoolExecutor) -> None:
        self.pool = pool
        self.people = list(iter_interviews(CORRECTED))
        rows = [(i, s) for i, person in enumerate(self.people) for s in person.sentences if s.clean]
        self.speaker = np.array([i for i, _ in rows])
        self.clean = [s.clean for _, s in rows]
        self.words = np.array([len(split_words(text)) for text in self.clean])
        self.marked = self.mistakes([s.corrected for _, s in rows])

    def mistakes(self, corrected: list[str]) -> list[list[Mistake]]:
        return list(self.pool.map(_differences, zip(self.clean, corrected), chunksize=100))

    def found_by(self, model: str) -> list[list[Mistake]]:
        answers = Saved(model).answers
        return self.mistakes([answers.get(text, text) for text in self.clean])

    def rates(
        self, mistakes: list[list[Mistake]], kinds: tuple[str, ...] = GRAMMAR, limit: float = np.inf
    ) -> np.ndarray:
        """Per 100 words of each speaker, within about the first `limit` words."""
        before = np.cumsum(self.words) - self.words
        before = before - before[np.searchsorted(self.speaker, self.speaker)]
        keep = before < limit
        counts = np.array([sum(m.kind in kinds for m in ms) for ms in mistakes])
        return 100 * (np.bincount(self.speaker[keep], counts[keep])
                      / np.bincount(self.speaker[keep], self.words[keep]))

    def compare(self, found: list[list[Mistake]], kinds: tuple[str, ...] = GRAMMAR) -> dict:
        result = {}
        for name, same in (("place", same_place), ("correction", same_correction)):
            right, caught = [], []
            for ours, theirs in zip(found, self.marked):
                right += [any(same(m, t) for t in theirs) for m in ours if m.kind in kinds]
                caught += [any(same(m, t) for m in ours) for t in theirs if t.kind in kinds]
            result[name] = {"precision": float(np.mean(right)), "recall": float(np.mean(caught))}
        ours, theirs = self.rates(found, kinds), self.rates(self.marked, kinds)
        return {**result, "found": float(ours.mean()), "marked": float(theirs.mean()),
                "speakers": with_interval(ours, theirs)}


def measure_grammar(pool: ProcessPoolExecutor) -> dict:
    data = Annotated(pool)
    levels = np.array([i.level for i in data.people])
    marked = data.rates(data.marked)
    found = {model: data.found_by(model) for model in MODELS}
    natives = [opening(i, 1000) for i in iter_interviews(NATIVES)]

    def rates(*settings: str, transcripts: list[str]) -> np.ndarray:
        return np.array([r for r, _ in pool.map(_rate, [(*settings, t) for t in transcripts])])

    spoken = [whole(i) for i in data.people]
    ways = {  # of preparing what was said
        "by_hand": data.rates(found[DEFAULT]),
        "tagger": rates(DEFAULT, TAGGER, transcripts=spoken),
        "nothing": rates(DEFAULT, "", transcripts=spoken),
    }
    amounts = []
    for limit in (50, 100, 200, 400):
        enough = np.bincount(data.speaker, data.words) >= limit
        amounts.append({
            "words": limit, "speakers": int(enough.sum()),
            "r": float(np.corrcoef(data.rates(found[DEFAULT], limit=limit)[enough],
                                   marked[enough])[0, 1]),
        })
    return {
        "speakers": len(data.people), "words": int(data.words.sum()), "natives": len(natives),
        "annotators": {"marked": float(marked.mean()),
                       "level": float(spearmanr(marked, levels)[0])},
        "models": {
            model: {**data.compare(mistakes),
                    "natives": float(rates(model, TAGGER, transcripts=natives).mean()),
                    "level": float(spearmanr(data.rates(mistakes), levels)[0])}
            for model, mistakes in found.items()
        },
        "kinds": {kind: data.compare(found[DEFAULT], (kind,)) for kind in KINDS},
        "preparation": {
            way: {"found": float(x.mean()), "speakers": with_interval(x, marked),
                  "level": float(spearmanr(x, levels)[0])} for way, x in ways.items()
        },
        "amounts": amounts,
    }


def measure_disfluency() -> dict:
    """Word by word, on the interviews that the tagger was not trained on."""
    tagger, marked, predicted = Saved(TAGGER), [], []
    for interview in iter_interviews(CORRECTED):
        for sentence in interview.sentences:
            # split_sentences() may cut a long sentence in two
            pieces = split_sentences(sentence.spoken)
            marks = mark_abandoned(" ".join(pieces), sentence.clean)
            if marks and all(p in tagger.answers for p in pieces):
                marked += marks
                predicted += [p >= 0.5 for answer in tagger(pieces) for p in answer]
    return {"words": len(marked), "abandoned": float(np.mean(marked)), **scores(marked, predicted)}


def measure_meetings(pool: ProcessPoolExecutor) -> dict:
    result = {}
    for name, transcripts in meetings().items():
        rates, words = zip(*pool.map(_rate, [(DEFAULT, TAGGER, t) for t in transcripts]))
        result[name] = {"clips": len(words), "words": sum(words),
                        "found": float(np.average(rates, weights=words))}
    return result


# ---------------------------------------------------------------------------
# All text measures against the examiners' level
# ---------------------------------------------------------------------------
def _text_features(transcript: str) -> dict[str, float]:
    """The features that need nothing but the transcript, as the FeatureExtractor computes them."""
    checker = _checker(DEFAULT)
    words = profile(transcript, tagger=checker.tagger)
    features = {
        **FeatureExtractor._gec_features(LocalGECClient(checker)._correct(transcript)),
        **FeatureExtractor._vocab_features(VocabResponse(
            ttr=words.ttr, cefr_distribution=words.cefr, academic_word_ratio=words.academic,
            rare_word_ratio=words.rare)),
        **SpeechFeatureExtractor().extract(transcript),
    }
    del features["total_word_count"]  # the same for everybody here
    return {k: v for k, v in features.items() if v is not None and not np.isnan(v)}


def measure_levels(pool: ProcessPoolExecutor) -> dict:
    people = [(i, opening(i, ANSWER_WORDS)) for i in iter_interviews()]
    people = [(i, text) for i, text in people if text]
    table = pd.DataFrame(pool.map(_text_features, [text for _, text in people], chunksize=20))
    levels = np.array([i.level for i, _ in people])
    said = np.array([len(split_words(whole(i))) for i, _ in people])

    def estimate(columns: list[str]) -> dict:
        """Level estimated from several features, for speakers left out of the fit."""
        model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13)))
        predicted = cross_val_predict(model, table[columns], levels, cv=10)
        return with_interval(predicted, levels, ranks=True)

    grammar = [c for c in table if c == "gec_error_density" or c.endswith("_error_ratio")]
    words = ["ttr", "cefr_b2_plus_ratio", "cefr_c1_plus_ratio", "academic_word_ratio",
             "rare_word_ratio"]
    return {
        "speakers": len(people), "levels": np.bincount(levels, minlength=10)[1:].tolist(),
        "features": {
            c: {**with_interval(table[c].to_numpy(), levels, ranks=True),
                "means": [float(table[c][levels == k].mean()) for k in (3, 5, 7, 9)]}
            for c in table
        },
        "estimates": {"grammar": estimate(grammar), "vocabulary": estimate(words),
                      "both": estimate(grammar + words), "all": estimate(list(table))},
        "amount_said": with_interval(said, levels, ranks=True),
    }


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------
def _with_strangers(topics: list, questions: list[str], answers: list[str]) -> dict:
    """Similarity of every question with its own answer, and with an answer on another topic."""
    model, rng = RelevanceModel(), np.random.default_rng(0)
    topics = np.array(topics)
    others = np.array([rng.choice(np.flatnonzero(topics != t)) for t in topics])
    a, b = model.embed(questions), model.embed(answers)
    return {
        "own": (a * b).sum(1), "other": (a * b[others]).sum(1),
        "keywords": np.array([
            [keyword_coverage(q, answers[i]), keyword_coverage(q, answers[j])]
            for i, (q, j) in enumerate(zip(questions, others))], dtype=float),
    }


def _separation(own: np.ndarray, other: np.ndarray) -> dict:
    labels = np.repeat([1, 0], [len(own), len(other)])
    right = np.r_[own, other] > MIDPOINT
    return {"pairs": len(own), "own": float(own.mean()), "other": float(other.mean()),
            "auc": float(roc_auc_score(labels, np.r_[own, other])),
            "right": float(np.mean(right == labels)),
            "false_alarms": float(np.mean(own <= MIDPOINT))}


def measure_relevance() -> dict:
    talks = [(k, t) for k, i in enumerate(iter_interviews()) for t in i.follow_ups
             if len(split_words(t.question)) >= 8 and k % 3 == 0]
    speech = _with_strangers(*zip(*[(t.topic, t.question, t.answer) for _, t in talks]))
    fitting = np.array([k % 2 == 0 for k, _ in talks])
    curve = LogisticRegression(C=1e6).fit(
        np.r_[speech["own"][fitting], speech["other"][fitting]].reshape(-1, 1),
        np.repeat([0, 1], fitting.sum()))
    steepness = -float(curve.coef_[0, 0])
    size = np.array([len(split_words(t.answer)) for _, t in talks])
    essays = pd.read_parquet(ESSAYS).sample(300, random_state=0)
    writing = _with_strangers(
        essays["group"].tolist(), essays["prompt"].tolist(), essays["essay"].tolist())
    known = ~np.isnan(speech["keywords"]).any(1)
    return {
        "curve": {"midpoint": float(curve.intercept_[0]) / steepness, "steepness": steepness},
        "speech": _separation(speech["own"][~fitting], speech["other"][~fitting]),
        "essays": _separation(writing["own"], writing["other"]),
        "by_length": [
            {"words": [low, high], **_separation(speech["own"][m], speech["other"][m])}
            for low, high in ((1, 20), (20, 50), (50, 100), (100, 1000))
            for m in [~fitting & (size >= low) & (size < high)]
        ],
        "keywords": _separation(*speech["keywords"][known].T)["auc"],
    }


def measure() -> dict:
    with ProcessPoolExecutor(4) as pool:
        return {
            "grammar": measure_grammar(pool), "disfluency": measure_disfluency(),
            "meetings": measure_meetings(pool), "levels": measure_levels(pool),
            "relevance": measure_relevance(),
        }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
_MODELS = {"bart": "**gec-bart-base** (default)", "t5": "gec-t5-small"}
_KINDS = {
    "agreement": "Agreement (*he like*)", "tense": "Tense (*yesterday I go*)",
    "morphology": "Word forms (*two book*)",
    "syntax": "Structure: articles, prepositions, missing or extra words, word order",
    WORD_CHOICE: "Word choice (not counted as grammar)",
}
_WAYS = {
    "by_hand": "Left out as marked by people",
    "tagger": "**Left out as found by the tagger** (default)",
    "nothing": "Still in the text",
}
_ESTIMATES = {
    "grammar": "Grammar", "vocabulary": "Vocabulary", "both": "Grammar and vocabulary",
    "all": "Everything that can be counted in the transcript",
}


def _interval(m: dict) -> str:
    return f"{m['r']:.2f} [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}]"


def markdown(m: dict) -> str:
    """LANGUAGE.md is generated from computed numbers; edit this function, not the file."""
    grammar, tagger, talk, levels, fit = (
        m[k] for k in ("grammar", "disfluency", "meetings", "levels", "relevance"))
    default = grammar["models"][DEFAULT]
    models = _table(
        ["", "Mistakes per 100 words", "Agreement per speaker", "Right", "Found",
         "Same correction: right", "found", "Native speakers", "Level"],
        [["Annotators", f"{grammar['annotators']['marked']:.1f}", *["—"] * 6,
          f"{grammar['annotators']['level']:.2f}"]] +
        [[_MODELS[name], f"{r['found']:.1f}", _interval(r["speakers"]),
          *(f"{r[way][part]:.0%}" for way in ("place", "correction")
            for part in ("precision", "recall")),
          f"{r['natives']:.1f}", f"{r['level']:.2f}"]
         for name, r in grammar["models"].items()])
    kinds = _table(
        ["Kind", "Annotators", "Model", "Agreement per speaker", "Right", "Found"],
        [[_KINDS[name], f"{r['marked']:.1f}", f"{r['found']:.1f}", _interval(r["speakers"]),
          f"{r['place']['precision']:.0%}", f"{r['place']['recall']:.0%}"]
         for name, r in grammar["kinds"].items()])
    amounts = _table(
        ["Words", *(str(a["words"]) for a in grammar["amounts"]), "all"],
        [["Agreement", *(f"{a['r']:.2f}" for a in grammar["amounts"]),
          f"{default['speakers']['r']:.2f}"]])
    ways = _table(
        ["Repeated and abandoned words", "Mistakes per 100 words", "Agreement per speaker",
         "Level"],
        [[_WAYS[name], f"{r['found']:.1f}", _interval(r["speakers"]), f"{r['level']:.2f}"]
         for name, r in grammar["preparation"].items()])
    ranked = sorted(levels["features"].items(), key=lambda item: -abs(item[1]["r"]))
    features = _table(
        ["Feature", "Correlation with the level", *(f"Level {k}" for k in (3, 5, 7, 9))],
        [[f"`{name}`", _interval(r), *(f"{v:.3g}" for v in r["means"])] for name, r in ranked])
    estimates = _table(
        ["Estimated from", "Correlation with the level"],
        [[_ESTIMATES[name], _interval(r)] for name, r in levels["estimates"].items()])
    relevance = _table(
        ["Answers", "Pairs", "Similarity: own question", "another question", "AUC",
         "Told apart", "False alarms"],
        [[name, str(r["pairs"]), f"{r['own']:.2f}", f"{r['other']:.2f}", f"{r['auc']:.3f}",
          f"{r['right']:.0%}", f"{r['false_alarms']:.0%}"]
         for name, r in (("**Spoken**", fit["speech"]),
                         *((f"Spoken, {r['words'][0]}-{r['words'][1] - 1} words", r)
                           for r in fit["by_length"]),
                         ("Essays (Writing Task 2)", fit["essays"]))])
    return f"""# Grammar, vocabulary and relevance results

Generated by `python -m evaluation.run_language_eval report`. Do not edit by hand.

> **These are not IELTS bands.** The numbers measure agreement with the annotators and examiners of
> the [NICT JLE corpus](https://alaginrc.nict.go.jp/nict_jle/index_E.html) (CC BY-SA 3.0): spoken
> English exams of Japanese learners, written down by people. Speakers of other first languages
> were not tested, and there are no recordings, so mistakes of speech recognition come on top.

## Counting grammar mistakes

{grammar["speakers"]} interviews ({grammar["words"]:,} words) in which annotators corrected the mistakes by hand.
Brackets are 95% intervals from resampling speakers.

{models}

- *Agreement per speaker* is the correlation between the mistakes per 100 words that the model and
  the annotators counted. It shows how well the count tells who makes more mistakes.
- *Right*: the annotators changed something at the same place. *Found*: the share of their
  corrections that the model found. The same correction word for word is rarer, since there are
  often several ways to correct a sentence.
- *Native speakers*: mistakes per 100 words that the model sees in the speech of {grammar["natives"]} native
  speakers who took the same exam. Nearly all of these are false alarms or spoken style.
- *Level*: rank correlation with the examiners' level (1-9). Better speakers make fewer mistakes, so
  it is negative.

gec-bart-base is the default because its count agrees better with the annotators. gec-t5-small is
more careful: more of its corrections are right, but it finds fewer.

## Kinds of mistakes

Per 100 words, for the default model:

{kinds}

## How much speech is needed?

Agreement between the model's count in the first words of a speaker and the annotators' count in the
whole interview:

{amounts}

## Repeated and abandoned words

Speakers start again in the middle of a sentence: "I go back to home go back home". Of the words in
these interviews, {tagger["abandoned"]:.0%} were repeated or abandoned like this. `speaking/language/disfluency.py`
finds them: {tagger["precision"]:.0%} of the words that it takes out were marked by the annotators, and it takes out
{tagger["recall"]:.0%} of those (F1 {tagger["f1"]:.2f}). It was trained on the other interviews of the corpus. What this does
to the count of mistakes:

{ways}

Taking these words out lifts agreement per speaker from
{grammar["preparation"]["nothing"]["speakers"]["r"]:.2f} to
{grammar["preparation"]["tagger"]["speakers"]["r"]:.2f}, nearly matching the
{grammar["preparation"]["by_hand"]["speakers"]["r"]:.2f} obtained when people mark them by hand.

## Recognised speech

Mistakes of speech recognition can look like mistakes of grammar. In {talk["true"]["clips"]} clips of fluent speakers in
meetings (AMI corpus, {talk["true"]["words"]:,} words), the model counts {talk["true"]["found"]:.1f} mistakes per 100 words in the true words and
{talk["recognised"]["found"]:.1f} in the recognised text. On these fluent speakers, speech recognition did not inflate the count;
learner recordings with more recognition errors were not tested.

## Against the examiners' level

The first {ANSWER_WORDS} words of {levels["speakers"]:,} learners, about as much as an answer of two minutes. Spearman's rank
correlation with the level from 1 to 9, and the mean of each feature at four levels:

{features}

Ridge regression on several features, always estimating speakers that were left out of the fit:

{estimates}

For comparison: the number of words that a learner said in the whole exam, which takes the same time
for everybody, has a correlation of {levels["amount_said"]["r"]:.2f}. Among the vocabulary measures, only variety (`ttr`,
{levels["features"]["ttr"]["r"]:.2f}) tracks the level moderately well; the word-list shares (`cefr_b2_plus_ratio`,
`cefr_c1_plus_ratio`, `academic_word_ratio`, `rare_word_ratio`) carry little signal here, and the
shares of mistake *kinds* say almost nothing on their own.

## Does the answer fit the question?

Answers of learners to questions of the examiner, each also paired with the answer of somebody else
about another topic. *AUC* is the chance that the right answer is more similar to the question than
the other one. *False alarms* are right answers that would be called off topic.

{relevance}

The limit (similarity {MIDPOINT}) was chosen on the answers of other learners. The essays did not play a
part in that. Counting the words of the question in the answer separates the spoken answers less well
(AUC {fit["keywords"]:.3f}).

## Not measured

Collocations: no list with a clear licence was found, so `collocations_per_100w` stays unknown.
"""


def report() -> None:
    metrics = measure()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "language_metrics.json").write_text(
        json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    (RESULTS_DIR / "LANGUAGE.md").write_text(markdown(metrics), encoding="utf-8")
    print(markdown(metrics))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "run":
        run()
    elif command == "report":
        report()
    else:
        sys.exit(__doc__)

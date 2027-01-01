"""
How close are the automatic pronunciation scores to the experts'? (speechocean762 test split)

    python -m evaluation.run_asr_eval transcribe   # first: the recognised text
    python -m evaluation.run_apa_eval              # about 7 min on a 2 GB laptop GPU

Writes results/speaking/{PRONUNCIATION.md,pronunciation_metrics.json}.
"""
from __future__ import annotations

import json

import numpy as np

from data_pipeline.speechocean762.download import RAW_DIR
from evaluation.run_asr_eval import ADULT_AGE, CACHE_DIR, RESULTS_DIR, load_clips
from evaluation.run_eval import _table
from speaking.pronunciation.dataset import Clip
from speaking.pronunciation.dataset import load_clips as load_scored
from speaking.pronunciation.features import OWN, UTTERANCE_FEATURES
from speaking.pronunciation.model import ASPECTS, CHECKPOINT, Prediction, PronunciationModel
from speaking.pronunciation.scorer import WEAK_WORD, PronunciationScorer

LEVELS = (*ASPECTS, "words", "phones")
NOISE_DB = (20, 10)  # speech-to-noise ratios: slight and loud background noise
# Mean of five runs with a public acoustic model: Gong et al., 2022, table 1
GOPT = {"total": 0.742, "accuracy": 0.714, "fluency": 0.753, "prosodic": 0.760,
        "words": 0.533, "phones": 0.612}


def pearson(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def _by_level(items: list) -> list[dict[str, np.ndarray]]:
    """Clips or predictions -> one dict of values per item, keyed by LEVELS."""
    return [
        {**{a: x.utterance[i:i + 1] for i, a in enumerate(ASPECTS)},
         "words": x.words, "phones": x.phones}
        for x in items
    ]


def compare(clips: list[Clip], predictions: list[Prediction]) -> dict[str, dict]:
    """Pearson correlation per level, with a 95% interval from resampling speakers."""
    speakers = np.unique([c.speaker for c in clips], return_inverse=True)[1]
    picks = np.random.default_rng(0).integers(0, speakers.max() + 1, (1000, speakers.max() + 1))
    expert, predicted = _by_level(clips), _by_level(predictions)
    result = {}
    for level in LEVELS:
        sums = np.zeros((speakers.max() + 1, 6))
        for s, e, p in zip(speakers, expert, predicted):
            x, y = e[level].astype(float), p[level].astype(float)
            sums[s] += [len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]

        def correlation(total: np.ndarray) -> np.ndarray:
            n, x, y, xx, yy, xy = np.moveaxis(total, -1, 0)
            return (n * xy - x * y) / np.sqrt((n * xx - x**2) * (n * yy - y**2))

        low, high = np.percentile(correlation(sums[picks].sum(1)), [2.5, 97.5])
        result[level] = {"pcc": float(correlation(sums.sum(0))), "ci95": [float(low), float(high)]}
    return result


def probability_only(clips: list[Clip]) -> list[Prediction]:
    """Baseline without training: how probable the expected phones were."""
    out = []
    for c in clips:
        phones = c.table.measures[:, OWN]
        words = np.array([phones[c.table.word == w].mean() for w in range(len(c.words))])
        out.append(Prediction(np.full(len(ASPECTS), phones.mean()), words, phones))
    return out


def _phone_scores(marked: str) -> list[int]:
    """One rater's phones: (AH) = 0, {AH} = 1, AH = 2, [AH] = an extra phone."""
    return [{"(": 0, "{": 1}.get(p[0], 2) for p in marked.split() if p[0] != "["]


def one_expert(speakers: set[str]) -> dict[str, float]:
    """Each rater against the mean of the other four, averaged over the five raters."""
    detail = json.loads((RAW_DIR / "scores-detail.json").read_text(encoding="utf-8"))
    rows: dict[str, list] = {level: [] for level in LEVELS}
    for key, clip in detail.items():
        if key[1:5] not in speakers:
            continue
        for a in ASPECTS:
            rows[a].append(clip[a])
        for w in clip["words"]:
            rows["words"].append(w["accuracy"])
            rows["phones"] += zip(*map(_phone_scores, w["phones"]))
    result = {}
    for level, values in rows.items():
        raters = np.array(values, dtype=float).T
        result[level] = float(np.mean([
            pearson(raters[i], np.delete(raters, i, axis=0).mean(0)) for i in range(len(raters))]))
    return result


def per_speaker(clips: list[Clip], predictions: list[Prediction]) -> dict[str, float]:
    """Correlation between speakers' means over all their sentences."""
    speakers = np.array([c.speaker for c in clips])
    expert, predicted = (np.stack([x.utterance for x in xs]) for xs in (clips, predictions))
    means = [np.stack([x[speakers == s].mean(0) for s in np.unique(speakers)])
             for x in (expert, predicted)]
    return {a: pearson(means[0][:, i], means[1][:, i]) for i, a in enumerate(ASPECTS)}


def by_expert_score(clips: list[Clip], predictions: list[Prediction]) -> list[dict]:
    expert = np.array([c.utterance[0] for c in clips])
    predicted = np.array([p.utterance[0] / 10 for p in predictions])
    rows = []
    for low, high in ((0, 4), (5, 6), (7, 7), (8, 8), (9, 10)):
        m = (expert >= low) & (expert <= high)
        rows.append({
            "expert_total": f"{low}-{high}" if low < high else str(low), "n": int(m.sum()),
            "expert_mean": float(expert[m].mean()), "model_mean": float(predicted[m].mean()),
        })
    return rows


def weak_words(clips: list[Clip], predictions: list[Prediction]) -> dict[str, float]:
    """Words that the model scores below WEAK_WORD: did the experts give them less than 7 of 10?"""
    flagged = np.concatenate([p.words for p in predictions]) < WEAK_WORD
    bad = np.concatenate([c.words for c in clips]) < 7
    adult = np.repeat([c.age >= ADULT_AGE for c in clips], [len(c.words) for c in clips])
    return {
        "flagged": float(flagged.mean()), "bad": float(bad.mean()),
        "correct": float(bad[flagged].mean()), "correct_adults": float(bad[flagged & adult].mean()),
        "found": float(flagged[bad].mean()),
    }


def _recognised(run: str) -> list[str]:
    """Transcripts by the default recogniser, in the order of load_clips()."""
    saved = json.loads((CACHE_DIR / f"{run}.json").read_text(encoding="utf-8"))
    return [c["hypothesis"] for c in saved["clips"]]


def free_speech(scorer: PronunciationScorer) -> dict:
    """False alarms: how many words of fluent speakers in free conversation look mispronounced?"""
    clips = load_clips("ami")
    results = [scorer.score(c["audio"], text) for c, text in zip(clips, _recognised("ami__small"))]
    words = [w.score for r in results for w in r.words if w.score is not None]
    return {
        "clips": len(clips), "speakers": len({c["speaker"] for c in clips}), "words": len(words),
        "flagged": float(np.mean(np.array(words) < WEAK_WORD)),
        "model_mean": float(np.mean([r.total for r in results])) / 10,
    }


def pipeline(scorer: PronunciationScorer) -> dict:
    """The whole chain on up to 25 s per speaker, against the experts' mean over those sentences."""
    clips = load_clips("read")
    texts = [". ".join(p["text"] for p in c["parts"]) for c in clips]
    scores: dict[str, list] = {"reference": [], "recognised": []}
    for clip, text, recognised in zip(clips, texts, _recognised("read__small")):
        logp = scorer.encode(clip["audio"])
        scores["reference"].append(scorer.score(clip["audio"], text, logp))
        scores["recognised"].append(scorer.score(clip["audio"], recognised, logp))

    rng, some = np.random.default_rng(0), range(0, len(clips), 4)
    loss = {}
    for snr_db in NOISE_DB:
        drops = []
        for i in some:
            audio = clips[i]["audio"]
            noise = rng.normal(0, audio.std() * 10 ** (-snr_db / 20), len(audio))
            noisy = scorer.score((audio + noise).astype(np.float32), texts[i])
            drops.append(scores["reference"][i].total - noisy.total)
        loss[str(snr_db)] = float(np.mean(drops))

    expert = {a: [np.mean([p[a] for p in c["parts"]]) for c in clips] for a in ASPECTS}
    return {
        "speakers": len(clips), "expert_mean": float(np.mean(expert["total"])),
        "noise": {"speakers": len(some), "points_lost": loss},
        **{name: {
            **{a: pearson(expert[a], [getattr(s, a) for s in results]) for a in ASPECTS},
            "model_mean": float(np.mean([s.total for s in results])) / 10,
            "unknown_words": float(np.mean([w.score is None for s in results for w in s.words])),
        } for name, results in scores.items()},
    }


def measure() -> dict:
    clips, model = load_scored("test"), PronunciationModel.load()
    scorer = PronunciationScorer(model=model)
    predictions = model.predict([c.table for c in clips])
    adults = np.array([c.age >= ADULT_AGE for c in clips])

    def part(mask: np.ndarray) -> dict:
        some, predicted = ([x for x, m in zip(xs, mask) if m] for xs in (clips, predictions))
        speakers = {c.speaker for c in some}
        return {
            "clips": len(some), "speakers": len(speakers),
            "spread": float(np.std([c.utterance[0] for c in some])),
            "model": {level: v["pcc"] for level, v in compare(some, predicted).items()},
            "one_expert": one_expert(speakers),
        }

    return {
        "clips": len(clips), "speakers": len({c.speaker for c in clips}),
        "model": compare(clips, predictions),
        "cross_validation": json.loads(CHECKPOINT.with_name("cross_validation.json").read_text()),
        "probability_only": {
            level: v["pcc"] for level, v in compare(clips, probability_only(clips)).items()},
        "gopt_published": GOPT,
        "one_expert": one_expert({c.speaker for c in clips}),
        "phone_mse": float(np.mean(np.concatenate(
            [(p.phones / 50 - c.phones) ** 2 for c, p in zip(clips, predictions)]))),
        "adults": part(adults), "children": part(~adults),
        "per_speaker": per_speaker(clips, predictions),
        "by_expert_score": by_expert_score(clips, predictions),
        "weak_words": weak_words(clips, predictions),
        "weights": {
            name: dict(zip(ASPECTS, map(float, row)))
            for name, row in zip(UTTERANCE_FEATURES, model.utterance[-1].coef_.T)
        },
        "pipeline": pipeline(scorer),
        "free_speech": free_speech(scorer),
    }


_NAMES = {"total": "Sentence: total", "accuracy": "Sentence: accuracy",
          "fluency": "Sentence: fluency", "prosodic": "Sentence: prosody",
          "words": "Word accuracy", "phones": "Phone accuracy"}
_ASPECTS = ("Total", "Accuracy", "Fluency", "Prosody")


def markdown(m: dict) -> str:
    """PRONUNCIATION.md is generated from computed numbers; edit this function, not the file."""
    levels = _table(
        ["Level", "This model", "One expert vs. the other four", "GOPT (published)",
         "Phone probability, no training", "This model, cross-validation"],
        [[_NAMES[k], f"**{v['pcc']:.3f}** [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]",
          *(f"{m[column][k]:.3f}" for column in
            ("one_expert", "gopt_published", "probability_only", "cross_validation"))]
         for k, v in m["model"].items()])
    groups = _table(
        ["Group", "Scored by", *_NAMES.values()],
        [[f"{name} ({g['clips']} sentences)", scorer, *(f"{g[key][k]:.3f}" for k in LEVELS)]
         for name, g in (("Adults", m["adults"]), ("Children", m["children"]))
         for scorer, key in (("This model", "model"), ("One expert", "one_expert"))])
    scores = _table(
        ["Experts' total", "Sentences", "Experts' mean", "Model's mean"],
        [[r["expert_total"], str(r["n"]), f"{r['expert_mean']:.1f}", f"{r['model_mean']:.1f}"]
         for r in m["by_expert_score"]])
    weights = _table(
        ["Measure", *_ASPECTS],
        [[name, *(f"{row[a]:+.2f}" for a in ASPECTS)] for name, row in m["weights"].items()])
    chain = m["pipeline"]
    audio = _table(
        ["Text given to the scorer", *_ASPECTS, "Mean total (0-10)"],
        [[name, *(f"{chain[key][a]:.3f}" for a in ASPECTS), f"{chain[key]['model_mean']:.1f}"]
         for name, key in (("The true text", "reference"), ("The recognised text", "recognised"))])
    weak, free = m["weak_words"], m["free_speech"]
    return f"""# Pronunciation scoring results

Generated by `python -m evaluation.run_apa_eval`. Do not edit by hand.

> **These are not IELTS bands.** The numbers measure agreement with five expert raters on
> sentences read aloud by Mandarin speakers ([speechocean762](https://www.openslr.org/101/),
> CC BY 4.0). Agreement on free speech and for speakers of other first languages was not measured.

## Agreement with the experts

Test split: {m["clips"]} sentences from {m["speakers"]} speakers who are not in the training data. Pearson
correlation with the experts; brackets are 95% intervals from resampling speakers.

{levels}

- *One expert vs. the other four* shows how well a single trained rater does at the same task.
- *GOPT* is a transformer evaluated on the same test split (Gong et al., 2022, table 1, mean of five
  runs with a public acoustic model).
- This model ignores the length of a sentence on purpose. Longer sentences got lower scores in this
  data, which says nothing about free speech. That costs some agreement on whole sentences here.
- Mean squared error for phones (0-2 scale): {m["phone_mse"]:.3f}; GOPT 0.085.
- Averaged over all the sentences of a speaker, the correlation is {m["per_speaker"]["total"]:.3f} for the total,
  {m["per_speaker"]["accuracy"]:.3f} for accuracy, {m["per_speaker"]["fluency"]:.3f} for fluency and {m["per_speaker"]["prosodic"]:.3f} for prosody.

## Adults and children

{groups}

Scores for children are much less reliable. Part of the reason is that the experts scored children
in a narrower range: the standard deviation of the total is {m["children"]["spread"]:.1f} points, against {m["adults"]["spread"]:.1f} for adults.

## Errors by score (total, 0-10)

{scores}

Very weak speech is scored too generously and the best speech a little too low, as with any model
trained to minimise the squared error.

## Mispronounced words

`speaking.assess` lists the words that score below {WEAK_WORD:.0f} of 100. That is {weak["flagged"]:.1%} of all words here, and {weak["correct"]:.0%}
of them ({weak["correct_adults"]:.0%} for adults) got less than 7 of 10 from the experts. Only {weak["bad"]:.1%} of all words got so little.
The list finds {weak["found"]:.0%} of the words that the experts marked down, so a word that is not on it may still
need work.

## Starting from audio only

Each of the {chain["speakers"]} speakers' sentences joined into one recording of up to 25 seconds and scored as a
whole. Correlation between the score of a recording and the experts' mean over its sentences:

{audio}

The experts' mean total is {chain["expert_mean"]:.1f}. The pronunciation dictionary did not know
{chain["recognised"]["unknown_words"]:.1%} of the recognised words; those are left out of the scores.

**Background noise lowers the scores.** With white noise added to the same recordings ({chain["noise"]["speakers"]}
speakers), the total falls by {chain["noise"]["points_lost"]["20"]:.0f} points of 100 when the noise is 20 dB below the speech, and by
{chain["noise"]["points_lost"]["10"]:.0f} points when it is 10 dB below.

## Free speech

No free speech with expert pronunciation scores was found under an open licence, so the scores were
only checked for false alarms. In {free["clips"]} clips of {free["speakers"]} fluent speakers in meetings (AMI corpus, recognised
text), {free["flagged"]:.1%} of {free["words"]:,} words scored below {WEAK_WORD:.0f} of 100. The mean total was {free["model_mean"]:.1f} of 10.

## What the sentence scores are made of

Weights of the linear regression, in points (0-10) per standard deviation. All measures point the
same way: higher is better. Their weights cannot be negative.

{weights}

## Not scored

Word stress and completeness: nearly every word and sentence in the data has the top score, so
there is nothing to learn from.
"""


def main() -> None:
    metrics = measure()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "pronunciation_metrics.json").write_text(
        json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    (RESULTS_DIR / "PRONUNCIATION.md").write_text(markdown(metrics), encoding="utf-8")
    print(json.dumps(metrics["model"], indent=1))


if __name__ == "__main__":
    main()

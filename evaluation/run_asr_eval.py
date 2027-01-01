"""
How well does speech recognition hear learners, and does it keep their hesitations?

    python -m evaluation.run_asr_eval transcribe   # about an hour on a laptop CPU
    python -m evaluation.run_asr_eval report       # results/speaking/{ASR.md,asr_metrics.json}

Finished transcripts are kept in reports/speaking/asr: delete them after changing speaking/asr.py.
"""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from data_pipeline.ami.sample import SAMPLE
from data_pipeline.fetch import fetch_all
from data_pipeline.speechocean762.load import UTTERANCE_SCORES, iter_clips
from evaluation.run_eval import _table
from evaluation.word_errors import align_words, error_rates
from speaking.asr import WhisperASR
from speaking.audio import SAMPLE_RATE, load_audio
from speaking.pretrained import WHISPER_BASE
from speaking.pronunciation.lexicon import HESITATIONS, split_words

CACHE_DIR = Path("reports/speaking/asr")
RESULTS_DIR = Path("results/speaking")
CLIP_SECONDS = 25.0
ADULT_AGE = 18

# Whisper sees this before every 30 s window, which makes it write hesitations down
VERBATIM_PROMPT = "Um, so, uh, I, I think, er, it's, it's, um, like, you know, uh, yeah."
RUNS = {  # name -> (dataset, recogniser options)
    "ami__small": ("ami", {}),
    "ami__small_verbatim": ("ami", {"prompt": VERBATIM_PROMPT}),
    "read__small": ("read", {}),
    "read__base": ("read", {"size": "base.en"}),
    "read__small_verbatim": ("read", {"prompt": VERBATIM_PROMPT}),
}


def _join(rows: Iterable[dict], gap_s: float) -> list[dict]:
    """Join the utterances of each speaker into clips of up to CLIP_SECONDS. Keeps `parts`."""
    gap = np.zeros(int(gap_s * SAMPLE_RATE), dtype=np.float32)
    done, current = [], {}
    for row in rows:
        clip = current.get(row["speaker"])
        length = len(row["audio"]) + len(gap)
        if clip is None or clip["samples"] + length > CLIP_SECONDS * SAMPLE_RATE:
            clip = current[row["speaker"]] = {
                **row, "audio": [], "text": [], "samples": 0, "parts": []}
            done.append(clip)
        clip["parts"].append({k: v for k, v in row.items() if k != "audio"})
        clip["audio"] += [row["audio"], gap]
        clip["text"].append(row["text"])
        clip["samples"] += length
    return [
        {**c, "audio": np.concatenate(c["audio"]), "text": " ".join(c["text"])} for c in done
    ]


def load_clips(dataset: str) -> list[dict]:
    if dataset == "read":
        keep = ("speaker", "age", "audio", "text", *UTTERANCE_SCORES)
        clips = _join(({k: r[k] for k in keep} for r in iter_clips("test")), gap_s=0.0)
        return list({c["speaker"]: c for c in reversed(clips)}.values())[::-1]  # first per speaker
    return _join(
        ({"speaker": r["speaker_id"], "text": r["text"], "audio": load_audio(r["audio"]["bytes"])}
         for r in pq.read_table(SAMPLE).to_pylist()),
        gap_s=0.3,
    )


def transcribe() -> None:
    fetch_all(WHISPER_BASE)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    clips: dict[str, list[dict]] = {}
    for name, (dataset, options) in RUNS.items():
        path = CACHE_DIR / f"{name}.json"
        if path.exists():
            print(f"{name}: already done", flush=True)
            continue
        if dataset not in clips:
            clips[dataset] = load_clips(dataset)
        recogniser, rows, started = WhisperASR(**options), [], time.time()
        for clip in clips[dataset]:
            hypothesis = recogniser.transcribe(clip["audio"])
            rows.append({
                **{k: v for k, v in clip.items() if k not in ("audio", "samples", "parts")},
                "seconds": len(clip["audio"]) / SAMPLE_RATE, "hypothesis": hypothesis})
        path.write_text(json.dumps({"clips": rows}), encoding="utf-8")
        print(f"{name}: {len(rows)} clips in {time.time() - started:.0f} s", flush=True)


def _words(text: str) -> list[str]:
    """Words, with spellings that sound the same made equal."""
    same = {"ok": "okay", "cause": "because", "gonna": "going to", "wanna": "want to",
            **dict.fromkeys(HESITATIONS, "um")}
    return " ".join(same.get(w, w) for w in split_words(text)).split()


def _bootstrap(clips: list[dict], n: int = 1000) -> list[float]:
    """95% interval of the word error rate, resampling speakers."""
    speakers: dict[str, np.ndarray] = {}
    for c in clips:
        errors = sum(r != h for r, h in c["pairs"])
        words = sum(r is not None for r, _ in c["pairs"])
        speakers[c["speaker"]] = speakers.get(c["speaker"], np.zeros(2)) + [errors, words]
    totals = np.array(list(speakers.values()))
    picks = np.random.default_rng(0).integers(0, len(totals), (n, len(totals)))
    sums = totals[picks].sum(1)
    return np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5]).round(4).tolist()


def _summary(clips: list[dict]) -> dict:
    rates = error_rates(p for c in clips for p in c["pairs"])
    return {k: round(v, 4) for k, v in rates.items()} | {"wer_ci95": _bootstrap(clips)}


def measure() -> dict:
    metrics: dict = {}
    for name, (dataset, _) in RUNS.items():
        run = json.loads((CACHE_DIR / f"{name}.json").read_text(encoding="utf-8"))
        clips = run["clips"]
        for c in clips:
            c["pairs"] = align_words(_words(c["text"]), _words(c["hypothesis"]))
        seconds = sum(c["seconds"] for c in clips)
        result = {"clips": len(clips), "speakers": len({c["speaker"] for c in clips}),
                  "audio_minutes": round(seconds / 60, 1), "all": _summary(clips)}
        pairs = [p for c in clips for p in c["pairs"]]
        result["hesitations_invented"] = sum(h == "um" and r != "um" for r, h in pairs)
        result["half_lost"] = sum(
            sum(h is None for _, h in c["pairs"]) > len(c["text"].split()) / 2 for c in clips)
        if dataset == "read":
            result["adults"] = _summary([c for c in clips if c["age"] >= ADULT_AGE])
            result["children"] = _summary([c for c in clips if c["age"] < ADULT_AGE])
        else:
            said = [(r, h) for r, h in pairs if r == "um"]
            result["hesitations"] = len(said)
            result["hesitations_kept"] = round(sum(h == "um" for _, h in said) / len(said), 3)
            repeated = [
                pair for c in clips for pair, before in zip(c["pairs"][1:], c["pairs"])
                if pair[0] and pair[0] == before[0] and pair[0] != "um"
            ]
            result["repeated_words"] = len(repeated)
            result["repeated_words_kept"] = round(
                sum(r == h for r, h in repeated) / len(repeated), 3)
            fluent = [{**c, "pairs": [p for p in c["pairs"] if "um" not in p]} for c in clips]
            result["without_hesitations"] = _summary(fluent)
        metrics[name] = result
    return metrics


_NAMES = {"small": "**small.en** (default)", "small_verbatim": "small.en + prompt",
          "base": "base.en"}


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _with_interval(summary: dict) -> str:
    low, high = summary["wer_ci95"]
    return f"{summary['wer']:.1%} [{low:.1%}, {high:.1%}]"


def markdown(m: dict) -> str:
    """ASR.md is generated only from computed numbers; edit this function, not the file."""
    def runs(dataset: str) -> list[tuple[str, dict]]:
        return [(_NAMES[name.partition("__")[2]], r) for name, r in m.items()
                if name.startswith(dataset)]

    free = _table(
        ["Setting", "Word error rate", "Without hesitations", "Left out", "Added", "Replaced",
         "Hesitations kept", "Hesitations added", "Repeated words kept", "Half lost"],
        [[name, _with_interval(r["all"]), _with_interval(r["without_hesitations"]),
          *(_percent(r["all"][k]) for k in ("deleted", "inserted", "substituted")),
          _percent(r["hesitations_kept"]), str(r["hesitations_invented"]),
          _percent(r["repeated_words_kept"]), str(r["half_lost"])]
         for name, r in runs("ami")])
    read = _table(
        ["Setting", "Word error rate", "Adults", "Children", "Hesitations added", "Half lost"],
        [[name, *(_with_interval(r[group]) for group in ("all", "adults", "children")),
          str(r["hesitations_invented"]), str(r["half_lost"])] for name, r in runs("read")])
    ami, learners = m["ami__small"], m["read__small"]
    prompted, learners_prompted = m["ami__small_verbatim"], m["read__small_verbatim"]
    return f"""# Speech recognition results

Generated by `python -m evaluation.run_asr_eval report`. Do not edit by hand.

Whisper (`speaking/asr.py`), int8 on CPU. Brackets are 95% intervals from resampling speakers.
"Half lost" counts the recordings in which more than half of the words are missing.

## Free speech

{ami["clips"]} clips ({ami["audio_minutes"]:.0f} minutes, {ami["speakers"]} speakers) of the AMI meeting corpus (CC BY 4.0), whose
transcripts include every "um" ({ami["hesitations"]}) and repeated word ({ami["repeated_words"]}).

{free}

Whisper leaves out nearly every hesitation, so its transcript makes a speaker look more fluent than
they were. The prompt, a line full of "um" and "uh" that Whisper sees first, raises the share of
hesitations kept from {ami["hesitations_kept"]:.0%} to {prompted["hesitations_kept"]:.0%}.

## Learners reading aloud

The first 25 seconds or less of each of the {learners["speakers"]} test speakers of speechocean762 ({learners["audio_minutes"]:.0f} minutes,
Mandarin speakers).

{read}

The reference is the sentence on the page, so a word that the learner misread counts as an error
of the recogniser.

**The prompt is not used by default.** With it, Whisper often stops after the first sentence of a
learner's recording: {learners_prompted["half_lost"]} of {learners["clips"]} recordings lose more than half of their words, against {learners["half_lost"]} without it.

## Invented endings

When the speech is over, Whisper sometimes adds a short sentence that nobody said, such as
"Thank you." `speaking/asr.py` drops a last sentence of up to five words if Whisper itself doubts
both its first word and that there is speech at all. The limits were chosen on the recordings above,
so the rule may work less well on others.

## Corrected grammar

Whisper sometimes corrects grammar. A learner read "Mark is going to see elephant" as it is written,
and the transcript says "see an elephant", although the recording has no such sound. How often this
happens when learners speak freely was not measured. A Grammar score based on these transcripts
could be too high.
"""


def report() -> None:
    metrics = measure()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "asr_metrics.json").write_text(
        json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    (RESULTS_DIR / "ASR.md").write_text(markdown(metrics), encoding="utf-8")
    for name, r in metrics.items():
        print(f"{name:22s} word error rate {r['all']['wer']:.1%}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "transcribe":
        transcribe()
    elif command == "report":
        report()
    else:
        sys.exit(__doc__)

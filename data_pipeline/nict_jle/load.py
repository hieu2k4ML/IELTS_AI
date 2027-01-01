"""Read the NICT JLE interviews: what the learner said, and the corrections made by hand."""
from __future__ import annotations

import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field

from data_pipeline.nict_jle.download import ARCHIVE

LEARNERS, CORRECTED, NATIVES = "LearnerOriginal", "LearnerErrortagged", "Native"
# Between a warm-up talk and the goodbyes: describe a picture, play a role, tell a story
TASKS = ("stage2", "stage3", "stage4")

_TAG = re.compile(r"<(/?)([^\s<>]+)([^<>]*)>")
_CORRECTION = re.compile(r'\bcrr="([^"]*)"')
_NOT_SPEECH = {"F", "nvs", "??"}  # hesitation sounds, coughs, words nobody could make out
_ABANDONED = {"R", "R?", "SC", "SC?"}  # repeated, or replaced by the speaker
_HIDDEN_NAME = re.compile(r'<H pn="(\w*)[^"]*">[^<>]*</H>')  # XXX01, XXX02...
_NAMES = {"school": "Meiji", "company": "Toyota"}  # anything else is a person
_BREAK = "\n"
_SENTENCE_END = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bMrs)([.?!]+)(?=\s|$)")


@dataclass(frozen=True)
class Sentence:
    spoken: str  # every word that was said, hesitation sounds left out
    clean: str  # also without repeated and abandoned words
    corrected: str  # `clean` with the annotators' corrections; the same text if there are none


@dataclass(frozen=True)
class FollowUp:
    """The talk after a task: "How often do you eat out?" after a picture of a restaurant."""

    topic: str
    question: str  # everything the examiner said
    answer: str


@dataclass
class Interview:
    name: str
    level: int | None  # 1 (lowest) to 9; None for native speakers
    sentences: list[Sentence] = field(default_factory=list)  # of the learner, during TASKS
    follow_ups: list[FollowUp] = field(default_factory=list)


def _tidy(text: str) -> str:
    """Remove what is left around the words that were taken out."""
    text = re.sub(r"\b([A-HJ-Z]) (?=[A-HJ-Z]\b)", r"\1", text)  # "O K", "T V"
    text = re.sub(r"\s+([,.?!]|'(?:s|m|re|ve|ll|d|t)\b)", r"\1", " ".join(text.split()))
    text = re.sub(r"([,.?!])(?:\s*,)+", r"\1", text)
    text = re.sub(r"^[\s,.?!]+", "", text)
    return text[:1].upper() + text[1:]


def read_turn(markup: str) -> list[Sentence]:
    """What one person said before the other one spoke."""
    spoken, clean, corrected = [], [], []
    open_tags: list[tuple[str, bool]] = []  # (name, has a correction)
    markup = _HIDDEN_NAME.sub(lambda m: _NAMES.get(m.group(1), "Ken"), markup)
    position = 0
    for tag in [*_TAG.finditer(markup), None]:
        text = markup[position:tag.start() if tag else len(markup)]
        names = {name for name, _ in open_tags}
        in_correction = any(fixed for _, fixed in open_tags)
        if text and not names & _NOT_SPEECH:
            abandoned = bool(names & _ABANDONED)
            if not abandoned and not in_correction:  # only there do all versions agree
                text = _SENTENCE_END.sub(rf"\1{_BREAK}", text)
            spoken.append(text)
            if not abandoned:
                clean.append(text)
                if not in_correction:
                    corrected.append(text)
        if tag is None:
            break
        position = tag.end()
        closing, name, attributes = tag.groups()
        if not closing:
            correction = _CORRECTION.search(attributes)
            fixed = correction is not None and not names & (_NOT_SPEECH | _ABANDONED)
            if fixed and not in_correction:  # the outermost one includes those inside it
                corrected.append(correction.group(1))
            open_tags.append((name, fixed))
        else:  # some marks overlap instead of nesting: close the latest one with this name
            for i in range(len(open_tags) - 1, -1, -1):
                if open_tags[i][0] == name:
                    del open_tags[i]
                    break
    versions = ("".join(s).split(_BREAK) for s in (spoken, clean, corrected))
    sentences = [Sentence(*map(_tidy, parts)) for parts in zip(*versions)]
    return [s for s in sentences if s.spoken or s.corrected]


def _section(tag: str, text: str) -> str:
    found = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return found.group(1) if found else ""


def _speech(speaker: str, text: str) -> list[Sentence]:
    turns = re.findall(rf"<{speaker}>(.*?)</{speaker}>", text, re.S)
    return [sentence for turn in turns for sentence in read_turn(turn)]


def read_interview(name: str, text: str) -> Interview:
    level = re.search(r"<SST_level>(\d)</SST_level>", text)
    interview = Interview(name, int(level.group(1)) if level else None)
    for task in TASKS:
        section = _section(task, text)
        interview.sentences += _speech("B", section)
        topic = _section(f"SST_task{task[-1]}", text).split("_")[0]  # "shopping_advanced"
        follow_up = _section("followup", section)
        question, answer = (
            " ".join(s.clean for s in _speech(who, follow_up) if s.clean) for who in "AB")
        if question and answer:
            interview.follow_ups.append(FollowUp(topic, question, answer))
    return interview


def iter_interviews(part: str = LEARNERS) -> Iterator[Interview]:
    if not ARCHIVE.exists():
        raise FileNotFoundError(
            f"{ARCHIVE} is missing. Run: python -m data_pipeline.nict_jle.download")
    with zipfile.ZipFile(ARCHIVE) as archive:
        for path in sorted(archive.namelist()):
            folder, _, name = path.rpartition("/")
            if not folder.endswith(part) or not name.endswith(".txt"):
                continue
            data = archive.read(path)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:  # four files are in Japanese Windows encoding
                text = data.decode("cp932")
            yield read_interview(name.removesuffix(".txt"), text)

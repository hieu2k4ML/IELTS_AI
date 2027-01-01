"""
English words -> ARPAbet phones, without stress marks.

CMUdict only lists American pronunciations. IELTS accepts any accent, so British forms are added
by rule ("for" F AO, "after" AA F T AH, "new" N Y UW); the aligner keeps whichever form is
closest to what was said.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from speaking.pretrained import CMUDICT_PATH

Phones = tuple[str, ...]
HESITATIONS = frozenset({"um", "uh", "uhm", "er", "erm", "hmm", "mm"})

_VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
_VOICELESS = frozenset({"P", "T", "K", "F", "TH"})
_SIBILANTS = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})
# Vowel + R at the end of a syllable, in accents that do not pronounce that R
_BEFORE_SILENT_R = {"IY": ("IH", "AH"), "IH": ("IH", "AH"), "UH": ("UH", "AH"), "UW": ("UH", "AH")}


def strip_stress(phone: str) -> str:
    return phone.rstrip("012")


def split_words(text: str) -> list[str]:
    """Lowercase words; hyphenated words are split, apostrophes inside a word are kept."""
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace("’", "'"))


def _british(phones: Phones, broad_a: bool, silent_r: bool) -> Phones:
    """`phones` still has stress marks (ER0 and ER1 behave differently)."""
    out: list[str] = []
    for i, marked in enumerate(phones):
        phone = strip_stress(marked)
        after = [strip_stress(p) for p in phones[i + 1:i + 3]] + ["", ""]
        before_vowel = after[0] in _VOWELS
        if phone == "R" and out and out[-1] in _VOWELS and not before_vowel and silent_r:
            out[-1:] = _BEFORE_SILENT_R.get(out[-1], (out[-1],))
        elif marked == "ER0" and silent_r:
            out += ["AH", "R"] if before_vowel else ["AH"]
        elif phone == "AA" and after[0] != "R":
            out.append("AO")  # not, stop
        elif phone == "AE" and broad_a and (
            after[0] in {"F", "S", "TH"} or (after[0] == "N" and after[1] in {"T", "S", "CH", "D"})
        ):
            out.append("AA")  # after, ask, dance
        elif phone == "UW" and out and out[-1] in {"T", "D", "N"}:
            out += ["Y", "UW"]  # new, tune
        else:
            out.append(phone)
    return tuple(out)


def accent_variants(phones: Phones) -> list[Phones]:
    """American form first, then the British forms that differ from it."""
    forms = [tuple(strip_stress(p) for p in phones)] + [
        _british(phones, broad_a, silent_r)
        for silent_r in (True, False) for broad_a in (True, False)
    ]
    return list(dict.fromkeys(forms))


class Lexicon:
    def __init__(self, path: Path = CMUDICT_PATH) -> None:
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m speaking.pretrained")
        self._entries: dict[str, list[Phones]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            head, _, phones = line.partition("#")[0].strip().partition(" ")
            if head:
                word = re.sub(r"\(\d+\)$", "", head)
                self._entries.setdefault(word, []).append(tuple(phones.split()))

    def lookup(self, word: str) -> list[Phones]:
        """Every accepted pronunciation of a lowercase word. Empty if the word is unknown."""
        entries = self._entries.get(word, [])
        if not entries and word.endswith("'s"):
            entries = [(*p, *_plural_ending(p[-1])) for p in self._entries.get(word[:-2], [])]
        return list(dict.fromkeys(form for p in entries for form in accent_variants(p)))


def _plural_ending(last: str) -> Phones:
    if last in _SIBILANTS:
        return ("IH0", "Z")
    return ("S",) if last in _VOICELESS else ("Z",)


@lru_cache(maxsize=1)
def default_lexicon() -> Lexicon:
    return Lexicon()

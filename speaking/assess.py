"""
Transcribe a recording, then look at its pronunciation, grammar and vocabulary. Everything runs on
this machine. With a question, also tell whether the answer fits it.

    python -m speaking.assess answer.m4a
    python -m speaking.assess answer.m4a "Describe a place you enjoy visiting."
"""
from __future__ import annotations

import sys

from speaking.asr import WhisperASR
from speaking.audio import load_audio, measure_timing
from speaking.language.grammar import WORD_CHOICE, CheckedSentence, GrammarChecker
from speaking.language.relevance import RelevanceModel, off_topic_probability
from speaking.language.text import split_sentences
from speaking.language.vocabulary import VocabularyProfile, profile
from speaking.pronunciation.lexicon import HESITATIONS
from speaking.pronunciation.scorer import WEAK_WORD, PronunciationScore, PronunciationScorer


def print_pronunciation(score: PronunciationScore) -> None:
    print(f"Pronunciation (0-100, not an IELTS band): total {score.total:.0f}, "
          f"accuracy {score.accuracy:.0f}, fluency {score.fluency:.0f}, "
          f"intonation {score.prosodic:.0f}")
    weak = [w for w in score.words if w.score is not None and w.score < WEAK_WORD]
    print(f"Words to practise (below {WEAK_WORD:.0f}):", "" if weak else "none")
    for w in sorted(weak, key=lambda w: w.score)[:10]:
        phones = " ".join(f"{phone}:{value:.0f}" for phone, value in w.phones)
        print(f"  {w.start:6.1f} s  {w.word:15s} {w.score:3.0f}   {phones}")
    unknown = [w.word for w in score.words if w.score is None and w.word not in HESITATIONS]
    if unknown:
        print("Not in the pronunciation dictionary, not scored:", ", ".join(unknown))


def marked(sentence: CheckedSentence) -> str:
    """ "She like tea." -> "She [like -> likes] tea." """
    text = sentence.said
    for m in reversed(sentence.mistakes):
        before, after = text[:m.start], text[m.end:]
        if m.start == m.end:  # a word is missing here
            before = before.rstrip() + " "
            after = " " + after if after[:1].isalnum() else after
        text = f"{before}[{text[m.start:m.end] or '+'} -> {m.better or 'nothing'}]{after}"
    return text.strip()


def print_grammar(sentences: list[CheckedSentence]) -> None:
    words = sum(s.words for s in sentences)
    if not words:
        print("Grammar: no words to check.")
        return
    mistakes = sum(m.kind != WORD_CHOICE for s in sentences for m in s.mistakes)
    print(f"Grammar: {mistakes} mistakes in {words} words ({100 * mistakes / words:.1f} per 100). "
          "Suggestions, not all of them right:")
    for sentence in sentences:
        if sentence.mistakes:
            print("  -", marked(sentence))


def print_vocabulary(words: VocabularyProfile) -> None:
    if words.cefr:
        shares = ", ".join(f"{level} {share:.0%}" for level, share in words.cefr.items() if share)
        print(f"Vocabulary, by CEFR level: {shares}")
    if words.advanced:
        print("Words at B2 or above:", ", ".join(
            f"{word} ({level})" for word, level in sorted(words.advanced.items())))


def main(path: str, question: str | None = None) -> None:
    audio = load_audio(path)
    timing = measure_timing(audio)
    transcript = WhisperASR().transcribe(audio)
    if not transcript:
        sys.exit("No speech was recognised.")
    pauses = [end - start for start, end in timing.pause_segments]
    print(f"Transcript: {transcript}\n")
    print(f"Speaking time: {timing.total_duration_s:.0f} s, "
          f"{len(transcript.split()) / timing.total_duration_s * 60:.0f} words per minute, "
          f"{len(pauses)} pauses (longest {max(pauses, default=0):.1f} s)")
    try:
        print_pronunciation(PronunciationScorer().score(audio, transcript))
    except ValueError as exc:
        print(f"Pronunciation: not scored ({exc})")

    sentences = GrammarChecker().check(transcript)
    said = sum(len(s.split()) for s in split_sentences(transcript))
    used = sum(len(s.said.split()) for s in sentences)
    print(f"\nRepeated or taken back: {said - used} of {said} words")
    print_grammar(sentences)
    print_vocabulary(profile(transcript))
    if question:
        off_topic = off_topic_probability(RelevanceModel().similarity(question, transcript))
        print(f"Fits the question: {'yes' if off_topic < 0.5 else 'probably not'}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])

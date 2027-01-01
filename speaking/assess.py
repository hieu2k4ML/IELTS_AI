"""
Transcribe a recording and score its pronunciation. Everything runs on this machine.

    python -m speaking.assess answer.m4a
"""
from __future__ import annotations

import sys

from speaking.asr import WhisperASR
from speaking.audio import load_audio, measure_timing
from speaking.pronunciation.lexicon import HESITATIONS
from speaking.pronunciation.scorer import WEAK_WORD, PronunciationScorer


def main(path: str) -> None:
    audio = load_audio(path)
    timing = measure_timing(audio)
    transcript = WhisperASR().transcribe(audio)
    if not transcript:
        sys.exit("No speech was recognised.")
    score = PronunciationScorer().score(audio, transcript)

    pauses = [end - start for start, end in timing.pause_segments]
    print(f"Transcript: {transcript}\n")
    print(f"Speaking time: {timing.total_duration_s:.0f} s, "
          f"{len(transcript.split()) / timing.total_duration_s * 60:.0f} words per minute, "
          f"{len(pauses)} pauses (longest {max(pauses, default=0):.1f} s)")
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


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])

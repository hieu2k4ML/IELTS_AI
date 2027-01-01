"""Speech recognition on this machine (Whisper small.en through faster-whisper, int8 on CPU)."""
from __future__ import annotations

import numpy as np

from speaking.pretrained import whisper_dir

_AS_WORDS = frozenset("0123456789%$£€&°")


def _is_invented(segment) -> bool:
    """
    When the speech is over, Whisper may add a short sentence that nobody said, often "Thank you."
    It then finds the first word very improbable, and suspects that there is no speech at all.
    """
    return (
        len(segment.words) <= 5
        and segment.words[0].probability < 0.1
        and segment.no_speech_prob > 0.3
    )


class WhisperASR:
    """
    Known limits for language assessment: Whisper leaves out nearly all hesitations ("um", "uh")
    and sometimes corrects the speaker's grammar. A `prompt` full of hesitations makes it write
    them down, but it then loses half of some recordings. See results/speaking/ASR.md.
    """

    def __init__(
        self, size: str = "small.en", device: str = "cpu", compute_type: str = "int8",
        beam_size: int = 5, prompt: str | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        path = whisper_dir(size)
        if not (path / "model.bin").exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m speaking.pretrained")
        self.beam_size = beam_size
        self.prompt = prompt
        self.model = WhisperModel(str(path), device=device, compute_type=compute_type)
        # Make Whisper spell numbers out: digits have no entry in the pronunciation dictionary
        tokenizer = self.model.hf_tokenizer
        end_of_text = tokenizer.token_to_id("<|endoftext|>")
        self._suppress = [-1] + [
            i for i in range(end_of_text) if _AS_WORDS & set(tokenizer.decode([i]))
        ]

    def transcribe(self, audio: np.ndarray) -> str:
        """What was said. `audio` is 16 kHz mono float32 (see speaking.audio.load_audio)."""
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=self.beam_size, word_timestamps=True,
            vad_filter=True, condition_on_previous_text=False, suppress_tokens=self._suppress,
            hotwords=self.prompt,
        )
        segments = [s for s in segments if s.words]
        while segments and _is_invented(segments[-1]):
            segments.pop()
        return "".join(w.word for s in segments for w in s.words).strip()

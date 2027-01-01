"""The recogniser's settings and output, with a stand-in for Whisper itself."""
from types import SimpleNamespace

import faster_whisper
import numpy as np
import pytest

from speaking import asr

AUDIO = np.zeros(16_000, np.float32)
TOKENS = ["Hello", " two", "2", " 19", "%", "$", " world", "<|endoftext|>", "<|0.00|>"]


class _Whisper:
    hf_tokenizer = SimpleNamespace(
        token_to_id=TOKENS.index, decode=lambda ids: "".join(TOKENS[i] for i in ids))

    def __init__(self, path, **options):
        self.options = options

    def transcribe(self, audio, **options):
        self.options |= options
        return iter(self.segments), None


def _segment(no_speech_prob, *words):
    return SimpleNamespace(no_speech_prob=no_speech_prob, words=[
        SimpleNamespace(word=word, probability=probability) for word, probability in words])


SPEECH = [
    _segment(0.1, (" Two", 0.9), (" cats,", 0.8)),
    _segment(0.1),
    _segment(0.5, (" yes.", 0.7)),
]
THANKS = _segment(0.5, (" Thank", 0.02), (" you.", 0.98))


@pytest.fixture
def recogniser(tmp_path, monkeypatch):
    (tmp_path / "model.bin").touch()
    monkeypatch.setattr(asr, "whisper_dir", lambda size: tmp_path)
    monkeypatch.setattr(faster_whisper, "WhisperModel", _Whisper)
    monkeypatch.setattr(_Whisper, "segments", SPEECH, raising=False)
    return asr.WhisperASR(prompt="Um,")


def test_words_are_joined_as_whisper_wrote_them(recogniser, monkeypatch):
    clock = _segment(0.1, (" Ten", 0.9), (" o", 0.9), ("'clock.", 0.9))
    monkeypatch.setattr(_Whisper, "segments", [*SPEECH, clock])
    assert recogniser.transcribe(AUDIO) == "Two cats, yes. Ten o'clock."


def test_an_invented_ending_is_dropped(recogniser, monkeypatch):
    monkeypatch.setattr(_Whisper, "segments", [*SPEECH, THANKS, THANKS])
    assert recogniser.transcribe(AUDIO) == "Two cats, yes."


@pytest.mark.parametrize("ending", [
    _segment(0.5, (" Thank", 0.9), (" you.", 0.98)),  # a clear first word
    _segment(0.1, (" Thank", 0.05), (" you.", 0.98)),  # certainly speech
    _segment(0.5, (" Three,", 0.01), *[(" two,", 0.9)] * 4, (" you.", 0.9)),  # a long sentence
])
def test_a_real_ending_is_kept(recogniser, monkeypatch, ending):
    monkeypatch.setattr(_Whisper, "segments", [*SPEECH, ending])
    assert recogniser.transcribe(AUDIO).endswith("you.")


def test_silence_gives_an_empty_transcript(recogniser, monkeypatch):
    monkeypatch.setattr(_Whisper, "segments", [THANKS])
    assert recogniser.transcribe(AUDIO) == ""


def test_digits_are_never_written(recogniser):
    recogniser.transcribe(AUDIO)
    suppressed = recogniser.model.options["suppress_tokens"]
    # "-1" keeps Whisper's own list; timestamps contain digits but must stay usable
    assert suppressed == [-1, TOKENS.index("2"), TOKENS.index(" 19"), TOKENS.index("%"), TOKENS.index("$")]
    assert recogniser.model.options["hotwords"] == "Um,"


def test_missing_weights_say_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setattr(asr, "whisper_dir", lambda size: tmp_path / "nothing")
    with pytest.raises(FileNotFoundError, match="speaking.pretrained"):
        asr.WhisperASR()

import wave

import numpy as np
import pytest

from speaking.audio import SAMPLE_RATE, load_audio, measure_timing


def _write_wav(path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as f:
        f.setnchannels(samples.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((samples * 32767).astype("<i2").tobytes())


def _voice(seconds: float) -> np.ndarray:
    """A buzz at 120 Hz through three vowel resonances, in four syllables per second."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    out = np.zeros_like(t)
    for k in range(1, 60):
        f = 120 * k
        gain = sum(a / (1 + ((f - c) / w) ** 2) for c, w, a in ((600, 90, 1), (1200, 110, .6), (2500, 160, .3)))
        out += gain * np.sin(2 * np.pi * f * t * (1 + 0.01 * np.sin(2 * np.pi * 3 * t)))
    return (0.3 * out / abs(out).max() * (0.55 - 0.45 * np.cos(2 * np.pi * 4 * t))).astype(np.float32)


def test_any_format_becomes_16khz_mono(tmp_path):
    t = np.arange(44_100) / 44_100
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    _write_wav(tmp_path / "stereo.wav", np.stack([tone, tone], axis=1), 44_100)
    from_path = load_audio(tmp_path / "stereo.wav")
    from_bytes = load_audio((tmp_path / "stereo.wav").read_bytes())
    assert from_path.dtype == np.float32 and len(from_path) == pytest.approx(16_000, abs=50)
    assert np.array_equal(from_path, from_bytes)
    spectrum = abs(np.fft.rfft(from_path[:16_000]))
    assert spectrum.argmax() == pytest.approx(440, abs=2)
    assert abs(from_path).max() == pytest.approx(0.5, abs=0.05)


def test_file_without_sound_is_an_error(tmp_path):
    _write_wav(tmp_path / "empty.wav", np.zeros((0, 1)), 16_000)
    with pytest.raises(Exception):
        load_audio(tmp_path / "empty.wav")
    with pytest.raises(Exception):
        load_audio(b"not audio")


def test_pauses_are_found():
    silence = np.zeros(SAMPLE_RATE, np.float32)
    audio = np.concatenate([silence, _voice(2.0), silence, _voice(1.5), silence])
    timing = measure_timing(audio)
    (start, end), = timing.pause_segments
    assert (start, end) == pytest.approx((3.0, 4.0), abs=0.2)
    # The silence before and after the speech is not counted
    assert timing.total_duration_s == pytest.approx(4.5, abs=0.3)
    assert timing.speech_duration_s == pytest.approx(3.5, abs=0.3)


def test_silence_has_no_speech():
    timing = measure_timing(np.zeros(3 * SAMPLE_RATE, np.float32))
    assert (timing.total_duration_s, timing.speech_duration_s, timing.pause_segments) == (0, 0, [])

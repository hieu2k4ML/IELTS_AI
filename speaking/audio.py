"""Decode audio and measure pauses."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from data.schemas.speaking_sample import AudioTimingMetadata

SAMPLE_RATE = 16_000
MIN_PAUSE_S = 0.3


def load_audio(source: str | Path | bytes) -> np.ndarray:
    """Any common audio or video format -> 16 kHz mono float32."""
    import av  # faster_whisper.decode_audio does not work with PyAV 19

    file = io.BytesIO(source) if isinstance(source, bytes) else str(source)
    resampler = av.AudioResampler(format="fltp", rate=SAMPLE_RATE)
    with av.open(file) as container:
        if not container.streams.audio:
            raise ValueError("The file has no audio.")
        frames = [out for frame in container.decode(audio=0) for out in resampler.resample(frame)]
    frames += resampler.resample(None)  # what is left in the resampler
    if not frames:
        raise ValueError("The file has no audio.")
    return np.concatenate([frame.to_ndarray().mean(0) for frame in frames])  # mean of the channels


def speech_segments(audio: np.ndarray) -> list[tuple[float, float]]:
    """(start, end) in seconds of each stretch of speech between pauses (Silero VAD)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(min_silence_duration_ms=int(MIN_PAUSE_S * 1000), speech_pad_ms=0)
    return [
        (s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE)
        for s in get_speech_timestamps(audio, options)
    ]


def split_at_pauses(
    segments: list[tuple[float, float]], duration_s: float, max_s: float
) -> list[tuple[float, float]]:
    """
    Cut a recording into windows of up to `max_s`, always at the longest pause, so that the
    shorter pauses stay inside the windows. Only speech without any pause gives longer windows.
    """
    def cut(part: list[tuple[float, float]], start: float, end: float) -> list[tuple[float, float]]:
        if part[-1][1] - part[0][0] <= max_s or len(part) == 1:
            return [(start, end)]
        pauses = [b[0] - a[1] for a, b in zip(part, part[1:])]
        i = pauses.index(max(pauses))
        middle = (part[i][1] + part[i + 1][0]) / 2
        return cut(part[:i + 1], start, middle) + cut(part[i + 1:], middle, end)

    return cut(segments, 0.0, duration_s) if segments else []


def measure_timing(audio: np.ndarray) -> AudioTimingMetadata:
    """Speaking time and pauses. Silence before the first and after the last word is ignored."""
    segments = speech_segments(audio)
    pauses = [(a_end, b_start) for (_, a_end), (b_start, _) in zip(segments, segments[1:])]
    return AudioTimingMetadata(
        total_duration_s=segments[-1][1] - segments[0][0] if segments else 0.0,
        speech_duration_s=sum(end - start for start, end in segments),
        pause_segments=pauses,
    )

"""Read speechocean762 clips: audio, reference text and expert scores."""
from __future__ import annotations

import io
import wave
from collections.abc import Iterator

import numpy as np
import pyarrow.parquet as pq

from data_pipeline.speechocean762.download import RAW_DIR

UTTERANCE_SCORES = ("total", "accuracy", "fluency", "prosodic")  # 0-10


def _decode(wav: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16_000, 1, 2)
        return np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768


def iter_clips(split: str) -> Iterator[dict]:
    """Rows of the "train" or "test" split, with `audio` decoded to 16 kHz float32."""
    path = RAW_DIR / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m data_pipeline.speechocean762.download")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100):
        for row in batch.to_pylist():
            yield {**row, "audio": _decode(row["audio"]["bytes"])}

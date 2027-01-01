"""
Download speechocean762 (pronunciation scores by five experts) at pinned revisions.

    python -m data_pipeline.speechocean762.download

5,000 English sentences read aloud by 250 Mandarin speakers, about half of them children.
CC BY 4.0 (https://www.openslr.org/101). Cite: Zhang et al., Interspeech 2021, arXiv:2104.01378.
"""
from __future__ import annotations

from pathlib import Path

from data_pipeline.fetch import fetch_all

RAW_DIR = Path("data/raw/speechocean762")
_HF = (
    "https://huggingface.co/datasets/mispeech/speechocean762/resolve/"
    "06385584fad212b26134c656fdd3ccf9f093f33e/data"
)
_GITHUB = (
    "https://raw.githubusercontent.com/jimbozhang/speechocean762/"
    "613968e3b0b789fc33936fb5eba1973176ba7d11/resource"
)

FILES: dict[Path, tuple[str, str]] = {
    RAW_DIR / "train.parquet": (
        f"{_HF}/train-00000-of-00001.parquet",
        "b06fe00f49d2c02c7239677714c68502706e914e029bc01d8e8c6c52416326a7",
    ),
    RAW_DIR / "test.parquet": (
        f"{_HF}/test-00000-of-00001.parquet",
        "c951056c8bbc52f776b571c0d02f46b6753f49774a8526f130fcf89400736e98",
    ),
    # The individual score of each rater, used to measure how well people agree
    RAW_DIR / "scores-detail.json": (
        f"{_GITHUB}/scores-detail.json",
        "8a90ff40558fe8032d9bfa919429dcae267c0ec3fbdedf1dca30c0515ea989e1",
    ),
}

if __name__ == "__main__":
    fetch_all(FILES)

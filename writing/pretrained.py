"""
Download the shipped Writing Task 2 weights (~280 MB zip) and granite-embedding-small (~94 MB).

    python -m writing.pretrained
"""
from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

from data_pipeline.fetch import fetch_all
from speaking.pretrained import EMBEDDING

DEFAULT_URL = (
    "https://github.com/hieu2k4ML/IELTS_AI/releases/download/"
    "writing-v1/writing_task2_weights.zip"
)
CHECKPOINTS_DIR = Path("checkpoints")


def download(url: str = DEFAULT_URL, checkpoints_dir: Path = CHECKPOINTS_DIR) -> None:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    archive = checkpoints_dir / "writing_task2_weights.zip"
    print(f"Downloading {url} ...", flush=True)
    urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(checkpoints_dir)
    archive.unlink()
    fetch_all(EMBEDDING)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=DEFAULT_URL, help="URL to writing_task2_weights.zip")
    args = ap.parse_args()
    download(args.url)


if __name__ == "__main__":
    main()

"""
Download the NICT JLE corpus, version 4.1, at a pinned checksum (7 MB).

    python -m data_pipeline.nict_jle.download

Transcripts of 1,281 spoken English exams (15 minutes each) taken by Japanese learners, with the
examiners' level from 1 to 9. In 167 of them the errors were corrected by hand. Text only, no audio.
CC BY-SA 3.0 (https://alaginrc.nict.go.jp/nict_jle/index_E.html). Cite: Izumi, Uchimoto and
Isahara, "The NICT JLE Corpus", 2004.
"""
from __future__ import annotations

from pathlib import Path

from data_pipeline.fetch import fetch_all

ARCHIVE = Path("data/raw/nict_jle/NICT_JLE_4.1.zip")

FILES: dict[Path, tuple[str, str]] = {
    ARCHIVE: (
        "https://alaginrc.nict.go.jp/nict_jle/src/NICT_JLE_4.1.zip",
        "d1dfa52b9c834eb1cc705ddc1bd51d5aaf91a80ad161864549591c9f05252014",
    ),
}

if __name__ == "__main__":
    fetch_all(FILES)

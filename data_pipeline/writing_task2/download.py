"""
Download the Writing Task 2 datasets at pinned revisions and verify their SHA-256.

    python -m data_pipeline.writing_task2.download

IMPORTANT - label provenance:
    writing9  : criterion + overall bands produced by the Writing9 automatic grader, NOT by
                IELTS examiners. Used for train/val/calib/test.
    sgrades   : overall band only; redistributed from a Kaggle dataset whose grading process is
                undocumented. Used only as an external check, never for training.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import httpx

RAW_DIR = Path("data/raw/writing")
_HF = "https://huggingface.co/datasets"
_W9 = f"{_HF}/chillies/ielts-writing-task2-essays/resolve/445dbfcd1c2fa9862a4565224d5aad0f734d1fe7"
_SG = f"{_HF}/nlpatunt/D_Ielts_Writing_Dataset/resolve/6197b5ad6f726b6215a176a18947f05f8075545f"

FILES: dict[str, tuple[str, str]] = {
    "writing9_task2.parquet": (
        f"{_W9}/default/train/0000.parquet",
        "634370b1a7c306bf6154f7294fe0d74f4cc9099243175023da806e2e11614128",
    ),
    "sgrades_train.parquet": (
        f"{_SG}/default/train/0000.parquet",
        "14b446601fc7a3bcad2ce57f571e69def4aeed7151226e5f3994bd6a0274731c",
    ),
    "sgrades_validation.parquet": (
        f"{_SG}/default/validation/0000.parquet",
        "3f8d4433dc282fea400487667f044ce2ca4bb59524251cd7d7943e579a4f9f70",
    ),
}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, sha256) in FILES.items():
        path = RAW_DIR / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            print(f"ok       {name}")
            continue
        content = httpx.get(url, follow_redirects=True, timeout=120).raise_for_status().content
        if hashlib.sha256(content).hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch for {name}")
        path.write_bytes(content)
        print(f"fetched  {name}")


if __name__ == "__main__":
    main()

"""
Download or upload the shipped Writing Task 2 weights (~300 MB) + granite-embedding-small (~94 MB).

    python -m writing.pretrained download <hf_repo_id>
    python -m writing.pretrained upload   <hf_repo_id>   # requires `hf auth login`
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data_pipeline.fetch import fetch_all
from speaking.pretrained import EMBEDDING

WEIGHT_DIRS = (
    "writing_t5/best",
    "writing_baselines",
    "writing_calibration",
)
CHECKPOINTS_DIR = Path("checkpoints")


def download(repo_id: str, checkpoints_dir: Path = CHECKPOINTS_DIR) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(checkpoints_dir),
        allow_patterns=[f"{d}/**" for d in WEIGHT_DIRS],
    )
    fetch_all(EMBEDDING)


def upload(repo_id: str, checkpoints_dir: Path = CHECKPOINTS_DIR, private: bool = False) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, exist_ok=True, private=private)
    for folder in WEIGHT_DIRS:
        src = checkpoints_dir / folder
        if not src.exists():
            raise FileNotFoundError(f"{src} is missing. Run training and evaluation first.")
        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(src),
            path_in_repo=folder,
        )
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("download", "upload"))
    ap.add_argument("repo_id", help="Hugging Face model repo, e.g. hieu2k4ML/ielts-aes-writing-task2")
    ap.add_argument("--private", action="store_true", help="create a private repo when uploading")
    args = ap.parse_args()
    if args.action == "download":
        download(args.repo_id)
    else:
        print("Uploaded:", upload(args.repo_id, private=args.private))


if __name__ == "__main__":
    main()

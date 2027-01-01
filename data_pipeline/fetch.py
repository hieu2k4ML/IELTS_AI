"""Download files from pinned URLs and verify their SHA-256."""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

_CHUNK = 1 << 20


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(path: Path, url: str, sha256: str) -> None:
    """Download `url` to `path`, unless the right file is already there."""
    if path.exists() and _sha256(path) == sha256:
        print(f"ok       {path}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with open(partial, "wb") as f:
            for chunk in response.iter_bytes(_CHUNK):
                f.write(chunk)
    if _sha256(partial) != sha256:
        partial.unlink()
        raise RuntimeError(f"Checksum mismatch for {path.name}")
    os.replace(partial, path)
    print(f"fetched  {path}", flush=True)


def fetch_all(files: dict[Path, tuple[str, str]]) -> None:
    """`files` maps each local path to (url, sha256)."""
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda item: fetch(item[0], *item[1]), files.items()))

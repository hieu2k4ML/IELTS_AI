"""
Open pretrained models used by the Speaking branch, at pinned revisions.

    python -m speaking.pretrained

    whisper-small.en : speech recognition, int8/float16 CTranslate2 weights (MIT)
    charsiu          : wav2vec2-base phone classifier, 10 ms frames, ARPAbet phones (MIT)
    cmudict          : pronunciation dictionary (BSD-2-Clause)
"""
from __future__ import annotations

from pathlib import Path

from data_pipeline.fetch import fetch_all

MODELS_DIR = Path("checkpoints/pretrained")
CHARSIU_DIR = MODELS_DIR / "charsiu"
CMUDICT_PATH = MODELS_DIR / "cmudict" / "cmudict.dict"

_HF = "https://huggingface.co"
_CHARSIU = f"{_HF}/charsiu/en_w2v2_fc_10ms/resolve/e9bf8dd314313fc57f6e4d0b5425bde4bbeac80f"
_CHARSIU_VOCAB = f"{_HF}/charsiu/tokenizer_en_cmu/resolve/10507401aedf5e0aba164128535b49225ff95260"
_CMUDICT = "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690"


def whisper_dir(size: str) -> Path:
    return MODELS_DIR / f"whisper-{size}"


def _whisper(size: str, revision: str, config: str, weights: str) -> dict[Path, tuple[str, str]]:
    url = f"{_HF}/Systran/faster-whisper-{size}/resolve/{revision}"
    sha256 = {
        "config.json": config,
        "model.bin": weights,
        "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
        "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
    }
    return {whisper_dir(size) / name: (f"{url}/{name}", digest) for name, digest in sha256.items()}


WHISPER_SMALL = _whisper(
    "small.en", "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
    config="666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae",
    weights="62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a",
)
WHISPER_BASE = _whisper(  # only for the comparison in results/speaking
    "base.en", "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
    config="f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb",
    weights="2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
)
PRONUNCIATION = {
    CHARSIU_DIR / "config.json": (
        f"{_CHARSIU}/config.json",
        "7406aa4f917267640865688aa62f2337664a3abb9a49a2f204d932b53aeb6cb7",
    ),
    CHARSIU_DIR / "pytorch_model.bin": (
        f"{_CHARSIU}/pytorch_model.bin",
        "6dc8a18422db7c22e951d5f72dc2afc267b942eb0b8459ac6dcc0cf412536de1",
    ),
    CHARSIU_DIR / "vocab.json": (
        f"{_CHARSIU_VOCAB}/vocab.json",
        "781514e251e9615ea4a05bbf3760ffcf8ec2ebe67355f411177ea64b0602d897",
    ),
    CMUDICT_PATH: (
        f"{_CMUDICT}/cmudict.dict",
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
    ),
    CMUDICT_PATH.with_name("LICENSE"): (
        f"{_CMUDICT}/LICENSE",
        "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a",
    ),
}

if __name__ == "__main__":
    fetch_all({**WHISPER_SMALL, **PRONUNCIATION})

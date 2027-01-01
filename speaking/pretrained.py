"""
Open pretrained models and word lists used by the Speaking branch, at pinned revisions.

    python -m speaking.pretrained

    whisper-small.en : speech recognition, int8/float16 CTranslate2 weights (MIT)
    charsiu          : wav2vec2-base phone classifier, 10 ms frames, ARPAbet phones (MIT)
    cmudict          : pronunciation dictionary (BSD-2-Clause)
    gec-bart-base    : grammar correction (MIT; trained on learner texts that are only available
                       for research)
    granite-embedding: sentence embeddings, to compare an answer with the question (Apache-2.0)
    wordlists
      cefrj.csv      : CEFR-J Wordlist 1.5, levels A1-B2. Compiled by Yukio Tono, Tokyo University
                       of Foreign Studies, http://www.cefr-j.org/download.html (free with citation)
      octanove.csv   : Octanove Vocabulary Profile, levels C1-C2 (CC BY-SA 4.0)
      nawl.csv       : New Academic Word List 1.2, Browne, Culligan and Phillips (CC BY-SA 4.0)
      en_50k.txt     : FrequencyWords, 50,000 most frequent words in film subtitles (CC BY-SA 4.0)
"""
from __future__ import annotations

from pathlib import Path

from data_pipeline.fetch import fetch_all

MODELS_DIR = Path("checkpoints/pretrained")
CHARSIU_DIR = MODELS_DIR / "charsiu"
CMUDICT_PATH = MODELS_DIR / "cmudict" / "cmudict.dict"
GRAMMAR_DIR = MODELS_DIR / "gec-bart-base"
GRAMMAR_T5_DIR = MODELS_DIR / "gec-t5-small"
EMBEDDING_DIR = MODELS_DIR / "granite-embedding-small"
WORDLISTS_DIR = MODELS_DIR / "wordlists"

_HF = "https://huggingface.co"
_CHARSIU = f"{_HF}/charsiu/en_w2v2_fc_10ms/resolve/e9bf8dd314313fc57f6e4d0b5425bde4bbeac80f"
_CHARSIU_VOCAB = f"{_HF}/charsiu/tokenizer_en_cmu/resolve/10507401aedf5e0aba164128535b49225ff95260"
_GITHUB = "https://raw.githubusercontent.com"
_CMUDICT = f"{_GITHUB}/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690"
_CEFR = f"{_GITHUB}/openlanguageprofiles/olp-en-cefrj/d4e45b75b38f27b30dfc5c44d8c571aec7e7092f"
_FREQUENCY = f"{_GITHUB}/hermitdave/FrequencyWords/525f9b560de45753a5ea01069454e72e9aa541c6"


def whisper_dir(size: str) -> Path:
    return MODELS_DIR / f"whisper-{size}"


def _hugging_face(
    folder: Path, repository: str, revision: str, sha256: dict[str, str]
) -> dict[Path, tuple[str, str]]:
    url = f"{_HF}/{repository}/resolve/{revision}"
    return {folder / name: (f"{url}/{name}", digest) for name, digest in sha256.items()}


def _whisper(size: str, revision: str, config: str, weights: str) -> dict[Path, tuple[str, str]]:
    return _hugging_face(whisper_dir(size), f"Systran/faster-whisper-{size}", revision, {
        "config.json": config,
        "model.bin": weights,
        "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
        "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
    })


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
GRAMMAR = _hugging_face(
    GRAMMAR_DIR, "gotutiyan/gec-bart-base", "bb878d72a696f9ea56d9854a27a48027e2eb3874", {
        "config.json": "da70e25e9b5a3478576ff28cdb312c463417a4908bfc21601a1d80ee05cfe5c4",
        "model.safetensors": "af8673e39fbbbeaedcef8bb22f699c97ba034e2eb2e6ebd877febf0a15e1fcd4",
        "tokenizer.json": "2ccf6c4346c2a8441ec36c5ed5561852c3ec01fdb8c9283af1b95281d9f4888e",
        "tokenizer_config.json": "22af746e722b816aab9fe908d9351185b7bcb538ee7b5b8663256e6472689cb7",
        "special_tokens_map.json":
            "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
        "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
        "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
    })
GRAMMAR_T5 = _hugging_face(  # only for the comparison in results/speaking
    GRAMMAR_T5_DIR, "Unbabel/gec-t5_small", "c958d53bfbce19c87342b69fc6bcaba7303d076f", {
        "config.json": "e8bfc0458801752c6189f00596f9f1cec18536fdf48b31b147e5fda1c9fa6fe9",
        "pytorch_model.bin": "5767cb48bbfa86288b1bcb4db8b15d798ad72bb23e4db695f2e4394882fa7766",
        "tokenizer.json": "d74830f08d84b043c6a9bf0c72240b701c87775f5eec5fc766e62d8d0d3b468d",
        "tokenizer_config.json": "24477ecc3e60b640770e4860c51437de4fd3b3c3b2ca10267ccc4fad3c262c9d",
        "special_tokens_map.json":
            "4720c0fddbe4c5991334f85ad7073d9bd0a294a8ba4641a2f8dab614ca825949",
        "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    })
EMBEDDING = _hugging_face(
    EMBEDDING_DIR, "ibm-granite/granite-embedding-small-english-r2",
    "2ab6fa8ea2d674564defd37171ae19079b864b33", {
        "config.json": "154518e6452854eb11123ce433d165f2773437aa0f36935d2204249b2c327198",
        "model.safetensors": "dcbfaf2ee50d358763cbc0c08e5b045ecbf6aeb02dc0e86ffb910029bf9ebb5f",
        "tokenizer.json": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
        "tokenizer_config.json": "c16f1b07f93d05be753ec0acf8cb511d895a8bdb09669f6b156df81e3f96c2eb",
        "special_tokens_map.json":
            "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
    })
WORDLISTS = {
    WORDLISTS_DIR / "cefrj.csv": (
        f"{_CEFR}/cefrj-vocabulary-profile-1.5.csv",
        "b0dd3c635f1c9a4fdf1490c7e5b7c48e8bbe55b652ad0c9860a95f98e10ae498",
    ),
    WORDLISTS_DIR / "octanove.csv": (
        f"{_CEFR}/octanove-vocabulary-profile-c1c2-1.0.csv",
        "18c33a407f2f89f7b8de9671c6d45fe3ea0bce45e7d2d7dcaab48d73e0f7b380",
    ),
    WORDLISTS_DIR / "nawl.csv": (
        "https://www.newgeneralservicelist.com/s/NAWL_12_lemmatized_for_research.csv",
        "c28ef95623d79c08a4060d6d6d51d3331115e75a18ee247caa4cc3ae5506b92e",
    ),
    WORDLISTS_DIR / "en_50k.txt": (
        f"{_FREQUENCY}/content/2018/en/en_50k.txt",
        "5351ff405b1126ef555791dd4d9798a48e3e9a501a9fc481a9da957752cfb458",
    ),
}
DEFAULTS = {**WHISPER_SMALL, **PRONUNCIATION, **GRAMMAR, **EMBEDDING, **WORDLISTS}

if __name__ == "__main__":
    fetch_all(DEFAULTS)

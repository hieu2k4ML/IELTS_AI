"""
Download a small sample of AMI meeting speech, transcribed with every "um" and repeated word.

    python -m data_pipeline.ami.sample

speechocean762 is read speech, so it cannot show whether speech recognition keeps hesitations.
AMI is CC BY 4.0 (https://groups.inf.ed.ac.uk/ami/corpus/). Headset microphones, test split,
pinned revision. About 120 MB are read and only utterances of 8 words or more are kept.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SAMPLE = Path("data/raw/ami/sample.parquet")
MIN_WORDS = 8
_REVISION = "46f28f2503e2ec48f8867a84eef356c70476beab"
_SHARDS = range(4)
_ROW_GROUPS = (8, 24)  # 100 utterances each, far apart to cover more speakers


def _read(shard: int) -> pa.Table:
    from huggingface_hub import HfFileSystem

    path = f"datasets/edinburghcstr/ami@{_REVISION}/ihm/test-{shard:05d}-of-00004.parquet"
    with HfFileSystem(token=False).open(path, block_size=4 << 20) as f:
        columns = ["audio_id", "speaker_id", "text", "audio"]
        table = pq.ParquetFile(f).read_row_groups(list(_ROW_GROUPS), columns=columns)
    words = pc.list_value_length(pc.split_pattern(table["text"], " "))
    return table.filter(pc.greater_equal(words, MIN_WORDS))


def main() -> None:
    with ThreadPoolExecutor(4) as pool:
        table = pa.concat_tables(pool.map(_read, _SHARDS))
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, SAMPLE)
    print(f"{len(table)} utterances, {pc.count_distinct(table['speaker_id'])} speakers -> {SAMPLE}")


if __name__ == "__main__":
    main()

"""Fetch and trim annotated transcripts for the local GPU stage."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
REPO = "zcyeee/sp500-earnings-call-turns"
REVISION = "4d654ea923810ae0de6716643d61099327d3b411"
SHARDS = tuple(f"train-{i:05d}-of-00004.parquet" for i in range(4))
COLUMNS = ["symbol", "fiscal_year", "fiscal_quarter", "date", "ticker_company_name",
           "cik", "sector", "company_check", "content", "turns"]


def fetch_shard(name):
    cache_path = ROOT / "data/cache/turns" / name
    if cache_path.is_file():
        return cache_path
    return Path(hf_hub_download(
        REPO, f"data/{name}", repo_type="dataset", revision=REVISION,
        endpoint=os.environ.get("HF_ENDPOINT"),
    ))


def prepare(paths, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".parquet.part")
    schema = pq.ParquetFile(paths[0]).schema_arrow
    schema = pa.schema([schema.field(column) for column in COLUMNS], metadata={
        b"source": REPO.encode(), b"revision": REVISION.encode(),
    })
    scanned = 0
    retained = 0
    with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
        for path in paths:
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(columns=COLUMNS, batch_size=128):
                dates = batch.column("date")
                selected = pc.and_(pc.greater_equal(dates, "2021-01-01"),
                                   pc.less(dates, "2026-01-01"))
                filtered = batch.filter(selected)
                if filtered.num_rows:
                    writer.write_batch(filtered)
                scanned += batch.num_rows
                retained += filtered.num_rows
            print(f"{path.name}: read {scanned:,}; kept {retained:,}", flush=True)
    if not retained:
        raise ValueError("No calls dated 2021-2025 were found")
    temp.replace(destination)
    print(f"{retained:,} calls saved to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-shard", type=Path,
                        help="Optional local annotated shard for a quick smoke test")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/raw/transcripts_2021_2025.parquet")
    args = parser.parse_args()
    if args.input_shard:
        prepare([args.input_shard], args.output)
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        prepare(list(pool.map(fetch_shard, SHARDS)), args.output)


if __name__ == "__main__":
    main()

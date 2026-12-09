"""Validate the handoff files against one another using only CPU dependencies."""

import argparse
import json
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from cpu_events import duplicate_rows


def verify(directory, strict_issuer_dates=False):
    manifest = json.loads((directory / "gpu_run.json").read_text(encoding="utf-8"))
    size = manifest["calls"]
    events = pd.read_parquet(directory / "aligned_events.parquet")
    sentiment = pd.read_parquet(directory / "sentiment_finbert.parquet")
    sections = pd.read_parquet(directory / "transcript_sections.parquet", columns=["event_id"])
    with np.load(directory / "embeddings_bge.npz", allow_pickle=False) as data:
        embeddings = {key: data[key] for key in data.files}
    ids = events.event_id.to_numpy()
    if len(ids) != size or not events.event_id.is_unique:
        raise ValueError("Event IDs are not unique or the manifest count is incorrect")
    for joined in (sentiment.event_id, sections.event_id, embeddings["event_id"]):
        if not np.array_equal(ids, joined):
            raise ValueError("Event IDs or ordering disagree between outputs")
    calendar = xcals.get_calendar("XNYS", start="2020-01-01", end="2026-12-31")
    sessions = calendar.sessions.to_numpy(dtype="datetime64[D]")
    dates = events.call_date.to_numpy(dtype="datetime64[D]")
    indices = sessions.searchsorted(dates)
    if ((indices >= len(sessions)).any()
            or not np.array_equal(sessions[indices], events.event_date.to_numpy(dtype="datetime64[D]"))):
        raise ValueError("Event dates disagree with the NYSE trading calendar")
    for section in ("mgmt", "qa"):
        vectors = embeddings[section]
        maxima = embeddings[f"{section}_max_ai_similarity"]
        if vectors.shape != (size, 768) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid {section} embeddings")
        if maxima.shape != (size,) or not (np.abs(maxima) <= 1.0001).all():
            raise ValueError(f"Invalid {section} cosine similarity")
    probs = sentiment[["P_pos", "P_neg", "P_neu"]].to_numpy()
    if not ((0 <= probs) & (probs <= 1)).all() or not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Invalid FinBERT probabilities")
    if not np.allclose(sentiment.net_sentiment, probs[:, 0] - probs[:, 1], atol=1e-6):
        raise ValueError("FinBERT net sentiment disagrees with the probabilities")
    offset = 0
    for name in manifest["chunk_shards"]:
        with np.load(directory / name, allow_pickle=False) as shard:
            local_ids = shard["event_id"]
            end = offset + len(local_ids)
            if not np.array_equal(local_ids, ids[offset:end]):
                raise ValueError(f"Chunk shard keys disagree: {name}")
            owners = shard["chunk_section_index"]
            vectors = shard["chunk_vectors"]
            counts = np.column_stack([embeddings["mgmt_chunk_count"][offset:end],
                                      embeddings["qa_chunk_count"][offset:end]]).ravel()
            if (vectors.shape != (len(owners), 768) or not np.isfinite(vectors).all()
                    or not np.array_equal(counts, np.bincount(owners, minlength=len(counts)))):
                raise ValueError(f"Invalid chunk shard: {name}")
            offset = end
    if offset != size:
        raise ValueError("Chunk shards do not cover all events")
    duplicates = duplicate_rows(events)
    if len(duplicates):
        message = f"{len(duplicates):,} duplicate issuer/date rows in GPU handoff"
        if strict_issuer_dates:
            raise ValueError(message)
        print(f"{message}; CPU panel removes them using retained share-class rules.")
    print(f"Verified {size:,} unique calls, two {size:,} x 768 matrices, FinBERT and all chunk shards.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/interim")
    parser.add_argument("--strict-issuer-dates", action="store_true")
    args = parser.parse_args()
    verify(args.directory, args.strict_issuer_dates)

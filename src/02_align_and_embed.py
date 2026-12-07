"""Align call dates and run BGE embeddings and FinBERT sentiment locally."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import exchange_calendars as xcals
from filelock import FileLock
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
BGE = ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")
FINBERT = ("ProsusAI/finbert", "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031")
PROTOTYPES = (
    "Generative artificial intelligence, large language models, and AI copilots.",
    "GPU accelerators, AI data centers, and infrastructure for model training and inference.",
    "Machine learning, neural networks, and commercial deployment of AI applications.",
)
BLOCK_CALLS = 128


@dataclass
class Call:
    metadata: dict
    prepared: str
    qa: str


def select_calls(path):
    calendar = xcals.get_calendar("XNYS", start="2020-01-01", end="2026-12-31")
    sessions = calendar.sessions
    counts = Counter()
    calls = []
    identifiers = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            counts["raw"] += 1
            symbol = (row["symbol"] or "").strip().upper()
            if not symbol or not row["date"]:
                counts["missing_key"] += 1
                continue
            if row["company_check"] == "not_this_company":
                counts["mismatched_company"] += 1
                continue
            if len((row["content"] or "").split()) < 300:
                counts["short_transcript"] += 1
                continue
            prepared, qa = [], []
            analyst_present = False
            for turn in row["turns"] or []:
                text = (turn["text"] or "").strip()
                if not text:
                    continue
                if turn["section"] == "prepared" and turn["role"] == "management":
                    prepared.append(text)
                if turn["section"] == "qa" and turn["role"] != "operator":
                    qa.append(text)
                    analyst_present |= turn["role"] == "analyst"
            if not (prepared and qa and analyst_present):
                counts["missing_prepared_or_analyst_qa"] += 1
                continue
            call_date = pd.Timestamp(row["date"][:10])
            date_index = sessions.searchsorted(call_date)
            if call_date < sessions[0] or date_index >= len(sessions):
                raise ValueError(f"Call date outside NYSE calendar: {call_date}")
            event_id = f"{symbol}:{row['fiscal_year']}Q{row['fiscal_quarter']}"
            if event_id in identifiers:
                raise ValueError(f"Unexpected duplicate event key: {event_id}")
            identifiers.add(event_id)
            metadata = {
                "event_id": event_id, "symbol": symbol, "call_timestamp_source": row["date"],
                "call_date": call_date, "event_date": sessions[date_index],
                "calendar_year": call_date.year, "calendar_quarter": call_date.quarter,
                "fiscal_year": row["fiscal_year"], "fiscal_quarter": row["fiscal_quarter"],
                "company_name": row["ticker_company_name"], "cik": row["cik"],
                "sector": row["sector"], "company_check": row["company_check"],
                "prepared_words": sum(len(turn.split()) for turn in prepared),
                "qa_words": sum(len(turn.split()) for turn in qa),
            }
            calls.append(Call(metadata, "\n\n".join(prepared), "\n\n".join(qa)))
    calls.sort(key=lambda call: (call.metadata["call_date"], call.metadata["event_id"]))
    counts["eligible"] = len(calls)
    return calls, dict(counts)


def load_model(repo, cache, model_class, device, dtype):
    local = ROOT / "data/cache" / cache
    if (local / "model.safetensors").is_file():
        location, kwargs = local, {"local_files_only": True}
    else:
        location, kwargs = repo[0], {"revision": repo[1]}
    tokenizer = AutoTokenizer.from_pretrained(location, **kwargs)
    model = model_class.from_pretrained(location, dtype=dtype, use_safetensors=True, **kwargs)
    return tokenizer, model.eval().to(device)


def tokenize_sections(tokenizer, sections, chunk_tokens, overlap):
    encoded = tokenizer(sections, add_special_tokens=False, verbose=False,
                        return_attention_mask=False, return_token_type_ids=False).input_ids
    prefix = [tokenizer.cls_token_id]
    suffix = [tokenizer.sep_token_id]
    payload = chunk_tokens - 2
    chunks, owner, starts, stops = [], [], [], []
    for index, ids in enumerate(encoded):
        for start in range(0, len(ids), payload - overlap):
            stop = min(start + payload, len(ids))
            chunks.append(prefix + ids[start:stop] + suffix)
            owner.append(index)
            starts.append(start)
            stops.append(stop)
            if stop == len(ids):
                break
    return chunks, np.asarray(owner), np.asarray(starts), np.asarray(stops)


@torch.inference_mode()
def infer(model, tokenizer, chunks, device, batch_size, sentiment=False):
    order = np.argsort([len(chunk) for chunk in chunks], kind="stable")
    result = np.empty((len(chunks), 3 if sentiment else 768), dtype=np.float32)
    limit = batch_size
    offset = 0
    while offset < len(order):
        indices = order[offset:offset + limit]
        rows = [chunks[i] for i in indices]
        length = ((len(rows[-1]) + 7) // 8) * 8
        input_ids = np.full((len(rows), length), tokenizer.pad_token_id, dtype=np.int64)
        for index, row in enumerate(rows):
            input_ids[index, :len(row)] = row
        inputs = torch.from_numpy(input_ids).to(device)
        try:
            # Full-length batches can use SDPA without constructing a padding mask.
            mask = None if len(rows[0]) == length else inputs.ne(tokenizer.pad_token_id)
            output = model(input_ids=inputs, attention_mask=mask)
            features = (output.logits.float().softmax(dim=-1) if sentiment else
                        F.normalize(output.last_hidden_state[:, 0].float(), dim=-1))
            result[indices] = features.cpu().numpy()
        except torch.OutOfMemoryError:
            if device.type != "cuda" or limit == 1:
                raise
            limit //= 2
        else:
            offset += len(indices)
            continue
        torch.cuda.empty_cache()
        tqdm.write(f"CUDA memory pressure: reducing batch to {limit}")
    return result


def mean_by_section(values, owner, counts):
    if (counts == 0).any():
        raise ValueError("Found a section with no tokenized chunks")
    means = np.zeros((len(counts), values.shape[1]), dtype=np.float32)
    np.add.at(means, owner, values)
    return means / counts[:, None].astype(np.float32)


def encode_block(block, bge, finbert, prototype, labels, device, args):
    sections = [text for call in block for text in (call.prepared, call.qa)]
    tokenizer, model = bge
    chunks, owner, starts, stops = tokenize_sections(tokenizer, sections, args.chunk_tokens,
                                                    args.overlap)
    vectors = infer(model, tokenizer, chunks, device, args.batch_size)
    counts = np.bincount(owner, minlength=len(sections))
    means = mean_by_section(vectors, owner, counts)
    similarity = (vectors @ prototype.T).max(axis=1)
    maxima = np.full(len(sections), -np.inf, dtype=np.float32)
    np.maximum.at(maxima, owner, similarity)

    tokenizer, model = finbert
    fin_chunks, fin_owner, _, _ = tokenize_sections(tokenizer, sections[::2], args.chunk_tokens,
                                                   args.overlap)
    probs = infer(model, tokenizer, fin_chunks, device, args.batch_size, sentiment=True)
    fin_counts = np.bincount(fin_owner, minlength=len(block))
    fin_mean = mean_by_section(probs, fin_owner, fin_counts)[:, labels]
    if not all(np.isfinite(array).all() for array in (means, maxima, fin_mean)):
        raise ValueError("Model returned a non-finite feature")
    return {
        "event_id": np.array([call.metadata["event_id"] for call in block]),
        "mgmt": means[::2], "qa": means[1::2],
        "mgmt_max_ai_similarity": maxima[::2], "qa_max_ai_similarity": maxima[1::2],
        "mgmt_chunk_count": counts[::2], "qa_chunk_count": counts[1::2],
        "sentiment": fin_mean, "finbert_chunk_count": fin_counts,
        "chunk_vectors": vectors.astype(np.float16), "chunk_section_index": owner,
        "chunk_start_token": starts, "chunk_end_token": stops,
        "chunk_ai_similarity": similarity,
    }


def write_npz(path, fields):
    temp = path.with_suffix(".npz.part")
    with temp.open("wb") as stream:
        np.savez(stream, **fields)
    os.replace(temp, path)


def write_parquet(path, frame):
    temp = path.with_suffix(".parquet.part")
    frame.to_parquet(temp, index=False, compression="zstd")
    os.replace(temp, path)


def fingerprint(calls, settings):
    digest = sha256(json.dumps(settings, sort_keys=True).encode())
    for call in calls:
        for field in (call.metadata["event_id"], call.prepared, call.qa):
            digest.update(field.encode())
            digest.update(b"\0")
    return digest.hexdigest()[:20]


def run(args, device):
    started = time.monotonic()
    calls, funnel = select_calls(args.input)
    if args.sample:
        if len(calls) < args.sample:
            raise ValueError(f"Requested {args.sample} calls; only {len(calls)} are eligible")
        selection = sorted(np.random.default_rng(args.seed).choice(len(calls), args.sample,
                                                                  replace=False))
        calls = [calls[i] for i in selection]
    if not calls:
        raise ValueError("No eligible transcripts")
    print(f"Sample funnel: {funnel}; selected {len(calls):,}", flush=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    settings = {"bge": BGE, "finbert": FINBERT, "device": str(device), "dtype": str(dtype),
                "chunk_tokens": args.chunk_tokens, "overlap": args.overlap,
                "batch_size": args.batch_size, "prototypes": PROTOTYPES,
                "blocks": BLOCK_CALLS, "torch": torch.__version__,
                "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    run_id = fingerprint(calls, settings)
    chunks_dir = args.output / "chunks" / run_id
    chunks_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}; {dtype}; loading pinned models", flush=True)
    bge = load_model(BGE, "bge", AutoModel, device, dtype)
    finbert = load_model(FINBERT, "finbert", AutoModelForSequenceClassification, device, dtype)
    proto_ids = bge[0](list(PROTOTYPES)).input_ids
    prototype = infer(bge[1], bge[0], proto_ids, device, args.batch_size)
    label_map = {label.lower(): index for index, label in finbert[1].config.id2label.items()}
    labels = [label_map[label] for label in ("positive", "negative", "neutral")]

    files = []
    for start in tqdm(range(0, len(calls), BLOCK_CALLS), desc="BGE + FinBERT", unit="block",
                      mininterval=15):
        path = chunks_dir / f"{start:06d}.npz"
        files.append(path)
        if not path.is_file():
            block = calls[start:start + BLOCK_CALLS]
            write_npz(path, encode_block(block, bge, finbert, prototype, labels, device, args))

    keys = ("event_id", "mgmt", "qa", "mgmt_max_ai_similarity", "qa_max_ai_similarity",
            "mgmt_chunk_count", "qa_chunk_count", "sentiment", "finbert_chunk_count")
    collected = {key: [] for key in keys}
    for path in files:
        with np.load(path, allow_pickle=False) as fields:
            for key in keys:
                collected[key].append(fields[key])
    joined = {key: np.concatenate(values) for key, values in collected.items()}
    events = pd.DataFrame([call.metadata for call in calls])
    if not np.array_equal(joined["event_id"], events["event_id"].to_numpy()):
        raise ValueError("Embedding and event IDs are misaligned")
    sentiment = pd.DataFrame(joined.pop("sentiment"), columns=["P_pos", "P_neg", "P_neu"])
    sentiment.insert(0, "event_id", joined["event_id"])
    sentiment["net_sentiment"] = sentiment["P_pos"] - sentiment["P_neg"]
    sentiment["chunk_count"] = joined.pop("finbert_chunk_count")
    write_npz(args.output / "embeddings_bge.npz", joined)
    write_parquet(args.output / "sentiment_finbert.parquet", sentiment)
    write_parquet(args.output / "aligned_events.parquet", events)
    write_parquet(args.output / "transcript_sections.parquet", pd.DataFrame({
        "event_id": joined["event_id"], "mgmt_text": [call.prepared for call in calls],
        "qa_text": [call.qa for call in calls],
    }))

    report = {"run_id": run_id, "settings": settings, "funnel": funnel, "calls": len(events),
              "counts_by_year": events.groupby("calendar_year").size().to_dict(),
              "counts_by_quarter": events.groupby(["calendar_year", "calendar_quarter"])
              .size().rename_axis(["year", "quarter"]).reset_index(name="calls").to_dict("records"),
              "first_call": str(events.call_date.min().date()),
              "last_call": str(events.call_date.max().date()),
              "bge_chunks": int(joined["mgmt_chunk_count"].sum() + joined["qa_chunk_count"].sum()),
              "finbert_chunks": int(sentiment.chunk_count.sum()),
              "elapsed_seconds": round(time.monotonic() - started, 1),
              "chunk_shards": [path.relative_to(args.output).as_posix() for path in files]}
    if device.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name(device)
        report["peak_gpu_mib_allocated"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
    temp = args.output / "gpu_run.json.part"
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output / "gpu_run.json")
    print(f"Saved and aligned {len(events):,} calls to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample", type=int)
    selection.add_argument("--full", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-tokens", type=int, default=384)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/transcripts_2021_2025.parquet")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or not 256 <= args.chunk_tokens <= 384:
        parser.error("Use a positive batch size and 256 to 384 chunk tokens")
    if not 0 <= args.overlap < args.chunk_tokens - 2 or (args.sample is not None and args.sample < 1):
        parser.error("Overlap or sample size is out of range")
    if not args.output:
        args.output = ROOT / "data/interim"
        if args.sample:
            args.output /= f"sample_{args.sample}"
    args.output.mkdir(parents=True, exist_ok=True)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access the GPU")
    if device_name == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS was requested but is unavailable")
    with FileLock(args.output / ".gpu.lock", timeout=0):
        run(args, torch.device(device_name))


if __name__ == "__main__":
    main()

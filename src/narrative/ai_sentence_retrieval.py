"""Link role-tagged sentences to existing BGE chunks without embedding inference."""

from collections import Counter
from hashlib import sha256
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from cpu_events import CACHE, GPU, ROOT, atomic_parquet
from narrative.economic_taxonomy import AI, ECONOMIC, LABELS, METRIC, classify, split_sentences
from narrative.qa_verification import qa_pairs

# This is an audit shortlist threshold at the chunk level, not a sentence classifier.
SEMANTIC_THRESHOLD = .56
QUOTAS = {"development": {"dictionary": 190, "semantic_only": 55, "background": 30},
          "holdout": {"dictionary": 155, "semantic_only": 45, "background": 25}}
ROLES = ("prepared", "analyst", "response")


def load_turns(path, event_ids):
    events = {}
    columns = ["symbol", "fiscal_year", "fiscal_quarter", "date", "turns", "company_check", "content"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=32):
        for row in batch.to_pylist():
            key = f"{(row['symbol'] or '').strip().upper()}:{row['fiscal_year']}Q{row['fiscal_quarter']}"
            if key not in event_ids or row["date"] != event_ids[key]:
                continue
            if row["company_check"] == "not_this_company" or len((row["content"] or "").split()) < 300:
                continue
            turns = [turn for turn in row["turns"] or [] if (turn["text"] or "").strip()]
            if key in events:
                raise ValueError(f"Ambiguous raw transcript for {key}")
            events[key] = turns
    if events.keys() != event_ids.keys():
        raise ValueError(f"Missing exact raw transcript matches: {sorted(event_ids.keys() - events.keys())[:8]}")
    return events


def role_sections(turns):
    prepared, qa = [], []
    for turn in turns:
        section, role = turn["section"], turn["role"]
        text = turn["text"].strip()
        if section == "prepared" and role == "management":
            prepared.append((turn["i"], "prepared", text))
        if section == "qa" and role != "operator":
            kind = {"analyst": "analyst", "management": "response"}.get(role, "other")
            qa.append((turn["i"], kind, text))
    return prepared, qa


def annotation_split(issuer, year):
    held = int(sha256(str(issuer).encode()).hexdigest()[:8], 16) % 4 == 0
    if year >= 2024 and held:
        return "holdout"
    if year < 2024 and not held:
        return "development"
    return None


class ReviewSample:
    def __init__(self, random):
        self.random = random
        self.groups = {(split, stratum): [] for split, quotas in QUOTAS.items() for stratum in quotas}
        self.counts = Counter()

    def offer(self, split, stratum, row):
        group = (split, stratum)
        self.counts[group] += 1
        priority = self.random.random()
        heap = self.groups[group]
        entry = (priority, self.counts[group], row)
        if len(heap) < QUOTAS[split][stratum]:
            heapq.heappush(heap, entry)
        elif priority > heap[0][0]:
            heapq.heapreplace(heap, entry)

    def frame(self):
        records = []
        for (split, stratum), heap in self.groups.items():
            if len(heap) != QUOTAS[split][stratum]:
                raise ValueError(f"Insufficient {split}/{stratum} audit examples")
            records.extend({**row, "annotation_split": split, "sampling_stratum": stratum,
                            "sampling_population": self.counts[split, stratum],
                            "sampling_weight": self.counts[split, stratum] / len(heap)}
                           for _, _, row in heap)
        return pd.DataFrame(records).sort_values(["annotation_split", "example_id"])


def measure_events(audit, output, seed, gpu=GPU, raw=None, cache=CACHE):
    """Extract lexical pilot features and a stratified, blind annotation sample."""
    raw = raw or ROOT / "data/raw/transcripts_2021_2025.parquet"
    gpu_manifest = json.loads((gpu / "gpu_run.json").read_text())
    tokenizer = Tokenizer.from_file(str(ROOT / "data/cache/bge-tokenizer/tokenizer.json"))
    lm = pd.read_csv(cache / "loughran_mcdonald.csv", usecols=["Word", "Positive", "Negative"])
    positive, negative = (set(lm.loc[lm[key].between(1, 2021), "Word"])
                          for key in ("Positive", "Negative"))
    metadata = audit.set_index("event_id", verify_integrity=True)
    sections = pd.read_parquet(gpu / "transcript_sections.parquet").set_index("event_id", verify_integrity=True)
    if set(sections.index) != set(metadata.index):
        raise ValueError("Calls in GPU sections differ from the event audit")
    turns_by_event = load_turns(raw, metadata.call_timestamp_source.to_dict())
    sample = ReviewSample(np.random.default_rng(seed))
    events, paired, seen = [], [], set()
    writer = None
    try:
        for shard in gpu_manifest["chunk_shards"]:
            rows = []
            with np.load(gpu / shard, allow_pickle=False) as data:
                owner = data["chunk_section_index"]
                starts, ends = data["chunk_start_token"], data["chunk_end_token"]
                similarity = data["chunk_ai_similarity"]
                bounds = np.searchsorted(owner, np.arange(2 * len(data["event_id"]) + 1))
                for event_pos, event in enumerate(data["event_id"]):
                    if event in seen:
                        raise ValueError(f"Duplicate GPU event {event}")
                    seen.add(event)
                    meta = metadata.loc[event]
                    split = annotation_split(meta.issuer_id, meta.local_call_date.year)
                    turns = turns_by_event.pop(event)
                    counts = {role: Counter() for role in ROLES}
                    for side, spans in enumerate(role_sections(turns)):
                        text = "\n\n".join(part for _, _, part in spans)
                        if text != sections.at[event, ("mgmt_text", "qa_text")[side]]:
                            raise ValueError(f"Raw turn text differs from frozen GPU section: {event}/{side}")
                        offsets = np.asarray(tokenizer.encode(text, add_special_tokens=False).offsets)
                        first, stop = bounds[2 * event_pos:2 * event_pos + 3][side:side + 2]
                        if first == stop or ends[stop - 1] != len(offsets):
                            raise ValueError(f"GPU offsets disagree with tokenizer: {event}/{side}")
                        left_chars = offsets[starts[first:stop], 0]
                        right_chars = offsets[ends[first:stop] - 1, 1]
                        position = 0
                        for turn, role, part in spans:
                            if role not in counts:
                                position += len(part) + 2
                                continue
                            counter = counts[role]
                            for begin, end in split_sentences(part):
                                sentence = part[begin:end]
                                counter["sentences"] += 1
                                start_char, end_char = position + begin, position + end
                                lo = right_chars.searchsorted(start_char, side="right")
                                hi = left_chars.searchsorted(end_char, side="left")
                                if hi <= lo:
                                    raise ValueError(f"No GPU block covers {event}/{side}/{turn}/{begin}")
                                overlap = np.minimum(right_chars[lo:hi], end_char) - np.maximum(
                                    left_chars[lo:hi], start_char)
                                best = lo + int(overlap.argmax())
                                score = float(similarity[first + best])
                                lexical = bool(AI.search(sentence))
                                stratum = ("dictionary" if lexical else
                                           "semantic_only" if score >= SEMANTIC_THRESHOLD else "background")
                                counter[stratum] += 1
                                if stratum == "background" and split is None:
                                    continue
                                label = classify(sentence, positive, negative) if lexical else {}
                                if lexical:
                                    for key in ECONOMIC:
                                        counter[key] += label[key] == "yes"
                                    counter["sentiment_pos"] += label["direction"] == "positive"
                                    counter["sentiment_neg"] += label["direction"] == "negative"
                                    counter["evidence"] += label["evidence"].startswith("quantified_")
                                    counter["numeric_mention"] += bool(METRIC.search(sentence))
                                row = {"example_id": f"{event}/{side}/{turn}/{begin}",
                                       "event_id": event, "issuer_id": str(meta.issuer_id),
                                       "date": meta.local_call_date, "sector": meta.sector,
                                       "role": role, "text": sentence, "word_count": len(sentence.split()),
                                       "keyword": lexical, "similarity": score, "chunk_shard": shard,
                                       "chunk_row": first + best}
                                if split is not None:
                                    sample.offer(split, stratum, row)
                                if stratum != "background":
                                    rows.append({**row, "retrieval": stratum,
                                                 **{f"rule_{k}": label.get(k) for k in LABELS}})
                            position += len(part) + 2
                    pairs = qa_pairs(turns, positive, negative)
                    verification = sum(row["verified_proxy"] for row in pairs)
                    evasion = sum(row["evasion_proxy"] for row in pairs)
                    paired.extend({"event_id": event, **row} for row in pairs)
                    result = {"event_id": event, "ai_questions": len(pairs), "no_ai_questions": not pairs,
                              "verified_answers_proxy": verification, "evasive_answers_proxy": evasion,
                              "verification_proxy": verification / len(pairs) if pairs else np.nan,
                              "evasion_proxy": evasion / len(pairs) if pairs else np.nan}
                    for role, counter in counts.items():
                        for key in ("sentences", "dictionary", "semantic_only", "background", *ECONOMIC,
                                    "sentiment_pos", "sentiment_neg", "evidence", "numeric_mention"):
                            result[f"{role}_{key}"] = counter[key]
                    events.append(result)
            if rows:
                # Lock string types even if an entire shard has no rule label in a column.
                frame = pd.DataFrame(rows).astype({f"rule_{k}": "string" for k in LABELS})
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(output / "ai_candidates.parquet", table.schema, compression="zstd")
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if len(events) != gpu_manifest["calls"] or len(seen) != len(metadata) or turns_by_event:
        raise ValueError("Narrative retrieval does not cover the full frozen GPU handoff")
    annotation = sample.frame()
    atomic_parquet(annotation, output / "annotation_index.parquet")
    visible = ["example_id", "role", "text"]
    for name in ("annotator_a", "annotator_b", "adjudicated"):
        annotation[visible].assign(**{key: "" for key in LABELS}).to_csv(output / f"{name}.csv", index=False)
    atomic_parquet(pd.DataFrame(paired), output / "qa_pairs.parquet")
    return pd.DataFrame(events)

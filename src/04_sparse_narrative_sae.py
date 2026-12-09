"""Chronological representation comparison and section-level narrative extraction."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from sklearn.decomposition import MiniBatchDictionaryLearning, PCA, SparsePCA
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from cpu_events import CACHE, GPU, ROOT, atomic_parquet
from rebuild_common import BENCHMARK_CUTOFF, ENCODER_CUTOFF, OUT, SEED, TABLE, legacy, save_table

AI = re.compile(r"\b(?:ai|artificial intelligence|generative (?:ai|models?)|large language models?|"
                r"llms?|gpus?|machine learning|deep learning|neural networks?|"
                r"copilots?|model inference|accelerated computing)\b", re.I)
DICT_SEED = 20261208
FIT_BLOCK_LIMIT = 300_000


def workspace(shape, dtype, path):
    if shape[0] <= FIT_BLOCK_LIMIT:
        return np.empty(shape, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="w+", shape=shape)


def chunks(manifest, scratch):
    n = manifest["bge_chunks"]
    vectors = workspace((n, 768), np.float16, scratch / "vectors.bin")
    metadata = {name: np.empty(n, dtype=dtype) for name, dtype in
                [("owner", np.int32), ("start", np.int32), ("end", np.int32), ("ai", np.float32)]}
    index, offset = 0, 0
    for name in manifest["chunk_shards"]:
        with np.load(GPU / name, allow_pickle=False) as shard:
            local = shard["chunk_section_index"]
            sl = slice(index, index + len(local))
            vectors[sl] = shard["chunk_vectors"]
            metadata["owner"][sl] = local + 2 * offset
            metadata["start"][sl] = shard["chunk_start_token"]
            metadata["end"][sl] = shard["chunk_end_token"]
            metadata["ai"][sl] = shard["chunk_ai_similarity"]
            offset += len(shard["event_id"])
            index = sl.stop
    if (index, offset) != (n, manifest["calls"]):
        raise ValueError("BGE shard lengths disagree with GPU manifest")
    return vectors, metadata


def tokenizer(manifest):
    repo, revision = manifest["settings"]["bge"]
    path = ROOT / "data/cache/bge-tokenizer/tokenizer.json"
    if not path.is_file():
        response = requests.get(f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json", timeout=45)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return Tokenizer.from_file(str(path))


def document_decoder(manifest, path, meta, scratch):
    model = tokenizer(manifest)
    parquet = pq.ParquetFile(path)
    columns = ["mgmt_text", "qa_text"]
    sizes = [parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)]
    if sum(sizes) > 10_000 and max(sizes) > 512:
        path = scratch / "sections.parquet"
        with pq.ParquetWriter(path, parquet.schema_arrow.empty_table().select(columns).schema) as writer:
            for batch in parquet.iter_batches(columns=columns, batch_size=128):
                writer.write_batch(batch)
        parquet = pq.ParquetFile(path)
        sizes = [parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)]
    ends = np.cumsum(sizes)

    @lru_cache(maxsize=8)
    def group(index):
        return parquet.read_row_group(index, columns=columns).columns

    @lru_cache(maxsize=1200)
    def encoded(owner):
        event, side = divmod(owner, 2)
        index = ends.searchsorted(event, side="right")
        row = event - (ends[index - 1] if index else 0)
        text = group(index)[side][row].as_py()
        return text, model.encode(text, add_special_tokens=False).offsets

    def decode(index):
        text, spans = encoded(meta["owner"][index])
        first, last = meta["start"][index], meta["end"][index] - 1
        return text[spans[first][0]:spans[last][1]]
    return decode


def top_blocks(values):
    if len(values) <= 20:
        return np.argsort(-values, kind="stable")
    cutoff = np.partition(values, len(values) - 20)[-20]
    greater = np.flatnonzero(values > cutoff)
    tied = np.flatnonzero(values == cutoff)[:20 - len(greater)]
    indices = np.r_[greater, tied]
    return indices[np.argsort(-values[indices], kind="stable")]


def fit_dictionary(centered, k, epochs):
    dictionary = MiniBatchDictionaryLearning(
        n_components=k, alpha=.10, batch_size=1024, max_iter=epochs, max_no_improvement=None,
        tol=0, fit_algorithm="cd", transform_algorithm="lasso_cd", transform_alpha=.10,
        transform_max_iter=200, random_state=DICT_SEED, n_jobs=1,
    )
    return dictionary.fit(centered)
TOPICS = {
    "ai_compute": r"\b(?:gpus?|ai infrastructure|ai compute|ai accelerators?|accelerated computing|training clusters?)\b",
    "ai_products": r"\b(?:artificial intelligence|machine learning|generative ai|ai platforms?|ai software|ai products?|copilots?|large language models?|neural networks?)\b",
    "automation": r"\b(?:automation|automating|robotics|productivity savings|process efficiency)\b",
    "guidance_demand": r"\b(?:raising.*guidance|demand strength|strong demand|backlog|revenue guidance|outlook|bookings)\b",
    "margin_supply": r"\b(?:inflation|supply chain|freight costs?|input costs?|margin pressure|labor costs?)\b",
    "shareholder_cash": r"\b(?:buybacks?|repurchases?|dividends?|free cash flow|capital returns?)\b",
    "restructuring": r"\b(?:layoffs?|restructuring|headcount reduction|cost reductions?|severance)\b",
    "investment": r"\b(?:capital expenditures?|capex|capacity expansion|capital spending|manufacturing capacity)\b",
    "credit": r"\b(?:credit losses|delinquencies|loan growth|net interest income|underwriting)\b",
    "clinical": r"\b(?:clinical trials?|patients|fda approval|therapeutics|efficacy)\b",
}
TOPICS = {name: re.compile(pattern, re.I) for name, pattern in TOPICS.items()}
AI_TOPICS = {"ai_compute", "ai_products"}


def ai_atom_weights(atoms):
    """Preserve AI evidence from mixed atoms with repeated training-block mentions."""
    eligible = atoms.topic.isin(AI_TOPICS) | atoms.top20_ai.ge(5)
    return (atoms.top20_ai / atoms.top20_count.clip(lower=1)).where(eligible, 0).to_numpy()
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|[\r\n]+")
METRIC = re.compile(r"(?:\$\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:%|percent|basis points|bps|"
                    r"million|billion|thousand|customers?|users?|clients?|units?|gpus?|megawatts?|"
                    r"hours?|transactions?|deployments?|sites?|servers?)\b|\b\d[\d,.]*\s*%)", re.I)
EXECUTION = re.compile(r"\b(?:deploy\w*|deliver\w*|launch\w*|customers?|clients?|users?|"
                       r"production|capacity|revenue|sales|orders?|bookings|adopt\w*|savings|"
                       r"invest\w*|throughput|performance|usage|demand|trained|operat\w*)\b", re.I)
WORD = re.compile(r"[A-Za-z]+")
LM_URL = "https://raw.githubusercontent.com/Microkiller/Dic/master/Loughran-McDonald_MasterDictionary_1993-2021.csv"


def lexicon(offline):
    target = CACHE / "loughran_mcdonald.csv"
    if offline and not target.exists():
        raise FileNotFoundError(f"Missing cached Loughran–McDonald dictionary: {target}")
    legacy("03_fetch_market").download(LM_URL, target)
    frame = pd.read_csv(target)
    return {category: set(frame.loc[frame[category].between(1, 2021), "Word"])
            for category in ("Positive", "Negative", "Uncertainty", "Constraining")}


def turn_features(allowed, lm):
    records = {}
    raw = ROOT / "data/raw/transcripts_2021_2025.parquet"
    for batch in pq.ParquetFile(raw).iter_batches(
            columns=["symbol", "fiscal_year", "fiscal_quarter", "turns"], batch_size=64):
        for row in batch.to_pylist():
            key = f"{(row['symbol'] or '').strip().upper()}:{row['fiscal_year']}Q{row['fiscal_quarter']}"
            if key not in allowed:
                continue
            roles = {"prepared": [], "qa": [], "analyst": [], "response": []}
            current_probe = False
            confirmed = 0
            for turn in row["turns"] or []:
                content = (turn["text"] or "").strip()
                if not content:
                    continue
                role = turn["role"]
                if turn["section"] == "prepared" and role == "management":
                    roles["prepared"].append(content)
                if turn["section"] != "qa" or role == "operator":
                    continue
                roles["qa"].append(content)
                if role == "analyst":
                    roles["analyst"].append(content)
                    current_probe = bool(AI.search(content))
                elif role == "management":
                    roles["response"].append(content)
                    if current_probe and AI.search(content):
                        confirmed += 1
                        current_probe = False
            report = {"confirmed_ai_answers": confirmed}
            for name, turns in roles.items():
                sentences = [s for turn in turns for s in SENTENCE.split(turn) if s.strip()]
                words = Counter(WORD.findall(" ".join(turns).upper()))
                count = max(1, words.total())
                matches = [s for s in sentences if AI.search(s)]
                quantified = sum(bool(METRIC.search(s) and EXECUTION.search(s)) for s in matches)
                report[f"b1_ai_{name}"] = 1000 * sum(len(AI.findall(s)) for s in sentences) / count
                report[f"ai_sentences_{name}"] = len(matches)
                report[f"all_sentences_{name}"] = len(sentences)
                report[f"quantified_{name}"] = quantified / max(1, len(matches))
                report[f"quantified_all_{name}"] = quantified / max(1, len(sentences))
                for category, dictionary in lm.items():
                    report[f"b1_{category.lower()}_{name}"] = 1000 * sum(
                        words[word] for word in words.keys() & dictionary) / count
            report["analyst_probing"] = 100 * sum(
                bool(AI.search(turn) and ("?" in turn or re.search(r"\b(?:how|what|when|why|could|can you)\b", turn, re.I)))
                for turn in roles["analyst"]) / max(1, len(roles["analyst"]))
            records[key] = report
    return pd.DataFrame.from_dict(records, orient="index").rename_axis("event_id").reset_index()


class TopK:
    """A linear encoder with positive top-k codes and unit-norm learned decoder."""

    def __init__(self, width, k, dimensions):
        rng = np.random.default_rng(SEED + width)
        self.decoder = rng.normal(size=(width, dimensions)).astype(np.float32)
        self.decoder /= np.linalg.norm(self.decoder, axis=1, keepdims=True)
        self.encoder = np.ascontiguousarray(self.decoder.T)
        self.bias = np.zeros(width, dtype=np.float32)
        self.k = k

    @staticmethod
    def select(values, k):
        indices = np.argpartition(values, -k, axis=1)[:, -k:]
        out = np.zeros_like(values)
        np.put_along_axis(out, indices, np.maximum(0, np.take_along_axis(values, indices, 1)), 1)
        return out

    def transform(self, x):
        return self.select(x @ self.encoder + self.bias, self.k)

    def fit(self, x, epochs):
        rng = np.random.default_rng(SEED)
        params = (self.encoder, self.bias, self.decoder)
        moments = [np.zeros_like(p) for p in params]
        squared = [np.zeros_like(p) for p in params]
        age = np.zeros(len(self.bias), dtype=int)
        step = 0
        for _ in range(epochs):
            for rows in np.array_split(rng.permutation(len(x)), max(1, len(x) // 512)):
                batch = x[rows]
                raw = batch @ self.encoder + self.bias
                code = self.select(raw, self.k)
                age += 1
                age[(code > 0).any(axis=0)] = 0
                error = (code @ self.decoder - batch) / len(batch)
                delta = (error @ self.decoder.T) * (code > 0)
                decoder_grad = code.T @ error
                dead = np.flatnonzero(age >= 48)
                if len(dead):
                    extra = self.select(raw[:, dead], min(self.k, len(dead)))
                    aux_error = .10 * (extra @ self.decoder[dead] + error * len(batch)) / len(batch)
                    delta[:, dead] += (aux_error @ self.decoder[dead].T) * (extra > 0)
                    decoder_grad[dead] += extra.T @ aux_error
                step += 1
                for weight, m, v, grad in zip(params, moments, squared,
                                              (batch.T @ delta, delta.sum(axis=0), decoder_grad)):
                    m *= .9
                    m += .1 * grad
                    v *= .999
                    v += .001 * grad ** 2
                    weight -= .002 * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-7)
                self.decoder /= np.maximum(1e-8, np.linalg.norm(self.decoder, axis=1, keepdims=True))
        return self


def top_signed(code):
    nonzero = np.flatnonzero(np.abs(code) > 1e-6)
    return nonzero[top_blocks(np.abs(code[nonzero]))]


def atom_audit(codes, inputs, offsets, meta, decode, events, label, keep=False):
    reports, records = [], []
    for j, column in enumerate(codes.T):
        hits = top_signed(column)
        blocks = [decode(int(i)) for i in offsets[hits]]
        vote = {name: sum(bool(pattern.search(block)) for block in blocks) for name, pattern in TOPICS.items()}
        prototype = np.zeros(len(TOPICS))
        if len(hits) > 1:
            vectors = inputs[hits]
            vectors = vectors / np.maximum(1e-8, np.linalg.norm(vectors, axis=1, keepdims=True))
            similarity = vectors @ vectors.T
            coherence = (similarity.sum() - len(hits)) / (len(hits) * (len(hits) - 1))
            center = vectors.mean(axis=0)
            for i, pattern in enumerate(TOPICS.values()):
                matches = np.asarray([bool(pattern.search(block)) for block in blocks])
                if matches.any():
                    target = vectors[matches].mean(axis=0)
                    prototype[i] = (target @ center) / max(1e-8, np.linalg.norm(target) * np.linalg.norm(center))
        else:
            coherence = np.nan
        names = list(vote)
        index = np.argmax(np.asarray(list(vote.values())) * np.maximum(prototype, 0))
        topic = names[index] if vote[names[index]] >= 3 and prototype[index] >= .20 else "unclassified"
        ai_hits = sum(bool(AI.search(block)) for block in blocks)
        keywords = ""
        if keep and blocks:
            tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
            try:
                scores = np.asarray(tfidf.fit_transform(blocks).mean(0)).ravel()
                keywords = ", ".join(tfidf.get_feature_names_out()[np.argsort(-scores)[:12]])
            except ValueError:
                pass
        reports.append({"representation": label, "atom": j, "topic": topic,
                        "topic_hits": vote.get(topic, 0), "top20_count": len(hits),
                        "top20_ai": ai_hits, "cosine_coherence": coherence,
                        "prototype_cosine": prototype[index] if topic != "unclassified" else np.nan,
                        "keywords": keywords})
        if keep:
            for rank, (activation, offset, block) in enumerate(zip(column[hits], offsets[hits], blocks), 1):
                owner = meta["owner"][offset]
                records.append({"representation": label, "atom": j, "rank": rank,
                                "event_id": events.event_id.iat[owner // 2], "side": ("prepared", "qa")[owner % 2],
                                "activation": activation, "start_token": meta["start"][offset],
                                "end_token": meta["end"][offset], "text": block})
    return pd.DataFrame(reports), pd.DataFrame(records)


def aggregate(codes, owners, count):
    values = np.zeros((count * 2, codes.shape[1]), dtype=np.float32)
    np.add.at(values, owners, codes)
    values /= np.maximum(1, np.bincount(owners, minlength=count * 2))[:, None]
    return values.reshape(count, 2, -1)


def describe(label, val, recon, raw_val, reference, codes, all_events, events, audit, k, fit_rows, fit_cutoff):
    r2 = 1 - np.sum((raw_val - recon) ** 2) / np.sum((raw_val - reference) ** 2)
    eval_events = events.call_date.ge(BENCHMARK_CUTOFF).to_numpy()
    length = np.log1p(events.prepared_words.to_numpy()[eval_events])
    strength = np.linalg.norm(all_events[eval_events, 0], axis=1)
    industry = pd.get_dummies(events.sector.fillna("Unknown"), dtype=float).to_numpy()[eval_events]
    event_codes = all_events[eval_events, 0]
    # Descriptive variance share on the held-out documents.
    within = industry @ np.linalg.lstsq(industry, event_codes, rcond=None)[0]
    denom = np.square(event_codes - event_codes.mean(0)).sum()
    return {"model": label, "width": codes.shape[1], "top_k": k, "fit_rows": fit_rows,
            "fit_cutoff_exclusive": fit_cutoff, "eval_events": int(eval_events.sum()), "eval_vectors": len(val),
            "r2_original_space": r2, "active_coverage": (np.abs(codes) > 1e-6).any(0).mean(),
            "nonzero_share": (np.abs(codes) > 1e-6).mean(),
            "coherence": audit.cosine_coherence.mean(), "prototype_cosine": audit.prototype_cosine.mean(),
            "length_corr": np.corrcoef(length, strength)[0, 1],
            "log_chunks_corr": np.corrcoef(np.log1p(events.chunks_prepared.to_numpy()[eval_events]), strength)[0, 1],
            "industry_r2": 1 - np.square(event_codes - within).sum() / denom}


def run(args, scratch):
    manifest = json.loads((GPU / "gpu_run.json").read_text())
    events = pd.read_parquet(GPU / "aligned_events.parquet")
    sections = GPU / "transcript_sections.parquet"
    if not events.event_id.equals(pd.read_parquet(sections, columns=["event_id"]).event_id):
        raise ValueError("GPU sections are not in BGE order")
    with np.load(GPU / "embeddings_bge.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["event_id"], events.event_id):
            raise ValueError("BGE event order mismatch")
        doc = np.stack([archive["mgmt"], archive["qa"]], axis=1)
        events["chunks_prepared"] = archive["mgmt_chunk_count"]
        events["chunks_qa"] = archive["qa_chunk_count"]
    vectors, meta = chunks(manifest, scratch)
    decode = document_decoder(manifest, sections, meta, scratch)
    owners = meta["owner"]
    rng = np.random.default_rng(SEED)
    date = events.call_date.to_numpy()[owners // 2]
    valid = np.flatnonzero(date >= BENCHMARK_CUTOFF.to_datetime64())
    valid = rng.choice(valid, min(len(valid), 10000), replace=False)
    raw_val = vectors[valid].astype(np.float32)
    keys = events[["event_id"]].merge(turn_features(set(events.event_id), lexicon(args.offline)),
                                      how="left", validate="one_to_one")
    if keys.b1_ai_prepared.isna().any():
        raise ValueError("Role-level evidence does not cover the GPU handoff")
    keys = keys.join(events[["chunks_prepared", "chunks_qa"]])
    output, metrics, audits, texts, states = {}, [], [], [], {}
    b1 = np.stack([keys.filter(regex=rf"^b1_.*_{side}$").to_numpy()
                   for side in ("prepared", "qa")], axis=1)
    output["B1"] = b1
    def lexical_report():
        """Evaluate fixed dictionary concepts on the same held-out BGE blocks."""
        categories = lexicon(args.offline)
        base = ["ai", *[name.lower() for name in categories]]
        cache = {}

        def encode(positions):
            for i in positions:
                if i not in cache:
                    block = decode(int(i))
                    words = Counter(WORD.findall(block.upper()))
                    n = max(1, words.total())
                    cache[i] = [len(AI.findall(block)) / n, *[
                        sum(words[w] for w in words.keys() & term_list) / n
                        for term_list in categories.values()]]
            return np.asarray([cache[i] for i in positions])

        fitting = np.flatnonzero(date < BENCHMARK_CUTOFF.to_datetime64())
        fitting = rng.choice(fitting, min(len(fitting), 5000), replace=False)
        fit_codes = encode(fitting)
        val_codes = encode(valid)
        observed = raw_val
        ref = vectors[fitting].astype(np.float32)
        from sklearn.linear_model import Ridge
        mapping = Ridge(alpha=.01).fit(fit_codes, ref)
        audit, _ = atom_audit(val_codes, observed, valid, meta, decode, events, "B1")
        row = describe("B1", observed, mapping.predict(val_codes), observed, ref.mean(0),
                       val_codes, b1, events, audit, np.nan, len(fitting), BENCHMARK_CUTOFF)
        row["reconstruction_protocol"] = "train-only linear map from dictionary counts"
        row["width"] = len(base)
        return row
    b1_eval = events.call_date.ge(BENCHMARK_CUTOFF).to_numpy()
    # Dictionary units have no native embedding decoder. Use a held-out linear probe.
    metrics.append(lexical_report())
    fit_docs = events.call_date.lt(BENCHMARK_CUTOFF).to_numpy()
    valid_docs = ~fit_docs
    for name, model in [("B2_dense", PCA(20, svd_solver="randomized", random_state=SEED)),
                        ("B2", SparsePCA(n_components=20, alpha=1, max_iter=20,
                                         random_state=SEED, n_jobs=1))]:
        training = doc[fit_docs].reshape(-1, 768)
        model.fit(training)
        codes = model.transform(doc.reshape(-1, 768)).reshape(len(events), 2, -1)
        output[name] = codes
        block_code = model.transform(raw_val)
        eval_doc = doc[valid_docs].reshape(-1, 768)
        eval_codes = codes[valid_docs].reshape(-1, codes.shape[-1])
        audit, _ = atom_audit(block_code, raw_val, valid, meta, decode, events, name)
        report = describe(name, eval_doc, eval_codes @ model.components_ + model.mean_,
                          eval_doc, model.mean_, eval_codes, codes, events, audit, np.nan,
                          len(training), BENCHMARK_CUTOFF)
        report["reconstruction_protocol"] = "document unit"
        report["r2_common_block_space"] = 1 - np.square(
            raw_val - (block_code @ model.components_ + model.mean_)).sum() / np.square(
                raw_val - model.mean_).sum()
        metrics.append(report)
    fit_rows = np.flatnonzero(date < BENCHMARK_CUTOFF.to_datetime64())
    fit_rows = rng.choice(fit_rows, min(args.fit_blocks, len(fit_rows)), replace=False)
    train = vectors[fit_rows].astype(np.float32)
    center = train.mean(0)
    dictionary = fit_dictionary(train - center, 20, 3)
    codes = np.vstack([dictionary.transform(vectors[i:i + 8192] - center)
                       for i in range(0, len(vectors), 8192)])
    agg = aggregate(codes, owners, len(events))
    output["B3"] = agg
    audit, _ = atom_audit(codes[valid], raw_val, valid, meta, decode, events, "B3")
    metrics.append(describe("B3", raw_val, codes[valid] @ dictionary.components_ + center,
                            raw_val, center, codes[valid], agg, events, audit, np.nan, len(train), BENCHMARK_CUTOFF))
    evidence = [np.corrcoef(codes[fit_rows, i], meta["ai"][fit_rows])[0, 1] for i in range(20)]
    chosen = int(np.nanargmax(np.abs(evidence)))
    old_ai = np.maximum(0, np.sign(evidence[chosen]) * codes[:, chosen])
    old_threshold = np.quantile(old_ai[fit_rows], .90)
    old_fraction = aggregate((old_ai > old_threshold).astype("float32")[:, None], owners, len(events))
    keys["b3_ai_share_prepared"] = old_fraction[:, 0, 0]
    keys["b3_ai_share_qa"] = old_fraction[:, 1, 0]
    metrics[-1]["ai_share_zero_fraction_prepared"] = (old_fraction[b1_eval, 0, 0] == 0).mean()
    metrics[-1]["dictionary_threshold"] = old_threshold
    states.update(b3_center=center, b3_dictionary=dictionary.components_)
    for label, cutoff, grid in [
        ("B4", BENCHMARK_CUTOFF, [(w, k) for w in (64, 128, 256) for k in (6, 8, 12)]),
        ("B5", ENCODER_CUTOFF, [(128, 8)]),
    ]:
        indices = np.flatnonzero(date < cutoff.to_datetime64())
        n_fit = min(args.fit_blocks, len(indices))
        indices = rng.choice(indices, n_fit, replace=False)
        training = vectors[indices].astype(np.float32)
        pca = PCA(48, svd_solver="randomized", random_state=SEED).fit(training)
        projected = np.vstack([pca.transform(vectors[i:i + 16384].astype(np.float32))
                               for i in range(0, len(vectors), 16384)])
        scale = np.sqrt(np.square(projected[indices]).mean())
        projected /= scale
        for width, k in grid:
            name = label if (width, k) == (128, 8) else f"{label}_{width}_{k}"
            model = TopK(width, k, projected.shape[1]).fit(projected[indices], args.epochs)
            codes = model.transform(projected)
            all_events = aggregate(codes, owners, len(events))
            output[name] = all_events
            keep = name in {"B4", "B5"}
            audit, excerpts = atom_audit(codes[valid], projected[valid], valid, meta, decode, events, name)
            metrics.append(describe(name, projected[valid],
                                    pca.inverse_transform(codes[valid] @ model.decoder * scale),
                                    raw_val, pca.mean_, codes[valid], all_events, events, audit,
                                    k, n_fit, cutoff))
            if not keep:
                continue
            atoms, excerpts = atom_audit(codes[indices], projected[indices], indices, meta,
                                        decode, events, name, keep=True)
            if name == "B5":
                ai_atoms = ai_atom_weights(atoms) > 0
                if not ai_atoms.any():
                    raise ValueError("No AI atoms supported by training-only excerpts")
                metrics[-1]["ai_share_zero_fraction_prepared"] = (
                    all_events[b1_eval, 0, :][:, ai_atoms].sum(1) == 0).mean()
            atoms["ai_weight"] = ai_atom_weights(atoms)
            audits.append(atoms)
            texts.append(excerpts)
            states.update({f"{name}_{key}": value for key, value in
                           {"encoder": model.encoder, "bias": model.bias, "decoder": model.decoder,
                            "pca": pca.components_, "center": pca.mean_, "scale": scale,
                            "cutoff": np.datetime64(cutoff)}.items()})
            print(f"{name}: PCA(48) -> TopK({width},{k}), {n_fit:,} fit blocks", flush=True)
    TABLE.mkdir(parents=True, exist_ok=True)
    save_table(pd.DataFrame(metrics), "representation_comparison")
    save_table(pd.concat(audits), "narrative_atoms")
    atomic_parquet(pd.concat(texts, ignore_index=True), TABLE / "atom_top20_text.parquet")
    np.savez_compressed(OUT / "narrative_dictionary.npz", **states)
    np.savez_compressed(OUT / "representations.npz", event_id=events.event_id.to_numpy(dtype=str), **output)
    atomic_parquet(keys, OUT / "narrative_features.parquet")
    print(f"Formation: {len(events):,} calls, {len(vectors):,} BGE blocks, {len(output)} representations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fit-blocks", type=int, default=36000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="narrative-sae-") as folder, threadpool_limits(limits=args.threads):
        run(args, Path(folder))


if __name__ == "__main__":
    main()

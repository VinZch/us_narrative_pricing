"""Matched prepared-speech indicators and audits of within-issuer change."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyhdfe

from cpu_events import GPU, ROOT
from narrative.economic_taxonomy import TOPICS
from rebuild_common import ENCODER_CUTOFF, SEED, legacy


FORM = legacy("04_sparse_narrative_sae")
TARGETS = ("keyword", "sae")
PROXIES = ("broad_keyword", "semantic_only", "rule_adoption", "rule_opportunity",
           "rule_risk", "rule_quantified", "log_sentences", "sae_other")


def indicators(rebuild, semantic):
    audit = pd.read_parquet(rebuild / "events_audit.parquet")
    measures = pd.read_parquet(semantic / "event_measurements.parquet")
    candidates = pd.read_parquet(semantic / "ai_candidates.parquet",
                                 columns=["event_id", "role", "retrieval", "text"])
    prepared = candidates.loc[candidates.role.eq("prepared") & candidates.retrieval.eq("dictionary")]
    explicit = prepared.text.str.contains(TOPICS["genai"]) | prepared.text.str.contains(TOPICS["traditional_ai"])
    narrow = prepared.loc[explicit].groupby("event_id").size().rename("narrow_sentences")
    atoms = pd.read_csv(rebuild / "tables/narrative_atoms.csv").query("representation == 'B5'").sort_values("atom")
    weights = FORM.ai_atom_weights(atoms)
    with np.load(rebuild / "representations.npz", allow_pickle=False) as states:
        ids, codes = states["event_id"], states["B5"]
    if not np.array_equal(atoms.atom, np.arange(codes.shape[-1])) or not np.any(weights):
        raise ValueError("B5 weights must identify the frozen SAE atoms in encoder order")
    aligned = pd.DataFrame({"event_id": ids, "sae": codes[:, 0] @ weights,
                            "sae_other": np.linalg.norm(codes[:, 0, weights == 0], axis=1)})
    frame = audit.loc[audit["filter"].eq("kept")].merge(
        measures, on="event_id", how="left", validate="one_to_one").merge(
        aligned, on="event_id", how="left", validate="one_to_one").join(narrow, on="event_id")
    if frame[["sae", "prepared_sentences", "issuer_id"]].isna().any().any():
        raise ValueError("A retained call is missing a measurement")
    if frame.duplicated(["issuer_id", "local_call_date"]).any():
        raise ValueError("The issuer history contains duplicate dates")
    counts = frame.narrow_sentences.fillna(0)
    if counts.gt(frame.prepared_dictionary).any():
        raise ValueError("Explicit keyword hits must be a subset of the broad dictionary")
    denominator = frame.prepared_sentences.where(frame.prepared_sentences > 0)
    frame["keyword"] = 1000 * counts / denominator
    for key, source in [("broad_keyword", "dictionary"), ("semantic_only", "semantic_only"),
                        ("rule_adoption", "adoption"), ("rule_opportunity", "opportunity"),
                        ("rule_risk", "risk"), ("rule_quantified", "evidence")]:
        frame[key] = 1000 * frame[f"prepared_{source}"] / denominator
    frame["log_sentences"] = np.log(denominator)
    frame["industry"] = ("SIC:" + frame.sic2).where(frame.sic2.str.fullmatch(r"\d{1,2}"),
                                                   "Sector:" + frame.sector)
    frame["industry_quarter"] = frame.industry + "/" + frame.quarter
    frame = frame.sort_values(["local_call_date", "event_id"]).reset_index(drop=True)
    return frame, atoms, codes[:, 0], pd.Index(ids)


def measurement_diagnostics(frame, atoms, codes, ids):
    names = [*TARGETS, *PROXIES]
    data = frame.loc[frame.local_call_date.ge(ENCODER_CUTOFF)].dropna(subset=names).copy()
    data = data.loc[data.groupby("issuer_id").event_id.transform("size").ge(2)]
    groups = data.groupby("issuer_id")
    levels = data[names].to_numpy()
    means = groups[names].transform("mean")
    ids_fe = data[["issuer_id", "industry_quarter"]].apply(lambda s: pd.factorize(s)[0])
    demean = pyhdfe.create(ids_fe.to_numpy(), drop_singletons=False)
    fiscal = 4 * data.fiscal_year + data.fiscal_quarter
    consecutive = (fiscal - fiscal.groupby(data.issuer_id).shift()).eq(1)
    consecutive &= groups.local_call_date.diff().dt.days.between(45, 150)
    change = groups[names].diff().loc[consecutive]
    panels = {
        "pooled_levels": data[names],
        "between_issuer_means": groups[names].mean(),
        "within_issuer": data[names] - means,
        "within_issuer_industry_quarter": pd.DataFrame(demean.residualize(levels), columns=names),
        "consecutive_fiscal_quarter_change": change,
    }
    rows = []
    for name, values in panels.items():
        for target, other in [("keyword", "sae"),
                              *((target, other) for target in TARGETS for other in PROXIES)]:
            rows.append({"comparison": name, "measure": target, "other": other, "n": len(values),
                         "pearson": values[target].corr(values[other]),
                         "spearman": values[target].corr(values[other], method="spearman")})
    share = (data[names] - means).pow(2).sum() / (data[names] - data[names].mean()).pow(2).sum()
    summary = pd.DataFrame({"mean": data[names].mean(), "sd": data[names].std(ddof=0),
                            "zero_share": data[names].eq(0).mean(), "within_variance_share": share})
    active = atoms.loc[atoms.ai_weight.gt(0)].copy()
    quarters = data.groupby("quarter", sort=True)
    contribution = data[["quarter", "issuer_id"]].copy()
    for atom in active.itertuples():
        contribution[f"atom_{atom.atom}"] = codes[ids.get_indexer(data.event_id), atom.atom] * atom.ai_weight
    atom_cols = contribution.columns[2:]
    atom_changes = contribution.groupby("issuer_id")[list(atom_cols)].diff().loc[change.index]
    active["mean_contribution"] = contribution[atom_cols].mean().to_numpy()
    active["mean_abs_quarter_change"] = atom_changes.abs().mean().to_numpy()
    active["correlation_atom_change_keyword_change"] = atom_changes.apply(
        lambda s: s.corr(change.keyword)).to_numpy()
    quarter_summary = quarters.agg(n=("event_id", "size"), issuers=("issuer_id", "nunique"))
    quarter_summary = quarter_summary.join(quarters[names].mean())
    pairs = data[["event_id", "issuer_id", "symbol", "local_call_date", "quarter"]].copy()
    pairs["prior_event_id"] = groups.event_id.shift()
    pairs = pairs.join(change[list(TARGETS)].add_prefix("delta_")).loc[change.index]
    return {"indicator_summary": summary.rename_axis("measure").reset_index(),
            "indicator_correlations": pd.DataFrame(rows), "indicator_quarters": quarter_summary.reset_index(),
            "sae_atom_audit": active}, pairs


def sample_changes(pairs):
    """Stratify diagnostic pairs by disagreement, without estimating label accuracy."""
    data = pairs.copy()
    keyword, sae = data.delta_keyword, data.delta_sae
    large_k, large_s = keyword.abs().quantile(.85), sae.abs().quantile(.85)
    strata = {
        "both_increase": (keyword.ge(large_k) & sae.ge(large_s)),
        "both_decrease": (keyword.le(-large_k) & sae.le(-large_s)),
        "sae_rises_keyword_flat": (keyword.eq(0) & sae.ge(large_s)),
        "keyword_rises_sae_flat": (keyword.ge(large_k) & sae.abs().le(sae.abs().quantile(.35))),
        "opposite_direction": (keyword * sae < 0) & (keyword.abs().ge(large_k) | sae.abs().ge(large_s)),
    }
    parts, used = [], set()
    rng = np.random.default_rng(SEED)
    for name, mask in strata.items():
        eligible = data.loc[mask & ~data.issuer_id.isin(used)]
        eligible = eligible.sample(frac=1, random_state=rng).drop_duplicates("issuer_id")
        block = eligible.head(4).assign(stratum=name, eligible_pairs=int(mask.sum()))
        parts.append(block)
        used.update(block.issuer_id)
    selected = pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)
    return selected.assign(pair_id=lambda x: [f"P{i:02}" for i in range(1, len(x) + 1)])


def change_excerpts(pairs, rebuild, atoms, events, scratch):
    """Retrieve the highest SAE and lexical blocks from both calls in each pair."""
    manifest = json.loads((GPU / "gpu_run.json").read_text())
    sections = GPU / "transcript_sections.parquet"
    ids = pd.Index(pd.read_parquet(sections, columns=["event_id"]).event_id)
    if not ids.equals(pd.Index(pd.read_parquet(GPU / "aligned_events.parquet", columns=["event_id"]).event_id)):
        raise ValueError("GPU event and section orders differ")
    wanted = ids.get_indexer(pd.unique(pairs[["event_id", "prior_event_id"]].to_numpy().ravel()))
    if (wanted < 0).any():
        raise ValueError("Change-pair event is absent from the GPU handoff")
    wanted = set(wanted)
    if not (ROOT / "data/cache/bge-tokenizer/tokenizer.json").is_file():
        raise FileNotFoundError("The block audit requires the cached BGE tokenizer")
    weights = FORM.ai_atom_weights(atoms.sort_values("atom"))
    k = 8
    with np.load(rebuild / "narrative_dictionary.npz", allow_pickle=False) as z:
        if z["B5_cutoff"] != ENCODER_CUTOFF.to_datetime64():
            raise ValueError("Unexpected B5 encoder cutoff")
        center, pca, scale, encoder, bias = (z[f"B5_{key}"] for key in ("center", "pca", "scale", "encoder", "bias"))
    offset, chunks, metadata = 0, [], []
    for name in manifest["chunk_shards"]:
        with np.load(GPU / name, allow_pickle=False) as z:
            current = z["event_id"]
            if not np.array_equal(ids[offset:offset + len(current)], current):
                raise ValueError("GPU chunk shard event order mismatch")
            owners = z["chunk_section_index"] + 2 * offset
            keep = (owners % 2 == 0) & np.isin(owners // 2, list(wanted))
            if keep.any():
                vectors = z["chunk_vectors"][keep].astype(np.float32)
                values = ((vectors - center) @ pca.T / scale) @ encoder + bias
                chunks.extend(FORM.TopK.select(values, k) @ weights)
                metadata.extend(zip(owners[keep], z["chunk_start_token"][keep], z["chunk_end_token"][keep]))
            offset += len(current)
    meta = dict(zip(("owner", "start", "end"), np.asarray(metadata).T))
    decode = FORM.document_decoder(manifest, sections, meta, scratch)
    blocks = pd.DataFrame(meta).assign(activation=chunks)
    blocks["event_id"] = ids.take(blocks.owner // 2)
    recovered = blocks.groupby("event_id").activation.mean()
    frozen = events.set_index("event_id").sae.reindex(recovered.index)
    if len(recovered) != len(wanted) or not np.allclose(recovered, frozen, atol=1e-5):
        raise ValueError("Reconstructed block activations disagree with the frozen event scores")
    blocks["text"] = [decode(i) for i in blocks.index]
    blocks["keyword_hits"] = blocks.text.map(
        lambda text: sum(len(TOPICS[key].findall(text)) for key in ("genai", "traditional_ai")))
    leaders = {}
    for event, group in blocks.groupby("event_id"):
        strongest = group.activation.idxmax()
        lexical = group.loc[group.keyword_hits.gt(0), "keyword_hits"]
        leaders[event] = [strongest] if lexical.empty else sorted({strongest, lexical.idxmax()})
    rows, key = [], []
    for row in pairs.itertuples():
        for side, event in [("prior", row.prior_event_id), ("current", row.event_id)]:
            # Text in chronological document order, with ranks and scores stored separately.
            for i, index in enumerate(leaders[event], 1):
                record = blocks.loc[index]
                rows.append({"pair_id": row.pair_id, "call": side, "excerpt": i,
                             "symbol": row.symbol, "text": record.text,
                             "human_change_note": ""})
                key.append({"pair_id": row.pair_id, "call": side, "excerpt": i, "event_id": event,
                            "start_token": record.start, "end_token": record.end,
                            "activation": record.activation, "keyword_hits": record.keyword_hits})
    return pd.DataFrame(rows), pd.DataFrame(key)

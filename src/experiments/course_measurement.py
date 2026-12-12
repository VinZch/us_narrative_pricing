"""E1 measurement checks, case evidence, and human review packets."""

from hashlib import sha256
import re

import numpy as np
import pandas as pd

from cpu_events import GPU
from narrative.economic_taxonomy import TOPICS
from rebuild_common import SEED

NARROW = re.compile("|".join(TOPICS[k].pattern for k in ("genai", "traditional_ai")), re.I)
BOUNDARY = (r"copilots?", r"predictive (?:analytics|models?)", r"foundation models?")
sensitive_pattern = NARROW.pattern
for term in BOUNDARY:
    sensitive_pattern = sensitive_pattern.replace("|" + term, "")
SENSITIVE = re.compile(sensitive_pattern, re.I)
LABEL = ["is_ai", "topic", "opportunity", "adoption", "risk", "stage", "direction", "evidence", "timing"]
BLIND = ["review_id", "event_id", "role", "text", "before", "after"]


def measurement(events, codes, code_ids, rebuild, semantic, baseline, annotation, qa, output):
    candidates = pd.read_parquet(semantic / "ai_candidates.parquet")
    candidates = candidates.loc[candidates.event_id.isin(events.event_id)].copy()
    candidates["narrow"] = candidates.text.str.contains(NARROW)
    candidates["sensitive"] = candidates.text.str.contains(SENSITIVE)
    # The broad retrieval is the candidate superset used by the frozen score.
    hits = candidates.loc[candidates.retrieval.eq("dictionary")]
    counts = hits.groupby(["event_id", "role"])[["narrow", "sensitive"]].sum()
    rows = []
    for role in ("prepared", "analyst", "response"):
        data = events[["event_id", "quarter", f"{role}_sentences", f"{role}_dictionary"]].set_index("event_id")
        data.columns = ["quarter", "sentences", "broad"]
        data = data.join(counts.xs(role, level="role")).fillna({"narrow": 0, "sensitive": 0})
        data["absent_role"] = data.sentences.eq(0)
        data["hit"] = data.narrow.gt(0)
        data["hit_sensitivity"] = data.sensitive.gt(0)
        for period, sample in [("all", data), *data.groupby("quarter")]:
            row = {"role": role, "period": period, "calls": len(sample),
                   **sample.drop(columns="quarter").sum().to_dict()}
            for col in ("narrow", "sensitive", "broad"):
                row[col + "_per_1000"] = 1000 * row[col] / row["sentences"]
            rows.append(row)
    expected = hits.loc[hits.role.eq("prepared")].groupby("event_id").narrow.sum()
    assert np.allclose(events.keyword.fillna(0), events.event_id.map(expected).fillna(0)
                       * 1000 / events.prepared_sentences.clip(lower=1))
    audit = pd.read_csv(baseline / "tables/sae_atom_audit.csv")
    excerpts = pd.read_parquet(rebuild / "tables/atom_top20_text.parquet").query(
        "representation == 'B5' and atom in [2, 7, 46, 47]").copy()
    excerpts["narrow"] = excerpts.text.str.contains(NARROW)
    excerpts = excerpts.merge(audit[["atom", "ai_weight", "topic"]], on="atom", validate="many_to_one")
    pairs = pd.read_csv(baseline / "change_pair_keys.csv").query("pair_id in ['P05', 'P10']")
    cases = pd.read_csv(baseline / "change_excerpts_blind.csv").merge(
        pd.read_csv(baseline / "change_excerpt_keys.csv"), on=["pair_id", "call", "excerpt"], validate="one_to_one")
    cases = cases.loc[cases.pair_id.isin(pairs.pair_id)].merge(
        pairs[["pair_id", "delta_keyword", "delta_sae"]], on="pair_id", validate="many_to_one")
    cases = cases.join(events.set_index("event_id")[["local_call_date", "keyword", "sae"]], on="event_id")
    atom_ids = audit.atom.astype(int).to_numpy()
    contribution = codes[code_ids.get_indexer(cases.event_id)][:, atom_ids] * audit.ai_weight.to_numpy()
    cases["top_weighted_atom"] = atom_ids[contribution.argmax(axis=1)]
    cases["top_atom_contribution"] = contribution.max(axis=1)
    cases["case_reading"] = cases.pair_id.map({
        "P05": "PTC；显式 AI 提及增加，技术和产品语境的块激活亦增加。",
        "P10": "Super Micro；技术叙事转向芯片、平台和基础设施，语义上升而窄词典下降。",
    })
    coverage = human_packets(candidates, annotation, qa, output)
    return {"measurement_by_role": pd.DataFrame(rows), "atom_examples": excerpts,
            "within_issuer_cases": cases, "human_support": coverage,
            "dictionary_rules": pd.DataFrame([{"rule": "frozen_narrow", "regex": NARROW.pattern},
                                              {"rule": "remove_ambiguous", "regex": SENSITIVE.pattern},
                                              {"rule": "broad", "regex": "|".join(x.pattern for x in TOPICS.values())}])}


def human_packets(candidates, annotation, qa, output):
    context = pd.read_parquet(annotation / "sentence_context.parquet")
    previous = pd.read_csv(annotation / "待人工裁决_句子.csv")
    audit = previous.loc[previous.independent_human_audit].drop(columns=["text", "before", "after", "role"])
    current = context.merge(audit, on=["example_id", "annotation_split"], validate="one_to_one")
    assert current.role.value_counts().to_dict() == {"response": 49, "prepared": 46, "analyst": 19}
    develop = context.query("annotation_split == 'development'").sample(20, random_state=SEED)
    clean = candidates.loc[candidates.role.eq("prepared") & ~candidates.issuer_id.isin(context.issuer_id)].copy()
    clean["review_stratum"] = np.select([clean.narrow, clean.retrieval.eq("semantic_only")],
                                        ["narrow_hit", "semantic_only"], default="background")
    supplemental = []
    for key in ("narrow_hit", "semantic_only", "background"):
        population = clean.loc[clean.review_stratum.eq(key)]
        sample = population.sample(36, random_state=SEED)
        supplemental.append(sample.assign(eligible_rows=len(population), inclusion_probability=36 / len(population)))
    supplement = pd.concat(supplemental, ignore_index=True)
    current["review_stratum"] = current.role + "/" + current.sampling_stratum
    evaluation = pd.concat([current.assign(review_batch="original_114"),
                            supplement.assign(review_batch="supplement_prepared")], ignore_index=True)
    assert evaluation.example_id.is_unique and develop.example_id.is_unique
    for sample in (evaluation, develop):
        sample["review_id"] = sample.example_id.map(lambda x: sha256(("course-e1/" + str(x)).encode()).hexdigest()[:16])
    path = output / "review"
    path.mkdir(exist_ok=True)
    for name, frame in [("development_20", develop), ("reviewer_a", evaluation),
                        ("reviewer_b", evaluation.groupby(["review_batch", "review_stratum"])
                         .sample(frac=.30, random_state=SEED))]:
        plate = frame.reindex(columns=BLIND).sample(frac=1, random_state=SEED)
        assert plate.review_id.is_unique
        for label in LABEL:
            plate["human_" + label] = ""
        plate["quote_or_reason"] = ""
        plate.to_csv(path / f"{name}.csv", index=False)
    develop[["review_id", "chunk_shard", "chunk_row"]].to_csv(path / "development_key.csv", index=False)
    evaluation[["review_id", "example_id", "event_id", "issuer_id", "review_batch", "review_stratum", "eligible_rows",
                "inclusion_probability", "chunk_shard", "chunk_row"]].to_csv(path / "internal_key.csv", index=False)
    coverage = []
    for batch, frame, key, fields in [
        ("sentence", current, "example_id", ["human_" + k for k in LABEL]),
        ("old_qa", pd.read_csv(annotation / "待人工裁决_问答.csv").query("independent_human_audit"),
         "pair_id", ["human_is_ai_question", "human_answer_quality", "human_substantive_evidence"]),
        ("new_subquestion", pd.read_csv(qa / "新留出_待人工盲审.csv"), "subquestion_id",
         ["human_scope", "human_coverage", "human_realized", "human_future_guidance"]),
    ]:
        assert frame[key].is_unique
        groups = [("all", frame)] + list(frame.groupby("role")) if batch == "sentence" else [("all", frame)]
        for role, sample in groups:
            for field in fields:
                label = sample[field].fillna("").astype(str).str.strip().str.lower()
                valid = ~label.isin(["", "uncertain", "no_recorded_reply"])
                if field in ("human_coverage", "human_realized", "human_future_guidance"):
                    valid &= sample.human_scope.eq("ai") & sample.human_coverage.ne("no_recorded_reply")
                coverage.append({"batch": batch, "role": role, "field": field, "eligible": len(sample),
                                 "human_nonblank": label.ne("").sum(), "human_usable": valid.sum(),
                                 "positive_yes": label[valid].eq("yes").sum(), "negative_no": label[valid].eq("no").sum()})
    return pd.DataFrame(coverage)


def research_card(events, formed, price, semantic, edges):
    common = formed.loc[formed.event_id.isin(price.event_id) & formed.state.eq(0) & formed.hit.eq(1)]
    features = pd.read_parquet(semantic / "ai_candidates.parquet")
    features = features.loc[features.event_id.isin(common.event_id) & features.retrieval.eq("dictionary")]
    prepared = features.loc[features.role.eq("prepared") & features.text.str.contains(NARROW)]
    response = features.loc[features.role.eq("response") & features.rule_timing.eq("future")
                            & features.text.str.contains(r"\b(?:will|expect|plans? to|going to)\b", case=False)]
    common = common.loc[common.peer_asof.notna()]
    selected = common.loc[common.event_id.isin(set(prepared.event_id) & set(response.event_id))].sort_values(
        ["F3", "event_id"]).iloc[0]
    key = selected.event_id
    original = pd.read_parquet(GPU / "transcript_sections.parquet", filters=[("event_id", "=", key)]).iloc[0]
    e = events.set_index("event_id").loc[key]
    p = price.loc[price.event_id.eq(key)].set_index("outcome")
    prep = prepared.loc[prepared.event_id.eq(key)].iloc[0]
    qa = response.loc[response.event_id.eq(key)].iloc[0]
    with np.load(GPU / prep.chunk_shard) as shard:
        chunk = np.asarray(shard["chunk_vectors"][int(prep.chunk_row)], dtype=float)
    neighbors = edges.loc[edges.quarter.eq(selected.quarter) & edges.from_issuer.eq(e.issuer_id)]
    available = events.loc[events.local_call_date.lt(selected.local_call_date)
                           & events.local_call_date.ge(selected.local_call_date - pd.Timedelta(days=180))
                           & events.keyword.notna()].drop_duplicates("issuer_id", keep="last")
    graph = neighbors.merge(available[["issuer_id", "symbol", "local_call_date", "keyword"]],
                            left_on="to_issuer", right_on="issuer_id", validate="one_to_one")
    assert len(graph) == selected.peer_count
    assert np.isclose(np.average(graph.keyword.gt(0), weights=graph.weight), selected.peer_hit)
    peer_edges = [{"symbol": row.symbol, "peer_date": str(row.local_call_date.date()), "weight": row.weight}
                  for row in graph.sort_values("weight", ascending=False).itertuples()]
    return {"event_id": key, "company": e.company_name, "reporting_period": f"{e.fiscal_year}Q{e.fiscal_quarter}",
            "call_date": str(selected.local_call_date.date()), "prior_calls_oldest_first": selected.four_call_hits,
            "last_own_call": str(selected.own_asof.date()), "probability": float(selected.F3), "state": "S0",
            "fit_cutoff": str(selected.fit_cutoff.date()), "hit": int(selected.hit), "signal": 1 - float(selected.F3),
            "keyword_per_1000": float(selected.actual), "sae_event": float(e.sae),
            "prepared_quote": prep.text, "qa_quote": qa.text, "qa_time": "规则候选为未来战略表述，具体含义需结合问答上下文人工核查。",
            "peer_last": str(selected.peer_asof.date()), "peer_count": int(selected.peer_count),
            "peer_hit": float(selected.peer_hit), "peer_edges": peer_edges, "market_day_zero": str(p.event_date.iloc[0].date()),
            "car_0_1": float(p.at["car_0_1", "actual"]),
            "end_0_1": str(p.at["car_0_1", "outcome_realized"].date()),
            "source_prepared": original.mgmt_text, "source_qa": original.qa_text,
            "sentences_prepared": int(e.prepared_sentences),
            "quote_block_shard": prep.chunk_shard, "quote_block_row": int(prep.chunk_row),
            "quote_block_dims": len(chunk),
            "selection": "市场共同留出中，S0 后命中且包含准备稿明确句和问答未来指引候选，按 F3 概率升序、event_id 破同分。"}

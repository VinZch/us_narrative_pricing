"""Run question-level regression checks and validate an issuer-isolated holdout."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from cpu_events import OUTPUT, atomic_parquet
from experiments.validated_refit import hashes
from narrative.qa_subquestion_extraction import (
    FORWARD, GUIDANCE_DETAIL, citation_ids, context, infer_pairs,
)
from narrative.qa_subquestions import STATUS, SCOPE, aggregate_calls


SEED = 20261210
COLUMNS = ["pair_id", "event_id", "issuer_id", "local_call_date", "sector", "question", "answer"]
STRATUM_N = {"legacy_evidenced": 8, "guidance_candidate": 12, "unresolved": 12, "other": 16}
CORE_FIELDS = ("human_scope", "human_coverage", "human_coverage_ids",
               "human_realized", "human_realized_ids", "human_future_guidance", "human_guidance_ids")
TEST_FILE = "holdout_sample.parquet"


def regression_pairs(review, previous_audit):
    data = pd.read_parquet(review / "qa_reference.parquet").set_index("pair_id", verify_integrity=True)
    ids = pd.read_csv(previous_audit / "问答漏判7组_人工裁决.csv").pair_id
    return data.loc[ids].reset_index()[COLUMNS].sort_values("pair_id").fillna({"answer": ""})


def fingerprint(pairs):
    sources = [Path(__file__).resolve().parents[1] / "narrative" / name
               for name in ("qa_subquestions.py", "qa_subquestion_extraction.py")]
    return sha256(pairs.to_json(orient="records", date_format="iso").encode()
                  + b"".join(path.read_bytes() for path in sources)).hexdigest()


def regression_checks(scored):
    def select(prefix, pattern):
        return scored.loc[scored.pair_id.str.startswith(prefix)
                          & scored.question_text.str.contains(pattern, case=False, regex=True)]
    hp = select("HPQ:", "adoption curve|units shipped|ASP")
    microsoft = select("MSFT:", "margin impact")
    adoption = select("MSFT:", "SaaS offerings")
    apportionment = select("APH:", "how much")
    payback = select("V:", "payback period")
    rollout = select("DLR:", "demand patterns|quantify")
    checks = {
        "retains_seven_calls_with_ai_scope": scored.loc[scored.scope.eq("ai"), "pair_id"].nunique() == 7,
        "no_structure_failures": scored.extraction_issue.eq("").all(),
        "hp_has_guidance_no_realized_shipment_metrics": (len(hp) == 3 and hp.future_guidance.any() and
                                                       not hp.realized.any()),
        "msft_seats_or_saas_growth_can_support_adoption": (
            len(adoption) == 1 and adoption.realized_quote.str.contains(
                r"seats|Copilot SaaS|M365 SaaS", case=False, regex=True).all()
        ),
        "msft_margin_no_realized_evidence": len(microsoft) == 1 and not microsoft.realized.any(),
        "aph_no_realized_ai_share_from_aggregate_orders": len(apportionment) == 1 and not apportionment.realized.any(),
        "visa_payback_has_no_realized_evidence": len(payback) == 1 and not payback.realized.any(),
        "dlr_retains_realized_infrastructure_evidence": len(rollout) == 2 and rollout.realized.any(),
    }
    # Independent edge fixtures establish denominator meanings, including a missing reply.
    toy = pd.DataFrame([
        {"event_id": "no_scope", "scope": "outside_ai", "coverage": "not_applicable", "realized": False, "future_guidance": False},
        {"event_id": "no_reply", "scope": "ai", "coverage": "no_recorded_reply", "realized": False, "future_guidance": False},
        {"event_id": "mixed", "scope": "ai", "coverage": "partial", "realized": True, "future_guidance": True},
        {"event_id": "mixed", "scope": "ai", "coverage": "explicit_deferral", "realized": False, "future_guidance": False},
    ])
    rates = aggregate_calls(toy).set_index("event_id")
    checks["denominators_evidence_missing_and_deferral"] = (
        rates.loc["no_scope", "no_detected_ai_subquestion"] and
        pd.isna(rates.loc["no_reply", "coverage_rate"]) and
        rates.loc["no_reply", "observable_reply_rate"] == 0 and
        rates.loc["mixed", ["coverage_rate", "realized_evidence_rate", "future_guidance_rate"]].eq(.5).all()
    )
    return pd.DataFrame({"check": checks.keys(), "passed": map(bool, checks.values())})


def exclude_prior_issuers(review):
    return set().union(*(pd.read_parquet(review / name, columns=["issuer_id"]).issuer_id for name in
                        ("qa_reference.parquet", "sentence_reference.parquet")))


def sample_holdout(review, source, rebuild, output):
    data_path = output / TEST_FILE
    prior = exclude_prior_issuers(review)
    if data_path.exists():
        result = pd.read_parquet(data_path)
        receipt_path = output / "holdout_sampling.json"
        receipt = json.loads(receipt_path.read_text())
        with data_path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != receipt.get("sample_sha256"):
                raise ValueError("Frozen holdout differs from its sampling receipt")
        if (set(result.issuer_id) & prior or not result.issuer_id.is_unique or not result.pair_id.is_unique
                or result.stratum.value_counts().to_dict() != STRATUM_N):
            raise ValueError("Frozen sample fails issuer or quota checks")
        return result
    pool = pd.read_parquet(source / "qa_pairs.parquet")
    events = pd.read_parquet(rebuild / "events_audit.parquet",
                            columns=["event_id", "issuer_id", "local_call_date", "sector", "filter"])
    pool = pool.merge(events, on="event_id", validate="many_to_one").fillna({"answer": ""})
    pool = pool.loc[pool["filter"].eq("kept") & pool.local_call_date.ge("2024-01-01")
                    & ~pool.issuer_id.isin(prior)].copy()
    pool["pair_id"] = pool.event_id + "/" + pool.question_turn.astype(str)
    pool = pool.sort_values("pair_id").reset_index(drop=True)
    guide = pool.answer.map(lambda answer: bool(FORWARD.search(answer) and GUIDANCE_DETAIL.search(answer)))
    pool["stratum"] = np.select(
        [pool.quality_proxy.eq("evidenced_response"), pool.quality_proxy.eq("unresolved_reference"), guide],
        ["legacy_evidenced", "unresolved", "guidance_candidate"], default="other")
    rng = np.random.default_rng(SEED)
    priority = dict(sorted(STRATUM_N.items(), key=lambda pair: pool.loc[
        pool.stratum.eq(pair[0]), "issuer_id"].nunique()))
    used, selections = set(), []
    for stratum, count in priority.items():
        source_pool = pool.loc[pool.stratum.eq(stratum) & ~pool.issuer_id.isin(used)]
        draws = source_pool.iloc[rng.permutation(len(source_pool))].drop_duplicates("issuer_id").head(count)
        if len(draws) != count:
            raise ValueError(f"Only {len(draws)} isolated issuers available for {stratum}, requested {count}")
        used.update(draws.issuer_id)
        selections.append(draws)
    frozen = pd.concat(selections, ignore_index=True)[[*COLUMNS, "stratum"]].sort_values("pair_id")
    atomic_parquet(frozen, data_path)
    inputs = [source / "qa_pairs.parquet", rebuild / "events_audit.parquet",
              review / "qa_reference.parquet", review / "sentence_reference.parquet"]
    with data_path.open("rb") as handle:
        sample_sha = file_digest(handle, "sha256").hexdigest()
    receipt = {
        "seed": SEED, "sampling_unit": "one Q&A pair per issuer", "previous_issuers_excluded": len(prior),
        "population_issuers": pool.issuer_id.nunique(), "population_pairs": len(pool),
        "quota": STRATUM_N, "inputs_sha256": hashes(inputs), "sample_sha256": sample_sha,
    }
    (output / "holdout_sampling.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return frozen


def safe_csv(frame, filename):
    frame = frame.copy()
    for name in frame.select_dtypes(include=["object", "string"]):
        if name.endswith("_ids"):
            continue
        frame[name] = frame[name].map(
            lambda value: "'" + value if isinstance(value, str) and value.lstrip()[:1] in {"=", "+", "-", "@"}
            else value)
    frame.to_csv(filename, index=False, encoding="utf-8-sig")


def pair_material(sample):
    questions = {}
    for pair in sample.to_dict("records"):
        asks, reply = context(pair)
        numbered = "\n".join(f"{i}. {part}" for i, part in enumerate(reply, 1))
        questions[pair["pair_id"]] = (asks, numbered)
    return questions


def blind_review(sample, output):
    material = pair_material(sample)
    rows = [{"pair_id": pair.pair_id, "issuer_id": pair.issuer_id, "date": pair.local_call_date,
             "subquestion_id": f"{pair.pair_id}/q{i}", "candidate_question": text,
             "full_question": pair.question, "numbered_answer": material[pair.pair_id][1],
             **{name: "" for name in (*CORE_FIELDS, "human_segmentation_issue", "human_notes")}}
            for pair in sample.itertuples(index=False)
            for i, text in enumerate(material[pair.pair_id][0], 1)]
    blank = pd.DataFrame(rows)
    path = output / "新留出_待人工盲审.csv"
    if not path.exists():
        safe_csv(blank, path)
    return blank


def priority_review(scored, sample, output):
    rows = scored.copy()
    auxiliary = output / "blind_spotcheck_reference.csv"
    if auxiliary.exists():
        spot = pd.read_csv(auxiliary).set_index("subquestion_id", verify_integrity=True)
        rows = rows.join(spot[["human_scope", "human_coverage", "human_realized", "human_future_guidance",
                              "human_segmentation_issue"]].add_prefix("assistant_"), on="subquestion_id")
    def reason(row):
        causes = []
        if row.extraction_issue:
            causes.append("抽取失败")
        if row.scope == "uncertain" or row.coverage == "uncertain":
            causes.append("归属或覆盖不明")
        if row.evidence_review_flags:
            causes.append("引文的时间或指标归属待核")
        if row.scope == "ai" and row.coverage == "partial":
            causes.append("部分回答的覆盖范围")
        if row.future_guidance and not row.realized:
            causes.append("未来指引与已实现证据")
        if row.coverage in ("direct", "partial") and len(row.coverage_quote.split()) <= 4:
            causes.append("覆盖引用过短")
        if auxiliary.exists():
            if pd.notna(row.assistant_human_scope) and row.assistant_human_scope not in (row.scope, "uncertain"):
                causes.append("与盲读的 AI 归属不同")
            if row.assistant_human_scope == "ai" and (
                    row.assistant_human_coverage != row.coverage
                    or row.assistant_human_realized != ("yes" if row.realized else "no")
                    or row.assistant_human_future_guidance != ("yes" if row.future_guidance else "no")):
                causes.append("与盲读的覆盖或证据不同")
            if pd.notna(row.assistant_human_segmentation_issue):
                causes.append("子问题切分待核")
        return " · ".join(causes)
    rows["review_reason"] = rows.apply(reason, axis=1)
    rows["priority"] = np.where(rows.review_reason.str.contains(
        "抽取失败|归属或覆盖不明|时间或指标归属|与盲读|子问题切分"), "先裁决", "常规")
    rows = rows.sort_values(["priority", "question_index", "pair_id"])
    fields = ["priority", "subquestion_id", "scope", "coverage", "coverage_ids", "realized", "realized_ids",
              "future_guidance", "guidance_ids", "realized_quote", "guidance_quote", "raw_realized_quote",
              "raw_guidance_quote", "realized_provenance", "review_reason"]
    rows = rows.loc[rows.review_reason.ne(""), fields].merge(
        blind_review(sample, output), on="subquestion_id", validate="one_to_one")
    path = output / "优先人工裁决.csv"
    if path.exists():
        previous = pd.read_csv(path).set_index("subquestion_id", verify_integrity=True)
        for col in (*CORE_FIELDS, "human_segmentation_issue", "human_notes"):
            rows[col] = rows.subquestion_id.map(previous[col]).fillna("")
    safe_csv(rows, path)
    return rows


def evaluate(scored, reviews, sample):
    reviews = reviews.set_index("subquestion_id", verify_integrity=True)
    predicted = scored.set_index("subquestion_id", verify_integrity=True)
    if not reviews.index.isin(predicted.index).all():
        raise ValueError("Unknown review subquestion ID in supplied file")
    joined = predicted.join(reviews[list(CORE_FIELDS)], how="inner", validate="one_to_one")
    answer_lengths = {pair["pair_id"]: len(context(pair)[1]) for pair in sample.to_dict("records")}
    gold_fields = {"human_scope": set(SCOPE.values()), "human_coverage": set(STATUS.values()),
                   "human_realized": {"yes", "no", "uncertain"},
                   "human_future_guidance": {"yes", "no", "uncertain"}}
    for col, values in gold_fields.items():
        if not joined[col].dropna().isin(values).all():
            raise ValueError(f"Invalid human labels in {col}")
    for row in joined.itertuples():
        n_answer = answer_lengths[row.pair_id]
        for cname, label, positives in (
            ("human_coverage_ids", row.human_coverage, {"direct", "partial"}),
            ("human_realized_ids", row.human_realized, {"yes"}),
            ("human_guidance_ids", row.human_future_guidance, {"yes"}),
        ):
            raw = getattr(row, cname)
            ids = citation_ids("" if pd.isna(raw) else str(raw).removesuffix(".0"), n_answer)
            if label in positives and not ids:
                raise ValueError(f"{row.Index}: evidence ID required for {cname}")
        if row.human_scope == "ai":
            if row.human_coverage == "not_applicable":
                raise ValueError(f"{row.Index}: AI scope requires an applicable coverage label")
            if not n_answer and pd.notna(row.human_coverage) and row.human_coverage != "no_recorded_reply":
                raise ValueError(f"{row.Index}: source has no recorded answer")
            if (row.human_realized == "yes" or row.human_future_guidance == "yes") and row.human_coverage not in (
                    "direct", "partial"):
                raise ValueError(f"{row.Index}: positive evidence requires a covered AI subquestion")
    out = []
    known_ai = joined.human_scope.eq("ai")
    covered = joined.human_coverage.isin(["direct", "partial"])
    observed = known_ai & joined.human_coverage.isin(["direct", "partial", "uncovered", "explicit_deferral"])
    model_ai = joined.scope.eq("ai")
    for name, resolved, gold, output in (
        ("ai_scope", joined.human_scope.isin(["ai", "outside_ai"]), known_ai, model_ai),
        ("response_coverage", observed, covered,
         model_ai & joined.coverage.isin(["direct", "partial"])),
        ("realized_evidence", observed & joined.human_realized.isin(["yes", "no"]),
         joined.human_realized.eq("yes"), model_ai & joined.realized),
        ("future_guidance", observed & joined.human_future_guidance.isin(["yes", "no"]),
         joined.human_future_guidance.eq("yes"), model_ai & joined.future_guidance),
    ):
        y, pred = gold[resolved], output[resolved]
        tp = int((y & pred).sum())
        count = len(y)
        out.append({"metric": name, "n": count, "actual_positive": int(y.sum()),
                    "predicted_positive": int(pred.sum()), "true_positive": tp,
                    "precision": tp / pred.sum() if pred.any() else np.nan,
                    "recall": tp / y.sum() if y.any() else np.nan,
                    "accuracy": float(y.eq(pred).mean()) if count else np.nan})
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["regression", "prepare-holdout", "holdout", "evaluate"])
    parser.add_argument("--review", type=Path, default=OUTPUT / "annotation-review")
    parser.add_argument("--source", type=Path, default=OUTPUT / "semantic-diagnostics")
    parser.add_argument("--rebuild", type=Path, default=OUTPUT / "rebuild")
    parser.add_argument("--previous-audit", type=Path, default=OUTPUT / "qa-miss-audit")
    parser.add_argument("--output", type=Path, default=OUTPUT / "qa-subquestions")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "regression":
        sample = regression_pairs(args.review, args.previous_audit)
        labels = infer_pairs(sample, args.output / "regression_final.jsonl", fingerprint(sample), args.batch_size)
        safe_csv(labels, args.output / "regression_subquestions.csv")
        safe_csv(aggregate_calls(labels), args.output / "regression_call_metrics.csv")
        checks = regression_checks(labels)
        checks.to_csv(args.output / "regression_checks.csv", index=False)
        print(checks.to_string(index=False), flush=True)
    else:
        sample = sample_holdout(args.review, args.source, args.rebuild, args.output)
        if args.mode == "prepare-holdout":
            blank = blind_review(sample, args.output)
            print(f"Heldout: {len(sample)} unique issuers and {len(blank)} candidate subquestions")
        elif args.mode == "holdout":
            labels = infer_pairs(sample[COLUMNS], args.output / "holdout_predictions.jsonl",
                                 fingerprint(sample[COLUMNS]), args.batch_size)
            atomic_parquet(labels, args.output / "holdout_subquestions.parquet")
            safe_csv(aggregate_calls(labels), args.output / "holdout_call_metrics.csv")
            priority = priority_review(labels, sample, args.output)
            print(f"Heldout: {len(sample)} isolated issuer pairs, {len(labels)} candidates, {len(priority)} priority rows",
                  flush=True)
        else:
            if not args.labels:
                parser.error("Use --labels with the reviewed CSV")
            labels = pd.read_parquet(args.output / "holdout_subquestions.parquet")
            reviews = pd.read_csv(args.labels)
            scores = evaluate(labels, reviews, sample)
            scores.to_csv(args.output / "human_holdout_metrics.csv", index=False)
            if "human_segmentation_issue" in reviews:
                notes = reviews.loc[reviews.human_segmentation_issue.notna(),
                                    ["pair_id", "subquestion_id", "human_segmentation_issue"]]
                safe_csv(notes, args.output / "human_segmentation_notes.csv")
            print(scores.to_string(index=False), flush=True)

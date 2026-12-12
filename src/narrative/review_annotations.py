"""Reconcile independent machine reads and export a separate human review queue."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from cpu_events import OUTPUT, atomic_parquet
from narrative.economic_taxonomy import LABELS
from narrative.local_annotation import QA_LABELS


def read_predictions(path, key, ids, taxonomy):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows:
        raise ValueError(f"Empty label stream: {path}")
    records = pd.DataFrame(rows).set_index(key, verify_integrity=True)
    unknown = records.index.difference(ids)
    if len(unknown):
        raise ValueError(f"Unexpected example identifiers in {path}: {unknown[:3].tolist()}")
    records = records.reindex(ids)
    labels = records.labels.apply(lambda x: x if isinstance(x, dict) else {})
    values = pd.DataFrame(labels.tolist(), index=ids).reindex(columns=list(taxonomy))
    for field, options in taxonomy.items():
        if not values[field].dropna().isin(options).all():
            raise ValueError(f"Out-of-schema labels for {field} in {path}")
    return values, records


def independent_audit(sample, key):
    """Select review cases from frozen IDs, independently of either model's labels."""
    holdout = sample.annotation_split.eq("holdout")
    if key == "pair_id":
        return holdout
    audit = pd.Series(False, index=sample.index)
    for _, layer in sample.loc[holdout].groupby("sampling_stratum"):
        ordered = sorted(layer.index, key=lambda id_: sha256(("human-audit-2026/" + id_).encode()).digest())
        audit.loc[ordered[:(len(layer) + 1) // 2]] = True
    return audit


def reconcile(sample, taxonomy, key, a, b, reviews=None):
    reference, fields, coverage = [], [], []
    texts = ["role", "before", "text", "after"] if key == "example_id" else ["question", "answer"]
    ids = sample.index
    if reviews is not None:
        reviews = reviews.set_index(key, verify_integrity=True)
        unknown = reviews.index.difference(ids)
        if len(unknown):
            raise ValueError(f"Unknown reviewed ID: {unknown[0]}")
        for field, choices in taxonomy.items():
            column = f"human_{field}"
            if column in reviews and not reviews[column].dropna().isin(choices).all():
                raise ValueError(f"Invalid reviewed label in {column}. Choose {choices}")
    for field in taxonomy:
        complete = a[field].notna() & b[field].notna()
        agree = complete & a[field].eq(b[field])
        coverage.append({"field": field, "sample_n": len(sample), "both_labeled": int(complete.sum()),
                         "agree_n": int(agree.sum()), "agreement": agree.sum() / max(1, complete.sum())})
    for identifier, row in sample.iterrows():
        resolved = {key: identifier}
        need = []
        conflicts = []
        for field in taxonomy:
            x, y = a.at[identifier, field], b.at[identifier, field]
            agreed = pd.notna(x) and pd.notna(y) and x == y
            human_col = f"human_{field}"
            human = (reviews.at[identifier, human_col] if reviews is not None and human_col in reviews
                     and identifier in reviews.index else None)
            if pd.notna(human):
                resolved[field] = human
                resolved[f"{field}_source"] = "human"
            elif agreed:
                resolved[field] = x
                resolved[f"{field}_source"] = "machine_agreement"
            else:
                need.append(field)
                if pd.notna(x) and pd.notna(y):
                    conflicts.append(field)
                resolved[field] = None
                resolved[f"{field}_source"] = "open"
        ref_ai = resolved["is_ai" if key == "example_id" else "is_ai_question"]
        if key == "example_id" and ref_ai == "no":
            for field, choices in taxonomy.items():
                if field == "is_ai":
                    continue
                expected = "no" if choices == ("yes", "no") else "none"
                if resolved[f"{field}_source"] == "human" and resolved[field] != expected:
                    raise ValueError(f"Inconsistent AI applicability in reviewed item {identifier}")
                if resolved["is_ai_source"] == "human":
                    resolved[field] = expected
                    resolved[f"{field}_source"] = "human_non_ai"
                    if field in need:
                        need.remove(field)
        if key == "pair_id" and resolved["is_ai_question_source"] == "human":
            no_reply = not isinstance(row.answer, str) or not row.answer.strip()
            overrides = ({"answer_quality": "no_recorded_reply", "substantive_evidence": "no"} if no_reply else
                         {"answer_quality": "unclear", "substantive_evidence": "no"} if ref_ai == "no" else {})
            for field, expected in overrides.items():
                if resolved[f"{field}_source"] == "human" and resolved[field] != expected:
                    raise ValueError(f"Inconsistent question applicability in reviewed item {identifier}")
                resolved[field] = expected
                resolved[f"{field}_source"] = "human_from_question_scope"
                if field in need:
                    need.remove(field)
                if field in conflicts:
                    conflicts.remove(field)
        reference.append(resolved)
        risk = set(need).intersection({"is_ai", "is_ai_question", "opportunity", "adoption", "risk",
                                       "substantive_evidence", "answer_quality"})
        unclear = key == "pair_id" and resolved["answer_quality"] == "unclear" and ref_ai != "no"
        mandatory = ("is_ai",) if key == "example_id" else ("is_ai_question", "substantive_evidence")
        if key == "pair_id" and resolved["is_ai_question_source"] == "human" and ref_ai == "no":
            mandatory = ("is_ai_question",)
        audit_fields = [field for field in mandatory if not resolved[f"{field}_source"].startswith("human")]
        audit_control = bool(row["independent_human_audit"] and audit_fields)
        if need or unclear or audit_control:
            reasons = []
            if conflicts:
                reasons.append("两路标签冲突")
            if len(need) > len(conflicts):
                reasons.append("一方缺少有效标签")
            if unclear:
                reasons.append("回答与问题关联不明")
            if audit_control:
                reasons.append("独立留出抽查")
            review_fields = list(dict.fromkeys([*need, *(audit_fields if audit_control else [])]))
            fields.append({
                key: identifier, "priority": "高" if risk or unclear or audit_control else "普通",
                "annotation_split": row["annotation_split"], "independent_human_audit": audit_control,
                "reason": "；".join(reasons), "review_fields": ", ".join(review_fields) or "answer_quality",
                "refit_audit_fields": ", ".join(audit_fields) if audit_control else "",
                **{name: row[name] for name in texts},
                "machine_a": json.dumps(a.loc[identifier].dropna().to_dict(), ensure_ascii=False),
                "machine_b": json.dumps(b.loc[identifier].dropna().to_dict(), ensure_ascii=False),
                **{f"human_{field}": resolved[field] if resolved[f"{field}_source"].startswith("human") else ""
                   for field in taxonomy},
            })
    ref = pd.DataFrame(reference).set_index(key)
    review = pd.DataFrame(fields)
    if not review.empty:
        review = review.assign(
            priority_rank=review.priority.map({"高": 0, "普通": 1}),
            split_rank=review.annotation_split.map({"holdout": 0, "development": 1, "excluded_overlap": 2}),
        ).sort_values(["priority_rank", "split_rank", key]).drop(columns=["priority_rank", "split_rank"])
    return ref, review, pd.DataFrame(coverage)


def qa_design(source, rebuild):
    sample = pd.read_parquet(source / "qa_annotation_index.parquet")
    events = pd.read_parquet(rebuild / "events_audit.parquet", columns=["event_id", "issuer_id", "local_call_date", "sector"])
    sample = sample.join(events.set_index("event_id"), on="event_id", validate="many_to_one")
    if sample.issuer_id.isna().any():
        raise ValueError("Question sample has unmatched issuers")
    holdout = sample.local_call_date.ge("2024-01-01")
    dev = ~holdout & ~sample.issuer_id.isin(sample.issuer_id[holdout])
    sample["annotation_split"] = "excluded_overlap"
    sample.loc[dev, "annotation_split"] = "development"
    sample.loc[holdout, "annotation_split"] = "holdout"
    if set(sample.loc[dev, "issuer_id"]) & set(sample.loc[holdout, "issuer_id"]):
        raise ValueError("Q&A development and holdout share issuer")
    return sample


def review_run(root, source, rebuild, sentence_review, qa_review):
    sentence = pd.read_parquet(root / "sentence_context.parquet").set_index("example_id", verify_integrity=True)
    qa = qa_design(source, rebuild)
    for name, sample, key, taxonomy, human, filename in (
        ("sentence", sentence, "example_id", LABELS, sentence_review, "待人工裁决_句子.csv"),
        ("qa", qa, "pair_id", QA_LABELS, qa_review, "待人工裁决_问答.csv"),
    ):
        sample = sample.assign(independent_human_audit=independent_audit(sample, key))
        a, raw_a = read_predictions(root / f"{name}_a.jsonl", key, sample.index, taxonomy)
        b, raw_b = read_predictions(root / f"{name}_b.jsonl", key, sample.index, taxonomy)
        if raw_a.status.isna().any() or raw_b.status.isna().any():
            raise ValueError(f"Both {name} label streams must have attempted every frozen example")
        supplied = pd.read_csv(human) if human else None
        ref, review, coverage = reconcile(sample, taxonomy, key, a, b, supplied)
        for annotator, labels in (("a", a), ("b", b)):
            labels.to_csv(root / f"{name}_machine_{annotator}.csv")
        reference = sample.join(ref, validate="one_to_one")
        atomic_parquet(reference.reset_index(), root / f"{name}_reference.parquet")
        output_queue = root / filename
        if output_queue.exists():
            previous = pd.read_csv(output_queue)
            edited = previous.filter(regex="^human_").notna().any().any()
            if edited or human and human.resolve() == output_queue.resolve():
                output_queue = root / f"补充_{filename}"
        for text in ("before", "text", "after", "question", "answer"):
            if text in review:
                review[text] = review[text].map(
                    lambda value: "'" + value if isinstance(value, str) and value.lstrip()[:1]
                    in {"=", "+", "-", "@"} else value)
        review.to_csv(output_queue, index=False, encoding="utf-8-sig")
        coverage.to_csv(root / f"{name}_agreement.csv", index=False)
        print(f"{name}: {len(sample)} attempted by each labeler, {len(review)} review items", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "annotation-review")
    parser.add_argument("--source", type=Path, default=OUTPUT / "semantic-diagnostics")
    parser.add_argument("--rebuild", type=Path, default=OUTPUT / "rebuild")
    parser.add_argument("--sentence-review", type=Path)
    parser.add_argument("--qa-review", type=Path)
    args = parser.parse_args()
    review_run(args.output, args.source, args.rebuild, args.sentence_review, args.qa_review)

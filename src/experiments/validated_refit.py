"""Use only measurement-qualified indicators for a new surprise and interaction run."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from cpu_events import OUTPUT, atomic_parquet
from experiments.interaction_tests import fixed_effects
from experiments.pricing_comparison import BASE, RELEASE_KEYS, TRIPLE, interactions
from narrative.conditional_surprise import build_features, rolling_surprises
from narrative.evaluate_review import PRIMARY, label_mask, model_text, text_model


FIRST_SCORE = pd.Timestamp("2024-01-01")


def fit_verified(root, kind, field):
    sample = pd.read_parquet(root / f"{kind}_reference.parquet")
    use = label_mask(sample, field, "development", "mixed")
    return text_model().fit(model_text(sample.loc[use], kind), sample.loc[use, field])


def full_measurements(root, source, verification):
    measures = pd.read_parquet(source / "event_measurements.parquet").set_index("event_id")
    detector = fit_verified(root, "sentence", "is_ai")
    counts = []
    for batch in pq.ParquetFile(source / "ai_candidates.parquet").iter_batches(
            columns=["event_id", "role", "text"], batch_size=8192):
        batch = batch.to_pandas()
        positive = detector.predict(model_text(batch, "sentence")) == "yes"
        counts.append(batch.loc[positive].groupby(["event_id", "role"]).size())
    truth = pd.concat(counts).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    for role in ("prepared", "response", "analyst"):
        measures[f"{role}_dictionary"] = truth[role].reindex(measures.index, fill_value=0) if role in truth else 0
    # The legacy API derives extra taxonomy fields. Only validated AI intensity is used below.
    measure_base = measures.reset_index()
    if verification:
        pairs = pd.read_parquet(source / "qa_pairs.parquet")
        pairs["text"] = model_text(pairs, "qa")
        question = fit_verified(root, "qa", "is_ai_question")
        evidence = fit_verified(root, "qa", "substantive_evidence")
        pairs["is_ai_question"] = question.predict(pairs.text) == "yes"
        pairs["evidenced_answer"] = (evidence.predict(pairs.text) == "yes") & pairs.is_ai_question & (
            pairs.answer.fillna("").str.strip().ne(""))
        review = pairs.groupby("event_id").agg(
            question_count=("is_ai_question", "sum"), verified_count=("evidenced_answer", "sum"))
        measure_base = measure_base.join(review, on="event_id", how="left")
        measure_base["question_count"] = measure_base.question_count.fillna(0).astype(int)
        measure_base["verification_proxy"] = measure_base.verified_count / measure_base.question_count.replace(0, np.nan)
        measure_base["ai_questions"] = measure_base.question_count
        measure_base["no_ai_questions"] = measure_base.question_count.eq(0)
        measure_base["verified_answers_proxy"] = measure_base.verified_count.fillna(0).astype(int)
    else:
        measure_base["verification_proxy"] = np.nan
    measure_base["evasion_proxy"] = np.nan
    return measure_base


def evaluate_price(panel, narratives, verification):
    columns = ["event_id", "industry", "ai_surprise_ridge", "crowding", "verification_proxy"]
    data = panel.merge(narratives[columns], on="event_id", validate="one_to_one")
    data = data.loc[data.local_call_date.ge(FIRST_SCORE)].copy()
    data.loc[~data.latest_current_filed.le(data.event_date), RELEASE_KEYS] = np.nan
    data["industry_quarter"] = data.industry + "/" + data.quarter
    data = interactions(data, TRIPLE)
    u, cred, crowd = TRIPLE
    designs = {"surprise": [u], "crowding": [u, crowd, "_x_".join((u, crowd))]}
    if verification:
        designs["verification"] = [u, cred, "_x_".join((u, cred))]
        designs["three_way"] = [*TRIPLE, "_x_".join((u, cred)), "_x_".join((u, crowd)),
                                 "_x_".join((cred, crowd)), "_x_".join(TRIPLE)]
    rows = []
    for outcome in ("car_0_1", "bhar_2_20", "bhar_2_60"):
        for name, terms in designs.items():
            rows.extend({"outcome": outcome, "model": name, **estimate}
                        for estimate in fixed_effects(data, outcome, terms, BASE,
                                                      ["issuer_id", "industry_quarter"]))
    return pd.DataFrame(rows)


def hashes(files):
    checks = {}
    for path in files:
        with path.open("rb") as handle:
            checks[path.name] = file_digest(handle, "sha256").hexdigest()
    return checks


def run(review, source, rebuild, output):
    if any(output.resolve().is_relative_to(path.resolve()) for path in (source, rebuild, review)):
        raise ValueError("Use a separate output directory for the qualified refit")
    gate_path = review / "measurement_gate.json"
    summary = json.loads(gate_path.read_text())
    reference_files = [review / f"{kind}_reference.parquet" for kind in ("sentence", "qa")]
    signatures = hashes(reference_files)
    if any(signatures[f"{kind}_reference.parquet"] != summary["reference_sha256"][kind]
           for kind in ("sentence", "qa")):
        raise ValueError("Label files changed after evaluation; rerun the holdout evaluation first")
    qualified = {row["field"] for row in summary["decisions"] if row["passed"] and row["method"] == PRIMARY}
    if "is_ai" not in qualified:
        print("Refit pending: AI recognition has not passed the independent measurement holdout.")
        return False
    has_qa = {"is_ai_question", "substantive_evidence"} <= qualified
    output.mkdir(parents=True, exist_ok=True)
    measures = full_measurements(review, source, has_qa)
    audit = pd.read_parquet(rebuild / "events_audit.parquet")
    panel = pd.read_parquet(rebuild / "panel.parquet")
    edges = pd.read_parquet(rebuild / "peer_edges.parquet")
    events, threshold = build_features(audit, measures, panel, edges)
    events, folds, accuracy = rolling_surprises(events, targets=("ai",), earliest=FIRST_SCORE)
    scores = evaluate_price(panel, events, has_qa)
    atomic_parquet(events[["event_id", "local_call_date", "ai", "ai_surprise_ridge",
                           "ai_surprise_lightgbm", "ai_historical_surprise", "crowding", "peer_asof",
                           "verification_proxy", "no_ai_questions"]], output / "validated_event_scores.parquet")
    for name, table in (("folds", folds), ("conditional_accuracy", accuracy), ("interactions", scores)):
        table.to_csv(output / f"{name}.csv", index=False)
    used = [gate_path, review / "sentence_reference.parquet"]
    if has_qa:
        used.append(review / "qa_reference.parquet")
    validity = {"qualified": sorted(qualified), "source_hashes": hashes(used),
                "first_score": str(FIRST_SCORE.date()), "crowding_threshold": threshold, "qa_models_included": has_qa}
    (output / "validated_run.json").write_text(json.dumps(validity, indent=2) + "\n")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=OUTPUT / "annotation-review")
    parser.add_argument("--source", type=Path, default=OUTPUT / "semantic-diagnostics")
    parser.add_argument("--rebuild", type=Path, default=OUTPUT / "rebuild")
    parser.add_argument("--output", type=Path, default=OUTPUT / "validated-semantic-refit")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if not run(args.review, args.source, args.rebuild, args.output):
            parser.exit(2)

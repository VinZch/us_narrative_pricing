"""Run the offline semantic measurement and forward pricing experiments on a frozen CPU run."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import exchange_calendars as xcals
from filelock import FileLock
import pandas as pd
from threadpoolctl import threadpool_limits

from cpu_events import CACHE, GPU, MARKET, OUTPUT, ROOT, atomic_parquet
from experiments.interaction_tests import (four_group_diagnostics, interaction_tests,
                                           pricing_fixed_effects, published_mde)
from experiments.pricing_comparison import (forward_pricing, paired_benchmark, paired_narrative_forecasts,
                                            prepare_pricing, quintile_diagnostics)
from mechanisms.fundamental_validation import attention_validation, fundamental_validation
from narrative.ai_sentence_retrieval import QUOTAS, SEMANTIC_THRESHOLD, measure_events
from narrative.annotation_validation import qa_annotation
from narrative.conditional_surprise import build_features, rolling_surprises
from rebuild_common import SEED


def write_manifest(output, rebuild, threshold, counts, table_names):
    inputs = [
        ROOT / "data/raw/transcripts_2021_2025.parquet", GPU / "gpu_run.json",
        GPU / "transcript_sections.parquet",
        ROOT / "data/cache/bge-tokenizer/tokenizer.json", CACHE / "loughran_mcdonald.csv",
        MARKET / "prices.parquet", rebuild / "tables/model_matrix.csv",
        *(rebuild / name for name in ("events_audit.parquet", "panel.parquet", "peer_edges.parquet",
                                      "forward_text_scores.parquet")),
    ]
    gpu_manifest = json.loads((GPU / "gpu_run.json").read_text())
    inputs.extend(GPU / str(name) for name in gpu_manifest["chunk_shards"])
    def digest(path):
        with path.open("rb") as handle:
            return file_digest(handle, "sha256").hexdigest()
    code = [path for folder in ("narrative", "experiments", "mechanisms")
            for path in sorted((ROOT / "src" / folder).glob("*.py"))]
    manifest = {
        "protocol": "offline semantic pilot; rule-based features pending human validation",
        "seed": SEED, "retrieval_threshold": SEMANTIC_THRESHOLD, "crowding_threshold": threshold,
        "annotation_quotas": QUOTAS, "counts": counts, "gpu_run_id": gpu_manifest["run_id"],
        "inputs": {str(path): digest(path) for path in inputs},
        "source": {str(path.relative_to(ROOT)): digest(path) for path in code},
        "tables": {f"{name}.csv": digest(output / "tables" / f"{name}.csv") for name in sorted(table_names)},
    }
    temporary = output / ".run.json.part"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "run.json")


def run(output, rebuild, reuse_measurements):
    audit = pd.read_parquet(rebuild / "events_audit.parquet")
    panel = pd.read_parquet(rebuild / "panel.parquet")
    edges = pd.read_parquet(rebuild / "peer_edges.parquet")
    sue = pd.read_parquet(rebuild / "forward_text_scores.parquet")
    measurement_file = output / "event_measurements.parquet"
    if reuse_measurements:
        measures = pd.read_parquet(measurement_file)
        if set(measures.event_id) != set(audit.event_id):
            raise ValueError("Cached measurements do not cover the current event audit")
    else:
        if measurement_file.exists() or (output / "annotator_a.csv").exists():
            raise FileExistsError("Choose a fresh output directory or pass --reuse-measurements")
        measures = measure_events(audit, output, SEED)
        atomic_parquet(measures, measurement_file)
    if not (output / "qa_annotation_index.parquet").exists():
        qa_annotation(output)
    print(f"Measurements: {len(measures):,} calls, {measures.ai_questions.sum():,} AI-question turns", flush=True)
    events, threshold = build_features(audit, measures, panel, edges)
    events, fit_folds, fit_metrics = rolling_surprises(events)
    atomic_parquet(events, output / "event_narratives.parquet")
    print(f"Conditional narrative models: {len(fit_folds)} chronological fits", flush=True)

    future_values = panel[["event_id", "rev_yoy", "net_margin_change"]].rename(
        columns={"rev_yoy": "future_proxy_source_revenue", "net_margin_change": "future_proxy_source_margin"})
    pricing = prepare_pricing(panel, events, sue)
    estimates, forecasts = forward_pricing(pricing)
    atomic_parquet(forecasts, output / "forward_pricing_scores.parquet")
    atomic_parquet(pricing[["event_id", "ai_historical_surprise", "ai_surprise_ridge", "ai_surprise_lightgbm",
                            "sue_text_b5", "verification_proxy", "evasion_proxy", "crowding"]],
                   output / "event_scores.parquet")
    print("Rolling pricing forecasts complete", flush=True)
    comparisons, stability = pricing_fixed_effects(pricing)
    mechanisms, synchronization = interaction_tests(pricing, events)
    quintiles, spreads = quintile_diagnostics(pricing)
    fundamentals = fundamental_validation(pricing.merge(future_values, on="event_id", validate="one_to_one"))
    prices = pd.read_parquet(MARKET / "prices.parquet", columns=["symbol", "date", "volume"])
    sessions = xcals.get_calendar("XNYS", start="2020-01-01", end="2026-12-31").sessions
    attention = attention_validation(pricing, prices, sessions)
    counts = {
        "aligned_calls": len(measures), "retained_calls": len(events), "pricing_calls": len(pricing),
        "sentences": int(measures.filter(regex="_sentences$").sum().sum()),
        "dictionary_candidates": int(measures.filter(regex="_dictionary$").sum().sum()),
        "semantic_only_candidates": int(measures.filter(regex="_semantic_only$").sum().sum()),
        "ai_question_turns": int(measures.ai_questions.sum()),
        "calls_with_ai_question": int((~measures.no_ai_questions).sum()),
        "verified_answers_proxy": int(measures.verified_answers_proxy.sum()),
        "explicit_deferrals_proxy": int(measures.evasive_answers_proxy.sum()),
    }
    table_dir = output / "tables"
    table_dir.mkdir(exist_ok=True)
    tables = {
        "measurement_counts": pd.DataFrame([counts]), "conditional_folds": fit_folds,
        "conditional_accuracy": fit_metrics, "pricing_forward": estimates,
        "pricing_fixed_effects": comparisons, "quarterly_pricing": stability,
        "pricing_quintiles": quintiles, "pricing_quintile_spreads": spreads,
        "interaction_tests": mechanisms, "peer_synchronization": synchronization,
        "four_group_descriptives": four_group_diagnostics(pricing),
        "comparison_with_sue_text": paired_narrative_forecasts(forecasts, sue),
        "frozen_b5_paired_bootstrap": paired_benchmark(sue),
        "future_outcomes": fundamentals, "market_attention": attention,
        "published_bhar60_power": published_mde(pd.read_csv(rebuild / "tables/model_matrix.csv")),
    }
    for name, frame in tables.items():
        target = table_dir / f"{name}.csv"
        temporary = target.with_suffix(".csv.part")
        frame.to_csv(temporary, index=False)
        temporary.replace(target)
    write_manifest(output, rebuild, threshold, counts, tables)
    print(f"Completed diagnostics in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, default=OUTPUT / "rebuild")
    parser.add_argument("--output", type=Path, default=OUTPUT / "semantic-diagnostics")
    parser.add_argument("--reuse-measurements", action="store_true")
    args = parser.parse_args()
    rebuild, output = args.rebuild.resolve(), args.output.resolve()
    if output == rebuild or output.is_relative_to(rebuild) or rebuild.is_relative_to(output):
        parser.error("Use an output directory separate from the frozen rebuild")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".run.lock"), timeout=0), threadpool_limits(limits=2):
        run(output, rebuild, args.reuse_measurements)


if __name__ == "__main__":
    main()

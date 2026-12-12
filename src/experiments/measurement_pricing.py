"""Rebuild the narrative indicators, forecast benchmarks and pricing on frozen inputs."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import pandas as pd
from threadpoolctl import threadpool_limits

from cpu_events import GPU, OUTPUT, ROOT, atomic_parquet
from experiments.narrative_forecasting import forecast_diagnostics, rolling_forecasts
from experiments.narrative_measurement import change_excerpts, indicators, measurement_diagnostics, sample_changes
from experiments.narrative_pricing import (
    prepare_pricing, price_diagnostics, pricing_associations, pricing_forecasts,
)
from rebuild_common import OUT, OUTCOMES


def fingerprints(paths):
    hashes = {}
    for path in paths:
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        path = path.resolve()
        hashes[str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)] = digest
    return hashes


def save_csv(frame, path):
    temporary = path.with_suffix(".csv.part")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run(rebuild, semantic, output):
    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    events, atoms, codes, ids = indicators(rebuild, semantic)
    measured, changes = measurement_diagnostics(events, atoms, codes, ids)
    review = sample_changes(changes)
    with TemporaryDirectory(prefix="narrative-review-") as temp:
        blind, key = change_excerpts(review, rebuild, atoms, events, Path(temp))
    for name, table in measured.items():
        save_csv(table, tables / f"{name}.csv")
    save_csv(blind, output / "change_excerpts_blind.csv")
    save_csv(key, output / "change_excerpt_keys.csv")
    save_csv(review, output / "change_pair_keys.csv")
    atomic_parquet(changes, output / "within_issuer_changes.parquet")
    print(f"Measurement calculated on {len(events):,} retained calls with {len(changes):,} matched changes", flush=True)

    edges = pd.read_parquet(rebuild / "peer_edges.parquet")
    scores, folds, models = rolling_forecasts(events, edges)
    metrics, contrasts = forecast_diagnostics(scores, models)
    atomic_parquet(scores, output / "narrative_forecasts.parquet")
    save_csv(folds, tables / "narrative_folds.csv")
    save_csv(metrics, tables / "narrative_accuracy.csv")
    save_csv(contrasts, tables / "narrative_contrasts.csv")
    print(f"Forecasts complete: {scores.event_id.nunique():,} common events including calibration", flush=True)

    market = pd.read_parquet(rebuild / "panel.parquet")
    pool, design, specs = prepare_pricing(market, events, scores, rebuild)
    price, price_folds, tuning = pricing_forecasts(pool, design)
    estimates = pricing_associations(pool, price, specs)
    metrics, contrasts = price_diagnostics(price, design)
    atomic_parquet(pool, output / "pricing_common_panel.parquet")
    atomic_parquet(price, output / "pricing_predictions.parquet")
    for name, table in {"pricing_accuracy": metrics, "pricing_contrasts": contrasts,
                        "pricing_associations": estimates, "pricing_folds": price_folds,
                        "pricing_tuning": tuning}.items():
        save_csv(table, tables / f"{name}.csv")
    gpu_manifest = GPU / "gpu_run.json"
    project_inputs = [rebuild / name for name in (
        "events_audit.parquet", "representations.npz", "narrative_dictionary.npz",
        "peer_edges.parquet", "panel.parquet", "tables/narrative_atoms.csv")]
    project_inputs.extend(semantic / name for name in ("event_measurements.parquet", "ai_candidates.parquet"))
    project_inputs.extend([gpu_manifest, GPU / "transcript_sections.parquet", GPU / "aligned_events.parquet",
                           ROOT / "data/cache/bge-tokenizer/tokenizer.json"])
    project_inputs.extend(GPU / name for name in json.loads(gpu_manifest.read_text())["chunk_shards"])
    output_files = [output / name for name in (
        "change_excerpts_blind.csv", "change_excerpt_keys.csv", "change_pair_keys.csv",
        "within_issuer_changes.parquet", "narrative_forecasts.parquet",
        "pricing_common_panel.parquet", "pricing_predictions.parquet")]
    output_files.extend(tables / (name + ".csv") for name in (
        *measured, "narrative_folds", "narrative_accuracy", "narrative_contrasts",
        "pricing_accuracy", "pricing_contrasts", "pricing_associations", "pricing_folds", "pricing_tuning"))
    source = ROOT / "src"
    source_files = [source / name for name in (
        "04_sparse_narrative_sae.py", "07_causal_models.py", "08_robustness_plots.py",
        "cpu_events.py", "rebuild_common.py", "narrative/economic_taxonomy.py",
        "mechanisms/narrative_crowding.py", "experiments/interaction_tests.py",
        "experiments/pricing_comparison.py", "experiments/measurement_pricing.py",
        "experiments/narrative_measurement.py", "experiments/narrative_forecasting.py",
        "experiments/narrative_pricing.py")]
    manifest = {
        "analysis": "matched measurement, formation forecasting and pricing",
        "retained_calls": len(events), "consecutive_changes": len(changes), "review_pairs": len(review),
        "forecast_events": scores.event_id.nunique(),
        "forecast_evaluation_events": scores.loc[scores.local_call_date.ge("2023-01-01"), "event_id"].nunique(),
        "pricing_pool": len(pool), "pricing_holdout": price.event_id.nunique(), "return_windows": list(OUTCOMES),
        "inputs": fingerprints(project_inputs),
        "source": fingerprints(source_files),
        "outputs": {str(Path(path).relative_to(output)) if Path(path).is_absolute() else
                    str((ROOT / path).relative_to(output)): digest
                    for path, digest in fingerprints(sorted(output_files)).items()},
    }
    temporary = output / "run.json.part"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output / "run.json")
    print(f"Pricing complete: {price.event_id.nunique():,} common holdout events across all three windows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, default=OUT)
    parser.add_argument("--semantic", type=Path, default=OUTPUT / "semantic-diagnostics")
    parser.add_argument("--output", type=Path, default=OUTPUT / "measurement-pricing")
    args = parser.parse_args()
    rebuild, semantic, output = (path.resolve() for path in (args.rebuild, args.semantic, args.output))
    if any(output.is_relative_to(source) or source.is_relative_to(output) for source in (rebuild, semantic, GPU)):
        parser.error("Choose an output directory separate from inputs")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".run.lock"), timeout=0), threadpool_limits(limits=2):
        run(rebuild, semantic, output)


if __name__ == "__main__":
    main()

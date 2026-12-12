"""Run and verify the December 12 course plan on the frozen research data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits

from cpu_events import GPU, OUTPUT, ROOT, atomic_parquet
from experiments.course_formation import REFS, SCORE_START, diagnostics, formation
from experiments.course_market import absolute_response, legacy_bridge, market_analysis
from experiments.course_measurement import measurement, research_card
from experiments.measurement_pricing import fingerprints, save_csv
from experiments.narrative_measurement import indicators
from mechanisms.course_peer_network import PeerHistory
from rebuild_common import OUT, SEED


def sample_tables(audit, events, changes, formed, market, pool, price, old):
    sets = {"gpu_aligned": set(audit.event_id), "retained": set(events.event_id),
            "paired_change": set(changes.event_id), "formation_with_calibration": set(formed.event_id),
            "formation_holdout": set(formed.loc[formed.quarter.ge(SCORE_START), "event_id"]),
            "market_matched": set(market.event_id), "legacy_common": set(old.event_id),
            "new_common_train_pool": set(pool.event_id), "new_common_holdout": set(price.event_id)}
    membership = audit[["event_id", "issuer_id", "sector", "calendar_year", "filter", "time_suspect"]].copy()
    for key, ids in sets.items():
        membership[key] = membership.event_id.isin(ids)
    finance = market[["event_id", "log_mcap", "rd_missing_prior", "SUE", "latest_current_filed",
                      "event_date"]].copy()
    finance["prior_rd_available"] = finance.rd_missing_prior.eq(0)
    finance["strict_sue_available"] = finance.SUE.notna() & finance.latest_current_filed.lt(finance.event_date)
    joined = membership.merge(finance, on="event_id", how="left", validate="one_to_one")
    rows = []
    for key, ids in sets.items():
        data = joined.loc[joined[key]]
        for group, frame in [("all", data), *data.groupby(["sector", "calendar_year"], dropna=False)]:
            rows.append({"branch": key, "sector_or_all": group[0] if isinstance(group, tuple) else group,
                         "year": group[1] if isinstance(group, tuple) else None,
                         "n": len(frame), "issuers": frame.issuer_id.nunique(),
                         "market_cap_n": frame.log_mcap.notna().sum(), "median_log_mcap": frame.log_mcap.median(),
                         "rd_prior_available_n": frame.prior_rd_available.eq(True).sum(),
                         "strict_sue_available_n": frame.strict_sue_available.eq(True).sum(),
                         "time_suspect_n": frame.time_suspect.sum()})
    membership["market_exclusion"] = np.select(
        [membership["filter"].ne("kept"), ~membership.market_matched, ~membership.formation_with_calibration,
         ~membership.new_common_train_pool, ~membership.new_common_holdout],
        [membership["filter"], "unmatched_price_or_return_window", "insufficient_own_history",
         "formation_model_or_complete_window_unavailable", "outside_assessment_folds"],
        default="included")
    return membership, pd.DataFrame(rows)


def assert_no_future_change(events, edges, formed):
    date = pd.Timestamp("2024-07-01")
    test = events.local_call_date.lt(date)
    changed = events.assign(keyword=events.keyword.where(test, 1000))
    original, _ = PeerHistory(events, edges).exposure()
    mutated, _ = PeerHistory(changed, edges).exposure()
    pd.testing.assert_frame_equal(original.loc[test], mutated.loc[test], check_exact=True)
    for source in (events, changed):
        grouped = source.groupby("issuer_id").keyword
        check = pd.DataFrame({"last": grouped.shift(), "seasonal_last": grouped.shift(4),
                              "mean": grouped.transform(lambda y: y.shift().expanding().mean())})
        check["ma4"] = sum(grouped.shift(i) for i in range(1, 5)) / 4
        check["event_id"] = source.event_id
        reference = formed.loc[formed.local_call_date.lt(date)]
        assert np.allclose(reference[["last", "seasonal_last", "mean", "ma4"]],
                           check.set_index("event_id").loc[reference.event_id, ["last", "seasonal_last", "mean", "ma4"]])


def long_scores(wide, cols, actual, target, metadata):
    return wide[metadata + [actual, *cols]].melt(id_vars=[*metadata, actual], value_vars=cols,
                                                 var_name="model", value_name="prediction").rename(
        columns={actual: "actual"}).assign(target=target)


def forecast_files(formed, price, output):
    f = formed.dropna(subset=["fit_cutoff"]).assign(outcome_realized=lambda x: x.local_call_date)
    metadata = ["event_id", "issuer_id", "local_call_date", "event_date", "quarter", "state",
                "own_asof", "peer_asof", "fit_cutoff", "outcome_realized"]
    prob = [c for c in f if c.startswith(("F", "K"))]
    strength = [*REFS, *[c for c in f if c.startswith("hurdle_")]]
    atomic_parquet(pd.concat([
        long_scores(f, prob, "hit", "occurrence", metadata),
        long_scores(f, strength, "actual", "strength", metadata),
        long_scores(f, [c for c in f if c.startswith("mu_")], "actual", "positive_intensity", metadata),
    ], ignore_index=True).assign(fold=lambda x: x.quarter), output / "state_predictions.parquet")
    baseline_cols = set([*metadata, "event_week", "outcome", "actual", "label_plus60",
                         "market_fit_cutoff", "text_increment_B1", "text_increment_B5"])
    values = [c for c in price if c not in baseline_cols]
    p = price.melt(id_vars=[*metadata, "event_week", "outcome", "actual", "label_plus60", "market_fit_cutoff"],
                   value_vars=values, var_name="model", value_name="prediction")
    atomic_parquet(p.rename(columns={"outcome": "target"}).assign(fold=lambda x: x.quarter),
                   output / "market_predictions.parquet")


def verify_numeric(out, repeats):
    tables = out / "tables"
    form = pd.read_parquet(out / "state_predictions.parquet")
    test = form.loc[form.quarter.ge(SCORE_START)]
    p = pd.read_parquet(out / "market_predictions.parquet")
    for data in (form, p):
        assert not data.duplicated(["event_id", "model", "target", "fold"]).any()
        assert data.groupby(["fold", "target"]).event_id.nunique().eq(
            data.groupby(["fold", "target", "model"]).event_id.nunique().groupby(level=[0, 1]).min()).all()
        assert np.isfinite(data[["actual", "prediction"]]).all().all()
    assert p.groupby("target").event_id.apply(frozenset).nunique() == 1
    prob = test.query("target == 'occurrence'")
    assert prob.prediction.between(0, 1).all()
    assert prob.groupby("state").event_id.nunique().to_dict() == {0: 2679, 1: 695, 2: 1484}
    assert form.own_asof.lt(form.local_call_date).all()
    assert (form.peer_asof.isna() | form.peer_asof.lt(form.local_call_date)).all()
    expected = pd.read_csv(tables / "formation_metrics.csv").query("sample == 'all'").set_index("model")
    observed = (prob.actual - prob.prediction).pow(2).groupby(prob.model).mean()
    np.testing.assert_allclose(observed, expected.brier.reindex(observed.index), atol=1e-12)
    s = test.query("target == 'strength'")
    e = s.actual - s.prediction
    assert s.prediction.ge(0).all()
    expected = pd.read_csv(tables / "strength_metrics.csv").query("sample == 'all'").set_index("model")
    observed = pd.DataFrame({"rmse": e.pow(2).groupby(s.model).mean().pow(.5),
                             "mae": e.abs().groupby(s.model).mean()})
    np.testing.assert_allclose(observed, expected.loc[observed.index, ["rmse", "mae"]], atol=1e-12)
    returns = p[["target", "event_id", "actual"]].drop_duplicates()
    mean = returns.groupby("target").actual.mean()
    var = (returns.actual - returns.target.map(mean)).pow(2).groupby(returns.target).mean()
    loss = (p.actual - p.prediction).pow(2).groupby([p.target, p.model]).mean()
    for row in pd.read_csv(tables / "pricing_contrasts.csv").itertuples(index=False):
        np.testing.assert_allclose((loss[row.outcome, row.reference] - loss[row.outcome, row.model]) /
                                   var[row.outcome], row.delta_r2, atol=1e-12)
    split = pd.read_parquet(out / "market_split_audit.parquet").query("role != 'outer_test'")
    assert split.label_plus60.lt(split.required_before).all()
    pool = pd.read_parquet(out / "pricing_panel.parquet")
    assert (pool.F3 * pool.mu_gamma).ge(0).all()
    np.testing.assert_allclose(pool.strength, pool.strength_occurrence + pool.strength_positive, atol=1e-12)
    placebo = pd.read_csv(tables / "network_placebo.csv")
    assert placebo.groupby("method").size().to_dict() == {"degrees": repeats, "industry": repeats}
    assert placebo[["self_loops", "duplicate_edges"]].eq(0).all().all()
    return {"formation_calls": prob.event_id.nunique(), "market_calls": p.event_id.nunique(),
            "split_checks": len(split), "random_graphs": len(placebo),
            "checked": ["keys", "common support", "states", "probabilities", "own and peer dates",
                        "Brier", "RMSE", "MAE", "delta R2", "label realization", "surprise identity",
                        "placebo count and graph integrity"]}


def run(out, repeats):
    baseline = OUTPUT / "measurement-pricing"
    semantic = OUTPUT / "semantic-diagnostics"
    annotation = OUTPUT / "annotation-review"
    qa = OUTPUT / "qa-subquestions"
    frozen = pd.read_parquet(baseline / "narrative_forecasts.parquet")
    events, _, codes, code_ids = indicators(OUT, semantic)
    tables = out / "tables"
    tables.mkdir(exist_ok=True)
    copies = {"indicator_correlations": baseline / "tables/indicator_correlations.csv",
              "sae_atom_audit": baseline / "tables/sae_atom_audit.csv",
              "representation_comparison": OUT / "tables/representation_comparison.csv",
              "forest_holdout": OUT / "tables/blp_gates.csv",
              "hawkes_parameters": OUT / "tables/hawkes_parameters.csv"}
    for name, file in copies.items():
        save_csv(pd.read_csv(file), tables / f"{name}.csv")
    for k, t in measurement(events, codes, code_ids, OUT, semantic, baseline, annotation, qa, out).items():
        save_csv(t, tables / f"{k}.csv")
    print("E1 measurement and review packets ready", flush=True)
    market = pd.read_parquet(OUT / "panel.parquet")
    edges = pd.read_parquet(OUT / "peer_edges.parquet")
    formed, folds, placebo = formation(events, frozen, edges, repeats)
    assert_no_future_change(events, edges, formed)
    save_csv(folds, tables / "formation_folds.csv")
    save_csv(placebo, tables / "network_placebo.csv")
    placebos = []
    for method, group in placebo.groupby("method"):
        real = group.real_gain.iloc[0]
        placebos.append({"method": method, "repeats": len(group), "real_gain": real,
                         "higher_or_equal": group.brier_gain.ge(real).sum(),
                         "right_tail_share": (1 + group.brier_gain.ge(real).sum()) / (1 + len(group)),
                         "mean_changed_share": group.changed_share.mean(),
                         "mean_coverage": group.n_covered.mean(), "singleton_groups": group.singleton_groups.max()})
    save_csv(pd.DataFrame(placebos), tables / "network_placebo_summary.csv")
    for k, t in diagnostics(formed).items():
        save_csv(t, tables / f"{k}.csv")
    print("E2 and E3 formation and network comparisons ready", flush=True)
    pool, price, splits, results = market_analysis(market, events, frozen, formed, OUT, baseline)
    held = pool.loc[pool.event_id.isin(price.event_id)]
    results.update(legacy_bridge(market, held, frozen, OUT))
    for k, t in results.items():
        save_csv(t, tables / f"{k}.csv")
    atomic_parquet(pool, out / "pricing_panel.parquet")
    atomic_parquet(splits, out / "market_split_audit.parquet")
    forecast_files(formed, price, out)
    print("E4 and E5 market and bridge comparisons ready", flush=True)

    membership, support = sample_tables(
        pd.read_parquet(OUT / "events_audit.parquet"), events,
        pd.read_parquet(baseline / "within_issuer_changes.parquet"), formed, market, pool, price,
        pd.read_parquet(OUT / "pricing_scores.parquet", columns=["event_id"]))
    atomic_parquet(membership, out / "sample_membership.parquet")
    save_csv(support, tables / "sample_branches.csv")
    card = research_card(events, formed, price, semantic, edges)
    (out / "research_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")
    audit = verify_numeric(out, repeats)
    save_csv(absolute_response(held), tables / "market_response_magnitude.csv")
    audit["future_mutation"] = "own history and peer inputs unchanged for earlier calls"
    (out / "validation.json").write_text(json.dumps(audit, indent=2) + "\n")

    source = sorted(ROOT.glob("src/**/*.py"))
    baseline_receipt = json.loads((baseline / "run.json").read_text())
    input_files = [ROOT / path for path in baseline_receipt["inputs"]]
    input_files += [baseline / path for path in baseline_receipt["outputs"]]
    input_files += [baseline / "run.json", OUT / "pricing_scores.parquet", OUT / "tables/model_matrix.csv",
                    OUT / "tables/atom_top20_text.parquet", *copies.values(),
                    annotation / "sentence_context.parquet", annotation / "待人工裁决_句子.csv",
                    annotation / "待人工裁决_问答.csv", qa / "新留出_待人工盲审.csv"]
    inputs = fingerprints(sorted(set(input_files)))
    assert all(inputs[p] == digest for p, digest in baseline_receipt["inputs"].items())
    assert all(inputs[str((baseline / p).relative_to(ROOT))] == digest for p, digest in baseline_receipt["outputs"].items())
    assert fingerprints([ROOT / p for p in baseline_receipt["source"]]) == baseline_receipt["source"]
    payload = {"seed": SEED, "random_graphs_per_method": repeats, "input_sha256": inputs,
               "source_sha256": fingerprints(source),
               "outputs": {str(p.relative_to(out)): next(iter(fingerprints([p]).values()))
                           for p in sorted(out.rglob("*")) if p.is_file() and not p.name.startswith(".")}}
    (out / "run.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "course-assessment")
    parser.add_argument("--placebos", type=int, default=199, help="Per control. Use 199 for formal results.")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.placebos < 1:
        parser.error("At least one placebo draw is required")
    with FileLock(str(out / ".run.lock"), timeout=0), threadpool_limits(limits=1):
        if any(p.name != ".run.lock" for p in out.iterdir()):
            parser.error("Select a new output directory")
        run(out, args.placebos)


if __name__ == "__main__":
    main()

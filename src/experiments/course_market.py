"""E4–E5 on the shared market pool, preserving the legacy M5 contrast."""

import numpy as np
import pandas as pd
import exchange_calendars as xcals
from scipy.linalg import qr
from statsmodels.stats.multitest import multipletests

from experiments.interaction_tests import fixed_effects
from experiments.narrative_pricing import (
    block_draws, prepare_pricing, pricing_folds, pricing_forecasts, price_diagnostics,
)
from experiments.pricing_comparison import BASE, RELEASE_KEYS
from rebuild_common import OUTCOMES, legacy

MODELS = legacy("07_causal_models")
PANEL = legacy("06_build_panel")
SIGNALS = ["occurrence", "strength", "strength_occurrence", "strength_positive"]
EFFECTS = ["issuer_id", "industry_quarter"]


def estimate(frame, outcome, terms, controls=BASE, **meta):
    return [{"outcome": outcome, "weeks": frame.event_week.nunique(), **meta, **row}
            for row in fixed_effects(frame, outcome, terms, controls, EFFECTS)]


def market_analysis(market, events, frozen, formed, rebuild, baseline):
    pool, design, _ = prepare_pricing(market, events, frozen, rebuild)
    signals = formed[["event_id", "actual", "hit", "F3", "mu_gamma", "mu_history", "mu_tree",
                      "fit_cutoff", "state", "own_asof", "peer_asof"]].rename(columns={"actual": "y"})
    pool = pool.merge(signals, on="event_id", how="left", validate="one_to_one")
    m = market.set_index("event_id")
    meta_cols = ["after_close", "premarket", "time_suspect", "car_m20_m2"]
    pool = pool.join(m[meta_cols], on="event_id")
    eligible = pool.F3.notna()
    pool = pool.loc[eligible].reset_index(drop=True)
    design = {k: x[eligible] for k, x in design.items()}
    pool["occurrence"] = pool.hit - pool.F3
    pool["strength"] = pool.y - pool.F3 * pool.mu_gamma
    pool["strength_occurrence"] = pool.mu_gamma * pool.occurrence
    pool["strength_positive"] = pool.hit * (pool.y - pool.mu_gamma)
    assert np.allclose(pool.strength, pool.strength_occurrence + pool.strength_positive, atol=1e-12)
    assert pool.fit_cutoff.le(pool.local_call_date).all()
    strict = pool.latest_current_filed.lt(pool.event_date)
    pool["same_day_sue"] = pool.SUE.notna() & pool.latest_current_filed.eq(pool.event_date)
    pool["sue_available_same_day"] = pool.SUE.notna()
    pool["sue_available_strict"] = pool.SUE.notna() & strict
    pool["same_day_SUE"] = pool.SUE
    pool.loc[~strict, RELEASE_KEYS] = np.nan
    strict_finance = pool[BASE].join(pd.get_dummies(pool.sector, dtype=float)).to_numpy()
    width = design["finance"].shape[1]
    design = {k: np.column_stack([strict_finance, x[:, width:]]) for k, x in design.items()}
    for signal in ("occurrence", "strength"):
        design[signal] = np.column_stack([strict_finance, pool[signal]])

    price, folds, tuning = pricing_forecasts(pool, design)
    calendar = xcals.get_calendar("XNYS", start="2020-01-01", end="2026-12-31").sessions
    sessions = calendar.get_indexer(pool.event_date)
    horizons = dict(zip(OUTCOMES, (1, 20, 60)))
    pool["label_plus60"] = calendar[sessions + 60]
    metadata = pool[["event_id", "fit_cutoff", "local_call_date", "state", "own_asof", "peer_asof", "label_plus60"]]
    price = price.merge(metadata, on="event_id", validate="many_to_one")
    price["market_fit_cutoff"] = pd.PeriodIndex(price.quarter, freq="Q").start_time
    price["outcome_realized"] = calendar[calendar.get_indexer(price.event_date) + price.outcome.map(horizons)]
    split_rows = []
    for audit, train, test, inner in pricing_folds(pool):
        cutoff = audit["cutoff"]
        assert pool.label_plus60.iloc[train].lt(cutoff).all()
        for name, ids, limit in [("outer_train", train, cutoff), ("outer_test", test, cutoff),
                                  *[(f"inner_{i}_train", fit, pd.Period(audit[f"inner_{i}_quarter"]).start_time)
                                    for i, (fit, val) in enumerate(inner, 1)],
                                  *[(f"inner_{i}_validation", val, cutoff)
                                    for i, (fit, val) in enumerate(inner, 1)]]:
            if name != "outer_test":
                assert pool.label_plus60.iloc[ids].lt(limit).all()
            split_rows.append(pool.iloc[ids][["event_id", "label_plus60"]].assign(
                outer=audit["quarter"], role=name, required_before=limit))
        for outcome in OUTCOMES:
            price.loc[price.quarter.eq(audit["quarter"]) & price.outcome.eq(outcome),
                      "historical_mean"] = pool[outcome].iloc[train].mean()

    metrics, comparison = price_diagnostics(price, [*design, "historical_mean"])
    comparison["delta_r2_pp"] = 100 * comparison.delta_r2
    held = pool.loc[pool.event_id.isin(price.event_id)].copy()
    h = held.copy()
    h[SIGNALS] = (h[SIGNALS] - h[SIGNALS].mean()) / h[SIGNALS].std(ddof=0)
    associations = []
    for outcome in OUTCOMES:
        for signal_group in ([SIGNALS[0]], [SIGNALS[1]], SIGNALS[2:]):
            associations += estimate(h, outcome, signal_group, specification="strict")
    placebo_controls = [c for c in BASE if c not in ["mom_20d", "vol_60d", "turn_20d"]]
    associations += estimate(h, "car_m20_m2", ["occurrence"], placebo_controls,
                             specification="precall_placebo")
    associations += estimate(h.loc[~h.time_suspect], "car_0_1", ["occurrence"], specification="reliable_call_time")
    extended = h.join(events.set_index("event_id")[["ai_questions", "verification_proxy"]], on="event_id")
    extended = extended.merge(formed[["event_id", "peer_hit", "peer_missing"]], on="event_id", validate="one_to_one")
    associations += estimate(extended, "car_0_1", ["occurrence"],
                             [*BASE, "peer_hit", "peer_missing"], specification="precall_peers")
    associations += estimate(extended, "car_0_1", ["occurrence"],
                             [*BASE, "ai_questions", "verification_proxy"], specification="same_call_qa_machine_proxy")
    timing = []
    blocked = held[["event_id", "sue_available_strict", "sue_available_same_day", "same_day_sue"]].copy()
    for rule, sample, columns in [
        ("strict_all", h, BASE),
        ("same_day_allowed_all", h.assign(SUE=h.same_day_SUE).drop(columns=RELEASE_KEYS[1:]).join(
            m[RELEASE_KEYS[1:]].where(m.latest_current_filed.le(m.event_date), np.nan, axis=0), on="event_id"), BASE),
        ("strict_sue_with_indicator", h.assign(sue_known=h.sue_available_strict.astype(float)),
         [*BASE, "sue_known"]),
        ("strict_sue_complete_case", h.loc[h.sue_available_strict], BASE),
        ("allow_sue_complete_case", h.loc[h.sue_available_same_day].drop(columns=RELEASE_KEYS).join(
            m[RELEASE_KEYS].where(m.latest_current_filed.le(m.event_date), np.nan, axis=0), on="event_id"), BASE),
    ]:
        # fixed_effects adds indicators for missing inputs in every applicable specification.
        if rule == "strict_sue_with_indicator":
            sample = sample.assign(SUE=sample.SUE.fillna(0))
        timing += estimate(sample, "car_0_1", ["occurrence"], columns, rule=rule,
                           n_same_day=int(sample.same_day_sue.sum()),
                           n_strict=int(sample.sue_available_strict.sum()))
    associations = pd.DataFrame(associations)
    mask = associations.p.notna()
    associations.loc[mask, "holm_p"] = multipletests(associations.loc[mask, "p"], method="holm")[1]

    stability = {}
    for label, records in [("current", price), ("frozen", pd.read_parquet(
            baseline / "pricing_predictions.parquet"))]:
        immediate = records.loc[records.outcome.eq("car_0_1")].copy()
        immediate["event_week_label"] = immediate.event_date.dt.to_period("W-SUN").astype(str)
        for kind, key in [("weekly", "event_week_label"), ("issuer", "issuer_id"), ("quarterly", "quarter")]:
            stability.setdefault(kind + "_influence", []).append(influence(immediate, key).assign(batch=label))
        immediate["gain"] = (immediate.actual - immediate.finance) ** 2 - (immediate.actual - immediate.supervised_B5) ** 2
        stability.setdefault("extreme_influence", []).append(immediate[["event_id", "event_date", "actual", "gain"]]
                                                              .assign(batch=label).sort_values("gain"))
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in stability.items()}
    tables.update(pricing_accuracy=metrics, pricing_contrasts=comparison, pricing_folds=folds, pricing_tuning=tuning,
                  pricing_associations=associations, sue_timing=pd.DataFrame(timing), sue_event_audit=blocked,
                  pricing_block_sensitivity=block_sensitivity(price, design))
    return pool, price, pd.concat(split_rows, ignore_index=True), tables


def block_sensitivity(price, design):
    rows = []
    for outcome, lengths in {"bhar_2_20": (4, 6, 8), "bhar_2_60": (10, 14, 18)}.items():
        block = price.loc[price.outcome.eq(outcome)]
        weeks = block.event_date.dt.to_period("W-SUN")
        x = block[list(design)].rsub(block.actual, axis=0).pow(2)
        totals = x.assign(y=block.actual, y2=block.actual ** 2, n=1).groupby(weeks).sum()
        totals = totals.reindex(pd.period_range(weeks.min(), weeks.max(), freq="W-SUN"), fill_value=0)
        for length in lengths:
            boot = pd.DataFrame(totals.to_numpy()[block_draws(len(totals), length)].sum(axis=1), columns=totals.columns)
            denom = boot.y2 - boot.y ** 2 / boot.n
            for key in ("occurrence", "strength", "supervised_B5"):
                low, high = np.quantile(((boot.finance - boot[key]) / denom)[denom.gt(0)], [.025, .975])
                rows.append({"outcome": outcome, "block_weeks": length, "model": key, "n": len(block),
                             "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def influence(frame, key):
    gain = (frame.actual - frame.finance) ** 2 - (frame.actual - frame.supervised_B5) ** 2
    total = gain.sum()
    rows = []
    for value, group in frame.groupby(key):
        remainder = frame.loc[frame[key].ne(value)]
        rows.append({"unit": value, "excluded_n": len(group), "remaining_n": len(remainder),
                     "net_squared_gain": gain.loc[group.index].sum(),
                     "share_net_gain": gain.loc[group.index].sum() / total,
                     "delta_r2_full": gain.mean() / frame.actual.var(ddof=0),
                     "delta_r2_excluded": gain.loc[remainder.index].mean() / remainder.actual.var(ddof=0)})
    return pd.DataFrame(rows)


def legacy_bridge(market, held, frozen, rebuild):
    old = pd.read_parquet(rebuild / "pricing_scores.parquet")
    old = old.merge(market[["event_id", *OUTCOMES]], on="event_id", validate="one_to_one")
    rows = []
    for outcome in OUTCOMES:
        for step, sample in [("A", old), ("B_fixed_residuals", old.loc[old.event_id.isin(held.event_id)])]:
            t, y = sample.t_ai_residual, sample[outcome + "_residual"]
            rows.append({"step": step, "outcome": outcome, "treatment": "old_prequarter_joint_sae",
                         "controls": "legacy_text_deconfounded", "scale": "historic_prequarter_sd", "n": len(sample),
                         "issuers": sample.issuer_id.nunique(), "weeks": sample.event_week.nunique(),
                         "residual_variance": t.var(ddof=0), "positive_propensity_min": sample.t_ai_propensity.min(),
                         "positive_propensity_max": sample.t_ai_propensity.max(),
                         **MODELS.regression(sample, t, y)})
    published = pd.read_csv(rebuild / "tables/model_matrix.csv").query(
        "model == 'M5 Text-Deconfounded Purged DML' and treatment == 't_ai'")
    check = pd.DataFrame(rows).query("step == 'A'").merge(published, on="outcome")
    assert len(check) == 3 and np.allclose(check.estimate_x, check.estimate_y, atol=1e-12)
    all_m5 = pd.read_csv(rebuild / "tables/model_matrix.csv").query("model == 'M5 Text-Deconfounded Purged DML'")
    corrected = multipletests(all_m5.p, method="holm")[1]
    assert np.allclose(corrected, all_m5.p_holm)
    corrected = dict(zip(all_m5.loc[all_m5.treatment.eq("t_ai"), "outcome"],
                         corrected[all_m5.treatment.eq("t_ai")]))
    for row in rows:
        if row["step"] == "A":
            row["legacy_model_holm_p"] = corrected[row["outcome"]]
    sample = market.loc[market.event_id.isin(set(held.event_id) & set(old.event_id))].copy().reset_index(drop=True)
    sample = sample.merge(held[["event_id", "occurrence"]], on="event_id", validate="one_to_one")
    # Use the frozen joint innovation's per-quarter historical SD and centering.
    for name, feature in [("prepared", market.ai_prepared - market.lag_ai),
                          ("qa", market.ai_qa - market.lag_qa)]:
        normalized = pd.Series(np.nan, index=market.index)
        for quarter, current in market.groupby("quarter"):
            before = market.quarter.lt(quarter)
            joint_sd = market.loc[before, "raw_innovation"].std(ddof=0)
            if before.sum() >= 40 and joint_sd > 0:
                normalized.loc[current.index] = (feature.loc[current.index] - feature.loc[before].mean()) / joint_sd
        sample = sample.join(pd.Series(normalized.to_numpy(), index=market.event_id, name=name), on="event_id")
    assert np.allclose(sample.t_ai, (sample.prepared + sample.qa) / 2, atol=1e-10)
    sae = frozen.query("target == 'sae'").set_index("event_id")
    for expectation in ("mean", "ses", "lightgbm_own"):
        name = "sae_" + expectation
        residual = (sae.actual - sae[expectation]).rename(name)
        scale = market.set_index("event_id").join(residual).reset_index()
        # For E, the same reference spread of the preparation-only historical innovation
        # is used across all three expectation models in each quarter.
        spread = {q: (market.ai_prepared - market.lag_ai).loc[market.quarter.lt(q)].std(ddof=0)
                  for q in scale.quarter.unique()}
        scale[name] /= scale.quarter.map(spread)
        sample = sample.join(scale.set_index("event_id")[name], on="event_id")
    sample = sample.dropna(subset=["prepared", "qa", "sae_mean", "sae_ses", "sae_lightgbm_own"]).reset_index(drop=True)
    assert len(sample) >= 500
    splits = list(MODELS.holdout(sample))
    folds = pd.DataFrame([{"fold": i, "n_train": len(train), "n_test": len(test),
                           "test_first": sample.event_date.iloc[test].min(),
                           "test_last": sample.event_date.iloc[test].max()}
                          for i, (train, test) in enumerate(splits, 1)])
    strict = sample.copy()
    strict.loc[~strict.latest_current_filed.lt(strict.event_date), RELEASE_KEYS] = np.nan
    controls = {k: MODELS.controls(s, soft=True) for k, s in [("legacy", sample), ("strict", strict)]}
    jobs = [("B_refit", "t_ai", "legacy"), ("C_strict_finance", "t_ai", "strict"),
            ("D_prepared", "prepared", "strict"), ("D_qa", "qa", "strict"), ("D_combined", "t_ai", "strict"),
            *[(f"E_{x}", f"sae_{x}", "strict") for x in ("mean", "ses", "lightgbm_own")],
            ("F_keyword_DML", "occurrence", "strict")]
    # The historical DML bridge retains the legacy two-sided purged splits.
    # The forward prediction experiment uses only realized past labels.
    make = lambda: MODELS.boost(2)
    y = sample.car_0_1.to_numpy()
    yr = {k: y - MODELS.predictions(x, y, splits, make) for k, x in controls.items()}
    tr = {}
    for step, name, kind in jobs:
        x = controls[kind]
        t = sample[name].to_numpy()
        if (name, kind) not in tr:
            tr[name, kind] = t - MODELS.predictions(x, t, splits, make)
        r = tr[name, kind]
        rows.append({"step": step, "outcome": "car_0_1", "treatment": name, "controls": kind,
                     "scale": "raw_probability" if name == "occurrence" else "historic_prequarter_sd",
                     "n": len(t), "issuers": sample.issuer_id.nunique(), "weeks": sample.event_week.nunique(),
                     "residual_variance": np.var(r), "residual_variance_ratio": np.var(r) / np.var(t),
                     "min_train": folds.n_train.min(), **MODELS.regression(sample, r, yr[kind])})
    # Partial out the same controls and dummy columns linearly for the FE comparison.
    from sklearn.impute import SimpleImputer

    imputed = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True).fit_transform(
        controls["strict"])
    imputed = MODELS.FoldWinsorizer().fit_transform(imputed)
    center = imputed - imputed.mean(axis=0)
    _, triangular, order = qr(center, mode="economic", pivoting=True)
    basis = center[:, order[:len(triangular.diagonal())][np.abs(triangular.diagonal()) > 1e-9]]
    for name in ("sae_lightgbm_own", "occurrence"):
        design = np.column_stack([np.ones(len(sample)), sample[name], basis])
        rows.append({"step": "F_fixed_effects", "outcome": "car_0_1", "treatment": name,
                     "n": len(sample), "issuers": sample.issuer_id.nunique(), "weeks": sample.event_week.nunique(),
                     "scale": "raw_probability" if name == "occurrence" else "historic_prequarter_sd",
                     "controls": "strict", **MODELS.coefficient(*MODELS.clustered_fit(y, design, sample), 1)})
    result = pd.DataFrame(rows)
    for outcome, group in result.groupby("outcome"):
        result.loc[group.index, "change_from_A"] = group.estimate - group.estimate.iloc[0]
    return {"pricing_bridge": result, "pricing_bridge_folds": folds}


def absolute_response(held):
    """E6, run only after P0 program checks pass."""
    data = held.assign(abs_car=held.car_0_1.abs(), abs_surprise=held.occurrence.abs())
    all_data = (data.abs_surprise - data.abs_surprise.mean()) / data.abs_surprise.std(ddof=0)
    data["abs_surprise"] = all_data
    rows = []
    for key, frame in [("all", data), ("premarket", data.loc[data.premarket & ~data.time_suspect]),
                       ("after_close", data.loc[data.after_close & ~data.time_suspect])]:
        for label, controls in [("matched_directed_car_controls", BASE),
                                ("omit_prior_volatility", [c for c in BASE if c != "vol_60d"])]:
            rows += estimate(frame, "abs_car", ["abs_surprise"], controls, sample=key, specification=label)
    results = pd.DataFrame(rows)
    valid = results.p.notna()
    results.loc[valid, "holm_p"] = multipletests(results.loc[valid, "p"], method="holm")[1]
    return results

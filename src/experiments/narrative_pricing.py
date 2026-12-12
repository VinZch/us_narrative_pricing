"""Common-sample pricing for pre-call surprises and return-supervised text."""

import numpy as np
import pandas as pd
import exchange_calendars as xcals
from statsmodels.stats.multitest import multipletests

from experiments.interaction_tests import fixed_effects
from experiments.narrative_measurement import TARGETS
from experiments.pricing_comparison import BASE, RELEASE_KEYS
from rebuild_common import OUTCOMES, SEED, legacy


FORWARD = legacy("08_robustness_plots")
CANDIDATES = ("mean", "simple", "lightgbm_context", "lightgbm_network")
HORIZON_WEEKS = {"car_0_1": 4, "bhar_2_20": 6, "bhar_2_60": 14}
FIRST_PRICE = pd.Timestamp("2024-01-01")


def prepare_pricing(market, events, forecasts, rebuild):
    scores = forecasts[["event_id", "target", *CANDIDATES]].copy()
    for model in CANDIDATES:
        scores[model] = forecasts.actual - forecasts[model]
    wide = scores.pivot(index="event_id", columns="target", values=list(CANDIDATES)).reorder_levels([1, 0], axis=1)
    wide.columns = ["_".join(col) for col in wide.columns]
    frame = market[["event_id", "event_date", "latest_current_filed", "raw_innovation", *BASE, *OUTCOMES]]
    keys = ["event_id", "issuer_id", "local_call_date", "quarter", "event_week", "sector", "industry_quarter"]
    pool = frame.merge(events[keys], on="event_id", validate="one_to_one").join(wide, on="event_id")
    if len(pool) != len(market):
        raise ValueError("Market panel contains unmatched events")
    # SEC Company Facts dates have no intraday availability guarantee.
    known = pool.latest_current_filed.le(pool.event_date)
    pool.loc[~known, RELEASE_KEYS] = np.nan
    pool = pool.replace([np.inf, -np.inf], np.nan)
    pool = pool.dropna(subset=[*wide.columns, "raw_innovation", *OUTCOMES]).sort_values(
        ["event_date", "event_id"]).reset_index(drop=True)
    pool = pool.rename(columns={"raw_innovation": "legacy_sae"})
    controls = pool[BASE].join(pd.get_dummies(pool.sector, dtype=float)).to_numpy()
    specs = {name: [name] for name in (*wide.columns, "legacy_sae")}
    for method in ("simple", "lightgbm_network"):
        specs[f"joint_{method}"] = [f"{target}_{method}" for target in TARGETS]
    design = {"finance": controls}
    for name, terms in specs.items():
        design[name] = np.column_stack([controls, pool[terms]])
    with np.load(rebuild / "representations.npz", allow_pickle=False) as states:
        order = pd.Index(states["event_id"]).get_indexer(pool.event_id)
        if (order < 0).any():
            raise ValueError("Pricing input is missing a return-supervised representation")
        for name in ("B1", "B5"):
            codes = states[name][order].reshape(len(pool), -1)
            if not np.isfinite(codes).all():
                raise ValueError(f"Invalid return-supervised {name} features")
            design[f"supervised_{name}"] = np.column_stack([controls, codes])
    return pool, design, specs


def pricing_folds(pool):
    calendar = xcals.get_calendar("XNYS", start="2020-01-01", end="2026-12-31").sessions
    positions = calendar.get_indexer(pool.event_date)
    if (positions < 0).any():
        raise ValueError("Pricing reaction dates must all be NYSE sessions")
    label_end = calendar[positions + 60]
    past = []
    for quarter, block in pool.groupby("quarter", sort=True):
        cutoff = pd.Period(quarter).start_time
        test = block.index.to_numpy()
        if (block.event_date < cutoff).any():
            raise ValueError("Reaction session precedes its call quarter")
        train = np.flatnonzero((label_end < cutoff) & pool.local_call_date.lt(cutoff))
        if len(train) < 200:
            continue
        realized = [(q, fit, val[label_end[val] < cutoff]) for q, fit, val in past]
        folds = [fold for fold in realized if len(fold[2]) >= 25][-3:]
        if cutoff >= FIRST_PRICE and len(folds) == 3:
            audit = {"quarter": quarter, "cutoff": cutoff, "n_fit": len(train), "n_test": len(test),
                     "last_fit_label_plus60": label_end[train].max(),
                     "first_test_session": block.event_date.min(), "last_test_session": block.event_date.max()}
            for i, (q, fit, val) in enumerate(folds, 1):
                inner_cutoff = pd.Period(q).start_time
                if not label_end[fit].max() < inner_cutoff <= pool.event_date.iloc[val].min():
                    raise ValueError("Look-ahead in pricing tuning fold")
                audit.update({f"inner_{i}_quarter": q, f"inner_{i}_n": len(val),
                              f"inner_{i}_last_fit_label": label_end[fit].max(),
                              f"inner_{i}_last_validation_label": label_end[val].max()})
            yield audit, train, test, [(fit, val) for _, fit, val in folds]
        past.append((quarter, train, test))


def pricing_forecasts(pool, design):
    records, audits, tuning_rows = [], [], []
    keys = ["event_id", "issuer_id", "event_week", "event_date", "quarter"]
    for audit, train, test, inner in pricing_folds(pool):
        audits.append(audit)
        for outcome in OUTCOMES:
            y = pool[outcome].to_numpy()
            block = pool.iloc[test][keys].assign(outcome=outcome, actual=y[test])
            for model, x in design.items():
                prediction, _, tuning = FORWARD.tuned_forward_ridge(x, y, train, test, inner)
                block[model] = prediction
                tuning_rows.extend({"outcome": outcome, "quarter": audit["quarter"], "model": model, **item}
                                   for item in tuning)
            for representation in ("B1", "B5"):
                block[f"text_increment_{representation}"] = block[f"supervised_{representation}"] - block.finance
            records.append(block)
    if not records:
        raise ValueError("No common pricing holdout with three realized validation folds")
    scores = pd.concat(records, ignore_index=True)
    if not np.isfinite(scores[list(design)].to_numpy()).all():
        raise ValueError("All pricing specifications must score the same rows")
    if not scores.groupby("event_id").size().eq(len(OUTCOMES)).all():
        raise ValueError("Pricing holdout must be identical across return windows")
    return scores, pd.DataFrame(audits), pd.DataFrame(tuning_rows)


def block_draws(weeks, block_length):
    """Circular moving blocks of calendar weeks, shared by every pricing model."""
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, weeks, size=(2000, int(np.ceil(weeks / block_length))))
    return ((starts[..., None] + np.arange(block_length)) % weeks).reshape(len(starts), -1)[:, :weeks]


def price_diagnostics(scores, models):
    metrics, contrasts = [], []
    comparisons = [*(("finance", model) for model in models if model != "finance"),
                   *((f"{target}_lightgbm_context", f"{target}_lightgbm_network") for target in TARGETS),
                   *((f"keyword_{method}", f"sae_{method}") for method in CANDIDATES),
                   ("supervised_B1", "supervised_B5")]
    for outcome, data in scores.groupby("outcome", sort=False):
        actual = data.actual
        error = data[list(models)].rsub(actual, axis=0)
        mse, mae = error.pow(2).mean(), error.abs().mean()
        for period, sample in [("all", data), *data.groupby("quarter")]:
            residual = sample[list(models)].rsub(sample.actual, axis=0)
            variance = sample.actual.sub(sample.actual.mean()).pow(2).mean()
            metrics.extend({"outcome": outcome, "period": period, "model": name, "n": len(sample),
                            "rmse": np.sqrt(residual[name].pow(2).mean()), "mae": residual[name].abs().mean(),
                            "r2_oos": 1 - residual[name].pow(2).mean() / variance} for name in models)
        weeks = data.event_date.dt.to_period("W-SUN")
        calendar = pd.period_range(weeks.min(), weeks.max(), freq="W-SUN")
        totals = error.pow(2).assign(y=actual, y2=actual.pow(2), n=1).groupby(weeks).sum().reindex(
            calendar, fill_value=0)
        block_size = HORIZON_WEEKS[outcome]
        draws = block_draws(len(calendar), block_size)
        boot = totals.to_numpy()[draws].sum(axis=1)
        boot = pd.DataFrame(boot, columns=totals.columns)
        denominator = boot.y2 - boot.y.pow(2) / boot.n
        valid = denominator > 0
        variance = actual.sub(actual.mean()).pow(2).mean()
        point = np.asarray([(mse[reference] - mse[model]) / variance for reference, model in comparisons])
        gains = np.column_stack([(boot.loc[valid, reference] - boot.loc[valid, model]) / denominator[valid]
                                 for reference, model in comparisons])
        spread = gains.std(axis=0, ddof=1)
        error = np.divide(abs(gains - point), spread, out=np.zeros_like(gains), where=spread > 0)
        # Max across comparisons within each window, Bonferroni across the three windows.
        critical = np.quantile(error.max(axis=1), 1 - .05 / len(OUTCOMES))
        raw_low, raw_high = np.quantile(gains, [.025, .975], axis=0)
        for i, (reference, model) in enumerate(comparisons):
            contrasts.append({"outcome": outcome, "reference": reference, "model": model,
                              "n": len(data), "n_issuers": data.issuer_id.nunique(),
                              "event_weeks": weeks.nunique(), "calendar_weeks": len(calendar),
                              "bootstrap_block_weeks": block_size,
                              "delta_r2": point[i], "ci_low": raw_low[i], "ci_high": raw_high[i],
                              "family_ci_low": point[i] - critical * spread[i],
                              "family_ci_high": point[i] + critical * spread[i],
                              "delta_mse": mse[reference] - mse[model], "delta_mae": mae[reference] - mae[model]})
    return pd.DataFrame(metrics), pd.DataFrame(contrasts)


def pricing_associations(pool, scores, specs):
    held_out = pool.loc[pool.event_id.isin(scores.event_id)].copy()
    terms = sorted({term for terms in specs.values() for term in terms})
    held_out[terms] = (held_out[terms] - held_out[terms].mean()) / held_out[terms].std(ddof=0)
    if not np.isfinite(held_out[terms].to_numpy()).all():
        raise ValueError("Pricing surprise lacks variation on the common holdout")
    rows = []
    for outcome in OUTCOMES:
        for name, terms in specs.items():
            estimates = fixed_effects(held_out, outcome, terms, BASE, ["issuer_id", "industry_quarter"])
            rows.extend({"outcome": outcome, "model": name,
                         "n_event_weeks": held_out.event_week.nunique(), **fit} for fit in estimates)
    estimates = pd.DataFrame(rows)
    estimates["holm_p"] = np.nan
    mask = estimates.p.notna()
    estimates.loc[mask, "holm_p"] = multipletests(estimates.loc[mask, "p"], method="holm")[1]
    return estimates

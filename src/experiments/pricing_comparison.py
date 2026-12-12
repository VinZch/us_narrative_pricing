"""Compare financial and narrative specifications on identical and maximum support."""

import numpy as np
import pandas as pd
import exchange_calendars as xcals
from sklearn.metrics import r2_score

from rebuild_common import SEED, legacy


MODELS = legacy("07_causal_models")
RELEASE_KEYS = ["SUE", "rev_yoy", "eps_yoy", "gross_margin_change", "net_margin_change"]
MARKET_CONTROLS = ["log_mcap", "bm", "lev", "roa", "mom_20d", "vol_60d", "turn_20d"]
BASE = [*RELEASE_KEYS, *MARKET_CONTROLS]
QNA = ("ai_surprise_ridge", "verification_proxy")
CROWD = ("ai_surprise_ridge", "crowding")
TRIPLE = (*QNA, "crowding")


def interactions(panel, terms):
    from itertools import combinations

    design = {}
    for width in range(2, len(terms) + 1):
        for subset in combinations(terms, width):
            name = "_x_".join(subset)
            design[name] = panel[list(subset)].prod(axis=1, skipna=False)
    return panel.assign(**design)


def prepare_pricing(pricing, features, sue):
    frame = pricing.merge(features.drop(columns=["issuer_id", "local_call_date", "sector", "quarter", "symbol", "event_week"]),
                          on="event_id", validate="one_to_one")
    if len(frame) != len(pricing):
        raise ValueError("A market event is missing narrative features")
    frame = frame.merge(sue[["event_id", "score_B5"]].rename(columns={"score_B5": "sue_text_b5"}),
                        on="event_id", validate="one_to_one", how="left")
    known = frame.latest_current_filed.le(frame.event_date)
    frame.loc[~known, RELEASE_KEYS] = np.nan
    frame["ai_local_sentiment"] = frame.sentiment_pos - frame.sentiment_neg
    frame["post_chatgpt"] = frame.local_call_date.gt(pd.Timestamp("2022-11-30")).astype(float)
    frame["ai_surprise_ridge_x_post_chatgpt"] = frame.ai_surprise_ridge * frame.post_chatgpt
    frame["ai_surprise_ridge_x_evasion_proxy"] = frame.ai_surprise_ridge * frame.evasion_proxy
    frame["industry_quarter"] = frame.industry + "/" + frame.quarter
    return interactions(frame, TRIPLE).replace([np.inf, -np.inf], np.nan).sort_values(
        ["event_date", "event_id"]).reset_index(drop=True)


def specifications():
    m3 = ["ai_surprise_ridge"]
    m5 = [*m3, "opportunity", "adoption", "opportunity_surprise_ridge", "adoption_surprise_ridge"]
    return {
        "M0": [], "M1": ["ai"], "M2": ["ai_historical_surprise"], "M3": m3,
        "M4": [*m3, "ai_local_sentiment", "risk"],
        "M5": m5, "M6": [*m5, "verification_proxy", "crowding",
                         "_x_".join(QNA), "_x_".join(CROWD)],
        "M3_LightGBM": ["ai_surprise_lightgbm"],
        "legacy_SAE": ["raw_innovation"],
    }


def forecast(panel, controls, direction, outcome, session_end, mask):
    y = panel[outcome].to_numpy()
    def fit(x):
        return MODELS.ridge_model().fit(x[train], y[train]).predict(x[test])
    model = np.full(len(panel), np.nan)
    baseline = np.full(len(panel), np.nan)
    for quarter, block in panel.loc[mask].groupby("quarter", sort=True):
        cutoff = pd.Period(quarter, freq="Q").start_time
        if cutoff < pd.Timestamp("2023-01-01"):
            continue
        train = mask & panel.local_call_date.lt(cutoff).to_numpy() & (session_end < cutoff)
        if train.sum() < 125:
            continue
        test = block.index
        baseline[test] = fit(controls)
        model[test] = fit(direction) if direction is not controls else baseline[test]
    return baseline, model


def date_bootstrap(panel, name, rng):
    """Resample entire NYSE reaction dates jointly across both forecasts."""
    y = panel.actual.to_numpy()
    grouped = panel.assign(
        y2=y ** 2, model_sq=(y - panel.forecast) ** 2,
        baseline_sq=(y - panel.baseline) ** 2,
        model_abs=np.abs(y - panel.forecast),
        baseline_abs=np.abs(y - panel.baseline)).groupby("event_date")
    if grouped.ngroups < 2:
        return {"model": name, "bootstrap_dates": grouped.ngroups}
    columns = ["actual", "y2", "model_sq", "baseline_sq", "model_abs", "baseline_abs"]
    sums = grouped[columns].sum().join(grouped.size().rename("n")).to_numpy()
    draws = rng.integers(0, len(sums), (1500, len(sums)))
    a, a2, sse, sse0, sae, sae0, n = sums[draws].sum(axis=1).T
    denominator = a2 - a ** 2 / n
    delta_r2 = np.divide(sse0 - sse, denominator, out=np.full(len(n), np.nan), where=denominator > 0)
    lo, hi = np.nanquantile(delta_r2, [.025, .975])
    mse_lo, mse_hi = np.quantile((sse - sse0) / n, [.025, .975])
    mae_lo, mae_hi = np.quantile((sae - sae0) / n, [.025, .975])
    return {"model": name, "bootstrap_dates": len(sums), "delta_r2_low": lo, "delta_r2_high": hi,
            "delta_mse_low": mse_lo, "delta_mse_high": mse_hi, "delta_mae_low": mae_lo,
            "delta_mae_high": mae_hi}


def forward_pricing(panel):
    specs = specifications()
    primary = {name: terms for name, terms in specs.items() if name in [f"M{i}" for i in range(7)]}
    calendar = xcals.get_calendar("XNYS", start="2020-01-01", end="2026-12-31").sessions
    positions = calendar.searchsorted(panel.event_date)
    if not np.array_equal(calendar[positions], panel.event_date):
        raise ValueError("Market event is not a candidate trading session")
    realization = calendar[positions + 1]
    dummies = pd.get_dummies(panel.sector, dtype=float)
    controls = np.column_stack([panel[BASE], dummies])
    y = panel.car_0_1.to_numpy()
    common_terms = sorted({term for extra in primary.values() for term in extra})
    available = np.isfinite(y) & panel.local_call_date.ge("2022-01-01").to_numpy()
    common = available & panel[common_terms].notna().all(axis=1).to_numpy()
    peer = available & panel[["ai_surprise_ridge", "sue_text_b5", "raw_innovation"]].notna().all(axis=1).to_numpy()
    rng = np.random.default_rng(SEED)
    estimates, forecasts = [], []
    for sample, sample_specs, eligible in (("common_M0_M6", primary, common), ("maximum", specs, available),
                                           ("score_comparison", {k: specs[k] for k in ("M2", "M3",
                                            "M3_LightGBM", "legacy_SAE")}, peer)):
        for name, terms in sample_specs.items():
            mask = eligible & panel[terms].notna().all(axis=1).to_numpy()
            x = np.column_stack([controls, panel[terms]]) if terms else controls
            baseline, prediction = forecast(panel, controls, x, "car_0_1", realization, mask)
            valid = np.isfinite(prediction)
            if valid.sum() < 2:
                estimates.append({"sample": sample, "model": name, "n_available": int(mask.sum()), "n_oos": 0})
                continue
            block = panel.loc[valid, ["event_id", "event_date", "quarter"]].assign(
                actual=y[valid], baseline=baseline[valid], forecast=prediction[valid], sample=sample, model=name)
            forecasts.append(block)
            r2 = r2_score(block.actual, block.forecast)
            r2_base = r2_score(block.actual, block.baseline)
            estimates.append({
                "sample": sample, "n_available": int(mask.sum()), "n_oos": len(block),
                "r2": r2, "r2_baseline": r2_base, "delta_r2": r2 - r2_base,
                "delta_mse": ((block.actual - block.forecast) ** 2
                              - (block.actual - block.baseline) ** 2).mean(),
                "delta_mae": (np.abs(block.actual - block.forecast) - np.abs(block.actual - block.baseline)).mean(),
                **date_bootstrap(block, name, rng)})
    return pd.DataFrame(estimates), pd.concat(forecasts, ignore_index=True)


def paired_benchmark(scores):
    """Use the frozen SUE.txt forecasts to compare the same dates and rows."""
    scores = scores.copy()
    rng = np.random.default_rng(SEED)
    rows = []
    for contrast in ("B1", "B2_dense", "B2", "B3", "B4", "financial_baseline"):
        alternative = f"score_{contrast}"
        if alternative not in scores and contrast == "financial_baseline":
            scores[alternative] = 0.
        view = scores.dropna(subset=["score_B5", alternative, "car_0_1", "baseline_return"])
        block = view[["event_date"]].assign(actual=view.car_0_1,
                    baseline=view.baseline_return + view[alternative], forecast=view.baseline_return + view.score_B5)
        rows.append({"contrast": contrast, "n": len(block),
                     "delta_r2": r2_score(block.actual, block.forecast) - r2_score(block.actual, block.baseline),
                     **date_bootstrap(block, "B5", rng)})
    return pd.DataFrame(rows)


def quintile_diagnostics(panel):
    """Set thresholds with prior-quarter scores and cluster the group comparisons."""
    rows, tests = [], []
    for score in ("ai", "ai_historical_surprise", "ai_surprise_ridge", "sue_text_b5"):
        data = panel[["event_date", "event_week", "issuer_id", "quarter", "local_call_date",
                      score, "car_0_1", "bhar_2_20", "bhar_2_60"]].dropna(subset=[score]).copy()
        data["quintile"] = np.nan
        for quarter, block in data.groupby("quarter", sort=True):
            start = pd.Period(quarter).start_time
            if start < pd.Timestamp("2023-01-01"):
                continue
            past = data.loc[data.local_call_date.lt(start), score]
            if len(past) < 100:
                continue
            cuts = past.quantile([.2, .4, .6, .8]).to_numpy()
            data.loc[block.index, "quintile"] = 1 + cuts.searchsorted(block[score], side="left")
        for outcome in ("car_0_1", "bhar_2_20", "bhar_2_60"):
            valid = data.dropna(subset=["quintile", outcome])
            for q, block in valid.groupby("quintile"):
                rows.append({"score": score, "outcome": outcome, "quintile": int(q), "n": len(block),
                             "mean": block[outcome].mean()})
            tails = valid.loc[valid.quintile.isin([1, 5])]
            if tails.quintile.nunique() == 2:
                estimate = MODELS.regression(tails, tails.quintile.eq(5), tails[outcome])
                tests.append({"score": score, "outcome": outcome, "n": len(tails), **estimate})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def paired_narrative_forecasts(forecasts, sue):
    """Compare new forecasts and frozen SUE.txt predictions on the same outcomes."""
    rows = []
    original = sue[["event_id", "baseline_return", "score_B5"]].dropna()
    rng = np.random.default_rng(SEED)
    selected = forecasts.loc[forecasts["sample"].eq("score_comparison")]
    for name, block in selected.groupby("model"):
        scores = block.merge(original, on="event_id", how="inner", validate="one_to_one")
        baseline = scores.baseline_return + scores.score_B5
        sample = scores[["actual", "forecast", "event_date"]].assign(baseline=baseline)
        rows.append({"n": len(sample), "delta_r2_vs_sue_text": r2_score(sample.actual, sample.forecast)
                     - r2_score(sample.actual, sample.baseline), **date_bootstrap(sample, name, rng)})
    return pd.DataFrame(rows)

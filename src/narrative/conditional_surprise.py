"""Forecast narrative intensity from disclosures observable before the call."""

import numpy as np
import pandas as pd

from mechanisms.narrative_crowding import network_exposure, trailing_heat
from narrative.economic_taxonomy import ECONOMIC
from rebuild_common import legacy


TARGETS = ("ai", *ECONOMIC)
MODELS = legacy("07_causal_models")
USE = ("SUE", "rev_yoy", "eps_yoy", "log_mcap", "roa", "lev", "bm", "capex_intensity")
PREDICT_FROM = pd.Timestamp("2022-01-01")


def build_features(audit, measures, market, edges):
    events = audit.loc[audit["filter"].eq("kept"), ["event_id", "issuer_id", "local_call_date",
                                                     "sector", "sic2", "quarter", "symbol", "event_week"]].merge(
        measures, on="event_id", how="left", validate="one_to_one")
    if events.duplicated(["issuer_id", "local_call_date"]).any() or events.prepared_sentences.isna().any():
        raise ValueError("Event history needs unique issuer-days and complete role-level measurements")
    events["industry"] = ("SIC:" + events.sic2).where(events.sic2.str.fullmatch(r"\d{1,2}"),
                                                   "Sector:" + events.sector)
    events = events.drop(columns="sic2")
    for target in (*TARGETS, "sentiment_pos", "sentiment_neg", "evidence"):
        source = "dictionary" if target == "ai" else target
        # Use the same denominator across dimensions, including non-AI sentences.
        events[target] = 1000 * (events[f"prepared_{source}"] + events[f"response_{source}"]) / (
            events.prepared_sentences + events.response_sentences).replace(0, np.nan)
    finance = market[["event_id", "latest_current_filed", "event_date", *USE]].copy()
    delayed = finance.latest_current_filed.isna() | finance.latest_current_filed.gt(finance.event_date)
    finance.loc[delayed, ["SUE", "rev_yoy", "eps_yoy"]] = np.nan
    events = events.merge(finance.drop(columns=["latest_current_filed", "event_date"]), on="event_id",
                          how="left", validate="one_to_one")
    events = events.sort_values(["local_call_date", "event_id"]).reset_index(drop=True)
    grouped = events.groupby("issuer_id", sort=False)
    events["own_asof"] = grouped.local_call_date.shift()
    for col in USE:
        events[f"prior_{col}"] = grouped[col].shift()
    events = events.drop(columns=list(USE))
    for target in TARGETS:
        grouped = events.groupby("issuer_id", sort=False)[target]
        events[f"{target}_histmean"] = grouped.transform(lambda x: x.shift().expanding().mean())
        for lag in range(1, 5):
            events[f"{target}_lag{lag}"] = grouped.shift(lag)
        events[f"{target}_historical_surprise"] = events[target] - events[f"{target}_histmean"]
    events = events.join(trailing_heat(events, "ai"))
    fit = events.loc[events.local_call_date.lt(PREDICT_FROM), "ai"]
    threshold = float(fit.quantile(.90))
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The 2021 calibration requires a positive 90th-percentile intensity")
    events = events.merge(network_exposure(events, edges, "ai", threshold), on="event_id",
                          how="left", validate="one_to_one")
    for key in ("peer_count", "peer_weight_covered"):
        events[key] = events[key].fillna(0)
    return events, threshold


def rolling_surprises(events, targets=TARGETS, earliest=PREDICT_FROM):
    """Refit Ridge and LightGBM each quarter using only earlier call dates."""
    score = events.copy()
    sector = pd.get_dummies(events.industry, dtype=float)
    common = [f"prior_{col}" for col in USE] + ["industry_heat", "market_heat", "peer_ai", "peer_weight_covered"]
    blocks, diagnostics = [], []
    for target in targets:
        y = events[target].to_numpy()
        x = np.column_stack([events[[*common, *(f"{target}_lag{k}" for k in range(1, 5))]], sector])
        for quarter, period in events.groupby("quarter", sort=True):
            cutoff = pd.Period(quarter, freq="Q").start_time
            if cutoff < earliest:
                continue
            train = events.local_call_date.lt(cutoff).to_numpy() & np.isfinite(y)
            if train.sum() < 400:
                continue
            test = period.index
            for name in ("ridge", "lightgbm"):
                model = MODELS.ridge_model() if name == "ridge" else MODELS.boost(1)
                fit = model.fit(x[train], y[train])
                expected = np.maximum(0, fit.predict(x[test]))
                score.loc[test, f"{target}_expected_{name}"] = expected
                score.loc[test, f"{target}_surprise_{name}"] = y[test] - expected
                blocks.append({"target": target, "model": name, "quarter": quarter, "train": int(train.sum()),
                               "scored": len(test), "cutoff": cutoff,
                               "latest_training_call": events.loc[train, "local_call_date"].max()})
        errors = ["historical_surprise", "surprise_ridge", "surprise_lightgbm"]
        valid = score[[f"{target}_{key}" for key in errors]].dropna()
        for key in errors:
            err = valid[f"{target}_{key}"]
            diagnostics.append({"target": target, "method": key, "n": len(err),
                                "rmse": np.sqrt(err.pow(2).mean()), "mae": err.abs().mean(),
                                "mean_error": err.mean()})
    return score, pd.DataFrame(blocks), pd.DataFrame(diagnostics)

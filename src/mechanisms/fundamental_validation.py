"""Match outcomes to exact future fiscal quarters, independently of prediction features."""

import numpy as np
import pandas as pd

from experiments.interaction_tests import fixed_effects
from experiments.pricing_comparison import BASE


def fundamental_validation(panel):
    source = panel.copy()
    source["fiscal_index"] = source.fiscal_year * 4 + source.fiscal_quarter
    source["deployment_proxy"] = np.where(
        source.prepared_sentences.gt(0), 1000 * source.prepared_adoption / source.prepared_sentences, np.nan)
    keys = ["issuer_id", "fiscal_index"]
    # Dropping ambiguous fiscal labels avoids choosing a future duplicate by its outcome.
    unique = source.loc[~source.duplicated(keys, keep=False)].copy()
    future = unique[[*keys, "local_call_date", "fiscal_end", "rev_yoy", "net_margin_change",
                     "capex_intensity", "lag_fiscal_end", "deployment_proxy"]].copy()
    # The timing-filtered same-event controls in pricing omit releases filed later.
    # Outcome values below use original SEC values, joined only to future observations.
    future["rev_yoy"] = unique.future_proxy_source_revenue
    future["net_margin_change"] = unique.future_proxy_source_margin
    future = future.rename(columns={col: f"future_{col}" for col in future if col not in keys})
    rows = []
    for horizon in range(1, 5):
        keyed = future.assign(fiscal_index=future.fiscal_index - horizon)
        matched = unique.merge(keyed, on=keys, how="inner", validate="one_to_one")
        matched = matched.loc[matched.future_local_call_date.gt(matched.local_call_date) &
                              matched.future_fiscal_end.gt(matched.fiscal_end)].copy()
        matched["future_capex_change"] = (matched.future_capex_intensity - matched.capex_intensity).where(
            matched.future_lag_fiscal_end.gt(matched.lag_fiscal_end))
        for outcome in ("future_rev_yoy", "future_net_margin_change", "future_capex_change",
                        "future_deployment_proxy"):
            fit = fixed_effects(matched, outcome, ["opportunity_surprise_ridge", "adoption_surprise_ridge"],
                                BASE, ["issuer_id", "industry_quarter"])
            rows.extend({"fiscal_quarters_ahead": horizon, "outcome": outcome, **row} for row in fit)
    return pd.DataFrame(rows)


def attention_validation(panel, prices, sessions):
    """Compare event-date abnormal volume and absolute CAR with the same controls."""
    offsets = sessions.searchsorted(panel.event_date)
    dates = pd.DataFrame({"event_id": panel.event_id, "symbol": panel.symbol,
                          "start": sessions[offsets], "end": sessions[offsets + 1]})
    volumes = prices[["symbol", "date", "volume"]]
    for window in ("start", "end"):
        dates = dates.merge(volumes.rename(columns={"date": window, "volume": f"vol_{window}"}),
                            on=["symbol", window], how="left", validate="many_to_one")
    observed = dates[["event_id", "vol_start", "vol_end"]]
    sample = panel.merge(observed, on="event_id", validate="one_to_one")
    observed_mean = sample[["vol_start", "vol_end"]].mean(axis=1, skipna=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        sample["log_abnormal_volume_0_1"] = np.log(observed_mean / sample.daily_volumes).replace(
            [np.inf, -np.inf], np.nan)
    sample["absolute_car_0_1"] = sample.car_0_1.abs()
    rows = []
    terms = ["ai_surprise_ridge", "verification_proxy", "ai_surprise_ridge_x_verification_proxy"]
    for outcome in ("log_abnormal_volume_0_1", "absolute_car_0_1"):
        fit = fixed_effects(sample, outcome, terms, BASE, ["issuer_id", "industry_quarter"])
        rows.extend({"outcome": outcome, **row} for row in fit)
    return pd.DataFrame(rows)

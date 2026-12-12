"""Fixed-effects associations and pre-specified moderation tests."""

import warnings

from linearmodels.iv import AbsorbingLS
from linearmodels.panel.utility import AbsorbingEffectWarning
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from experiments.pricing_comparison import BASE, CROWD, QNA, TRIPLE, specifications
from rebuild_common import legacy


MODELS = legacy("07_causal_models")


def fixed_effects(data, outcome, predictors, controls, effects):
    """Condition on issuer and industry-period effects, with issuer and week clustering."""
    series = list(dict.fromkeys([outcome, *predictors, *controls]))
    usable = data.dropna(subset=[outcome, *predictors]).reset_index(drop=True)
    groups = min(usable.issuer_id.nunique(), usable.event_week.nunique())
    meta = {"n": len(usable), "n_issuers": usable.issuer_id.nunique(), "clusters_min": groups}
    if len(usable) < 40 or groups < 5 or usable[outcome].nunique() < 2:
        return [{**meta, "term": name, "status": "insufficient_support"} for name in predictors]
    x = usable[series].drop(columns=[outcome]).copy()
    for key in controls:
        if x[key].isna().any():
            x[f"{key}_missing"] = x[key].isna().astype(float)
            med = x[key].median() if x[key].notna().any() else 0.
            x[key] = x[key].fillna(med)
    # Demeaning the underlying products is done by AbsorbingLS, with no raw term omitted.
    x = x.loc[:, x.nunique() > 1]
    absorb = usable[effects].astype("category")
    clusters = pd.DataFrame({key: pd.factorize(usable[key])[0] for key in ("issuer_id", "event_week")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AbsorbingEffectWarning)
        warnings.filterwarnings("ignore", "invalid value encountered in sqrt", RuntimeWarning)
        fit = AbsorbingLS(usable[outcome], x, absorb=absorb, drop_absorbed=True).fit(
            cov_type="clustered", clusters=clusters, debiased=True)
        params, errors = fit.params, fit.std_errors
    results = []
    for name in predictors:
        row = {**meta, "term": name}
        if name not in params:
            row["status"] = "absorbed_or_constant"
        else:
            se = errors[name]
            row.update(MODELS.interval(params[name], se, groups - 1))
            row["status"] = "estimated" if np.isfinite(se) and se > 0 else "unavailable_cluster_se"
        results.append(row)
    return results



def interaction_tests(panel, events):
    triple = [*TRIPLE, "_x_".join(QNA), "_x_".join(CROWD),
              "_x_".join(TRIPLE[1:]), "_x_".join(TRIPLE)]
    cases = {
        "verification": [*QNA, "_x_".join(QNA)],
        "crowding": [*CROWD, "_x_".join(CROWD)],
        "three_way": triple,
        "chatgpt_period": ["ai_surprise_ridge", "post_chatgpt", "ai_surprise_ridge_x_post_chatgpt"],
        "explicit_deferral": ["ai_surprise_ridge", "evasion_proxy", "ai_surprise_ridge_x_evasion_proxy"],
    }
    intervals = {"pooled_2022_onward": panel.local_call_date.ge("2022-01-01"),
                 "holdout_2024_onward": panel.local_call_date.ge("2024-01-01")}
    rows = []
    for sample, mask in intervals.items():
        for case, terms in cases.items():
            for outcome in ("car_0_1", "bhar_2_20", "bhar_2_60"):
                data = panel.loc[mask]
                if case == "explicit_deferral" and data.evasion_proxy.gt(0).sum() < 10:
                    fit = [{"term": term, "n": int(data.evasion_proxy.notna().sum()),
                            "nonzero_deferrals": int(data.evasion_proxy.gt(0).sum()),
                            "status": "too_few_deferrals"} for term in terms]
                else:
                    fit = fixed_effects(data, outcome, terms, BASE, ["issuer_id", "industry_quarter"])
                rows.extend({"experiment": case, "sample": sample, "outcome": outcome, **row} for row in fit)
    results = pd.DataFrame(rows)
    results["holm_interaction"] = np.nan
    eligible = results.loc[results.term.str.contains("_x_") & results.p.notna()]
    for index in eligible.groupby(["sample", "outcome"]).indices.values():
        block = eligible.iloc[index]
        results.loc[block.index, "holm_interaction"] = multipletests(block.p, method="holm")[1]

    sync = events.loc[events.local_call_date.ge("2022-01-01")].copy()
    sync["industry_quarter"] = sync.industry + "/" + sync.quarter
    sync_rows = fixed_effects(sync, "ai", ["ai_lag1", "peer_ai"], ["industry_heat", "market_heat"],
                             ["issuer_id", "industry_quarter"])
    return results, pd.DataFrame(sync_rows)


def pricing_fixed_effects(panel):
    specs = {key: terms for key, terms in specifications().items() if terms}
    main = [f"M{k}" for k in range(1, 7)]
    common = sorted({term for key in main for term in specs[key]})
    data = panel.loc[panel.local_call_date.ge("2022-01-01")]
    shared = data.dropna(subset=common)
    rows, stability = [], []
    for model, terms in specs.items():
        for sample, frame in [("maximum", data), ("common_M0_M6", shared)]:
            if sample != "maximum" and model not in main:
                continue
            coefficients = fixed_effects(frame, "car_0_1", terms, BASE, ["issuer_id", "industry_quarter"])
            rows.extend({"model": model, "sample": sample, **row} for row in coefficients)
    for quarter, frame in data.groupby("quarter"):
        coefficients = fixed_effects(frame, "car_0_1", ["ai_surprise_ridge"], BASE, ["industry"])
        stability.extend({"quarter": quarter, **row} for row in coefficients)
    return pd.DataFrame(rows), pd.DataFrame(stability)


def four_group_diagnostics(panel):
    """Report descriptive cell means while keeping continuous interaction tests primary."""
    sample = panel.dropna(subset=["verification_proxy", "crowding", "ai_surprise_ridge"]).copy()
    groups = []
    for quarter, block in sample.groupby("quarter"):
        start = pd.Period(quarter, freq="Q").start_time
        previous = sample.loc[sample.local_call_date.lt(start), "crowding"]
        if start < pd.Timestamp("2023-01-01") or len(previous) < 100:
            continue
        groups.append(block.assign(
            crowd_group=np.where(block.crowding.gt(previous.median()), "high", "low"),
            verification_group=np.where(block.verification_proxy.gt(0), "some_evidence", "zero_evidence")))
    combined = pd.concat(groups, ignore_index=True)
    return combined.groupby(["crowd_group", "verification_group"], observed=True).agg(
        n=("event_id", "size"), surprise_mean=("ai_surprise_ridge", "mean"),
        car_mean=("car_0_1", "mean"), bhar_20_mean=("bhar_2_20", "mean"),
        bhar_60_mean=("bhar_2_60", "mean")).reset_index()


def published_mde(matrix):
    """Normal-approximation thresholds for the original published 60-day effects."""
    m5 = matrix.loc[matrix.model.str.startswith("M5") & matrix.outcome.eq("bhar_2_60"),
                    ["treatment", "n", "estimate", "se", "ci_low", "ci_high"]].copy()
    m5["mde_80pct_two_sided_5pct"] = (1.96 + .84) * m5.se
    return m5

"""Quarterly one-call-ahead forecasts and matched network ablations."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.stats.multitest import multipletests

from experiments.narrative_measurement import TARGETS
from mechanisms.narrative_crowding import network_exposure, trailing_heat
from rebuild_common import ENCODER_CUTOFF, legacy


MODELS = legacy("07_causal_models")
ALPHAS = (.2, .5, .8)
SIMPLE = ("last", "seasonal_last", "mean", "ma4", "ses", "ar1", "ar4")
LEARNERS = {"ridge": MODELS.ridge_model, "lightgbm": lambda: MODELS.boost(1)}
NETWORK = ["peer_ai", "peer_weight_covered", "crowding"]


def rolling_forecasts(events, edges):
    predictions, fold_rows = [], []
    groups = events.groupby("issuer_id", sort=False)
    prior = groups.local_call_date.shift()
    if not prior.dropna().lt(events.local_call_date.loc[prior.notna()]).all():
        raise ValueError("Own history must be ordered by strictly earlier call dates")
    common_history = np.logical_and.reduce([
        groups[target].shift(lag).notna() for target in TARGETS for lag in range(1, 5)
    ]) & events[list(TARGETS)].notna().all(axis=1)
    for target in TARGETS:
        history = groups[target]
        lags = pd.DataFrame({f"lag{lag}": history.shift(lag) for lag in range(1, 5)})
        expected = pd.DataFrame({
            "last": lags.lag1,
            "seasonal_last": lags.lag4,
            "mean": history.transform(lambda x: x.shift().expanding().mean()),
            "ma4": lags.mean(axis=1, skipna=False),
        })
        ses = pd.DataFrame({alpha: history.transform(
            lambda x: x.ewm(alpha=alpha, adjust=False).mean().shift()) for alpha in ALPHAS})
        own = lags.join(expected["mean"]).join(ses[.5].rename("ses_fixed"))
        own["days_since_last"] = (events.local_call_date - prior).dt.days
        threshold = events.loc[events.local_call_date.lt(ENCODER_CUTOFF), target].quantile(.90)
        if threshold <= 0:
            threshold = events.loc[events.local_call_date.lt(ENCODER_CUTOFF) & events[target].gt(0), target].median()
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError(f"No positive pre-2022 threshold for {target}")
        peers = network_exposure(events, edges, target, threshold).set_index("event_id")
        peers = peers.reindex(events.event_id).set_axis(events.index)
        peers["peer_weight_covered"] = peers.peer_weight_covered.fillna(0)
        peer_asof = peers.peer_asof
        if (peer_asof >= events.local_call_date).any():
            raise ValueError("Peer observations must precede the focal call")
        context = own.join(trailing_heat(events, target)).join(pd.get_dummies(events.sector, dtype=float))
        designs = {"own": own.to_numpy(), "context": context.to_numpy(),
                   "network": context.join(peers[NETWORK]).to_numpy()}
        actual = events[target].to_numpy()
        past_blocks = []
        for quarter, block in events.loc[common_history].groupby("quarter", sort=True):
            cutoff = pd.Period(quarter).start_time
            if cutoff < ENCODER_CUTOFF:
                continue
            train = np.flatnonzero(common_history & events.local_call_date.lt(cutoff))
            test = block.index.to_numpy()
            if len(train) < 100 or len(test) < 25:
                continue
            recent = past_blocks[-3:]
            if recent:
                history_ids = np.concatenate(recent)
                alpha = ses.loc[history_ids].sub(events.loc[history_ids, target], axis=0).pow(2).mean().idxmin()
            else:
                alpha = .5
            expected.loc[test, "ses"] = ses.loc[test, alpha]
            for name, columns in [("ar1", ["lag1"]), ("ar4", list(lags))]:
                fit = LinearRegression().fit(lags.iloc[train][columns], actual[train])
                expected.loc[test, name] = fit.predict(lags.iloc[test][columns]).clip(min=0)
            if recent:
                reference = expected.loc[history_ids, list(SIMPLE)]
                best = reference.sub(events.loc[history_ids, target], axis=0).pow(2).mean().idxmin()
            else:
                best = "ma4"
            expected.loc[test, "simple"] = expected.loc[test, best]
            for learner, make in LEARNERS.items():
                for features, design in designs.items():
                    fit = make().fit(design[train], actual[train])
                    expected.loc[test, f"{learner}_{features}"] = fit.predict(design[test]).clip(min=0)
            fold_rows.append({"target": target, "quarter": quarter, "fit_cutoff": cutoff,
                              "n_train": len(train), "n_test": len(test), "simple_choice": best,
                              "ses_alpha": alpha, "n_validation_quarters": len(recent),
                              "validation_quarters": "/".join(events.quarter.iloc[ix[0]] for ix in recent),
                              "last_training_call": events.local_call_date.iloc[train].max(),
                              "last_validation_call": events.local_call_date.iloc[history_ids].max() if recent else pd.NaT,
                              "n_peer_available": peer_asof.iloc[test].notna().sum(),
                              "peer_high_threshold": threshold})
            past_blocks.append(test)
            predictions.append(events.loc[test, ["event_id", "issuer_id", "event_week", "quarter", "local_call_date"]]
                               .join(expected.loc[test])
                               .assign(target=target, actual=actual[test], own_asof=prior.iloc[test],
                                       peer_asof=peer_asof.iloc[test]))
    scores = pd.concat(predictions, ignore_index=True)
    models = [*SIMPLE, "simple", *(f"{m}_{f}" for m in LEARNERS for f in ("own", "context", "network"))]
    if not np.isfinite(scores[models].to_numpy()).all():
        raise ValueError("All forecast models must score the same rows")
    support = scores.groupby("target").event_id.apply(frozenset)
    if support.nunique() != 1:
        raise ValueError("Forecast targets must use the same event support")
    return scores, pd.DataFrame(fold_rows), models


def forecast_diagnostics(scores, models):
    evaluation = scores.loc[scores.local_call_date.ge("2023-01-01")].copy()
    metrics, comparisons = [], []
    contrasts = [*(("simple", f"{model}_{features}") for model in LEARNERS for features in ("own", "context", "network")),
                 *((f"{model}_{left}", f"{model}_{right}") for model in LEARNERS
                   for left, right in (("own", "context"), ("context", "network"))),
                 ("ridge_context", "lightgbm_context")]
    for target, data in evaluation.groupby("target"):
        for period, sample in [("all", data), *data.groupby("quarter")]:
            for model in models:
                error = sample.actual - sample[model]
                metrics.append({"target": target, "period": period, "model": model, "n": len(error),
                                "r2_oos": 1 - error.pow(2).sum() / sample.actual.sub(sample.actual.mean()).pow(2).sum(),
                                "rmse": np.sqrt(error.pow(2).mean()), "mae": error.abs().mean(),
                                "bias_actual_minus_forecast": error.mean()})
        for sample_name, sample in [("all", data), ("observed_peers", data.loc[data.peer_asof.notna()])]:
            for reference, model in contrasts:
                baseline, candidate = sample.actual - sample[reference], sample.actual - sample[model]
                gain = baseline.pow(2) - candidate.pow(2)
                beta, covariance, df = MODELS.clustered_fit(gain, np.ones((len(gain), 1)), sample)
                comparisons.append({"target": target, "sample": sample_name, "n": len(gain),
                                    "issuers": sample.issuer_id.nunique(), "weeks": sample.event_week.nunique(),
                                    "baseline": reference, "model": model,
                                    "delta_mae_baseline_minus_model": (baseline.abs() - candidate.abs()).mean(),
                                    **MODELS.coefficient(beta, covariance, df, 0)})
    contrasts = pd.DataFrame(comparisons)
    contrasts["holm_p"] = np.nan
    for _, group in contrasts.dropna(subset=["p"]).groupby("sample"):
        contrasts.loc[group.index, "holm_p"] = multipletests(group.p, method="holm")[1]
    return pd.DataFrame(metrics), contrasts

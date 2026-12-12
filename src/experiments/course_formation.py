"""E2 and E3 using the frozen call histories and common outer folds."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor, LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from scipy.special import logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from experiments.narrative_forecasting import MODELS
from mechanisms.course_peer_network import PeerHistory, trailing_heat
from rebuild_common import SEED

HISTORY = ["last", "ma4", "mean", "seasonal_last"]
SCORE_START = "2023Q1"
REFS = ["last", "ma4", "ses", "ar1", "ar4", "lightgbm_own", "lightgbm_context", "lightgbm_network"]
PEER = ["peer_hit", "peer_weight_covered", "peer_count", "peer_missing"]


def glm(estimator):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), estimator)


def tree(estimator):
    return estimator(n_estimators=120, num_leaves=15, learning_rate=.04, min_child_samples=30,
                     n_jobs=1, random_state=SEED, verbosity=-1, deterministic=True, force_col_wise=True)


def fold_prob(x, y, folds, nonlinear=False):
    x = x.to_numpy(dtype=float)
    p = np.full(len(y), np.nan)
    for _, train, test in folds:
        if len(np.unique(y[train])) < 2:
            p[test] = (y[train].sum() + 1) / (len(train) + 2)
        else:
            model = tree(LGBMClassifier) if nonlinear else glm(LogisticRegression(C=1, max_iter=1000))
            model.fit(x[train], y[train])
            p[test] = model.predict_proba(x[test])[:, 1]
    return p


def lift(frame, loss, pairs, family):
    rows = []
    for baseline, model in pairs:
        gain = loss[baseline] - loss[model]
        result = MODELS.coefficient(*MODELS.clustered_fit(gain, np.ones((len(gain), 1)), frame), 0)
        rows.append({"family": family, "n": len(frame), "issuers": frame.issuer_id.nunique(),
                     "weeks": frame.event_week.nunique(), "baseline": baseline, "model": model,
                     "winning_quarters": int(gain.groupby(frame.quarter).mean().gt(0).sum()), **result})
    table = pd.DataFrame(rows)
    valid = table.p.notna()
    table.loc[valid, "holm_p"] = multipletests(table.loc[valid, "p"], method="holm")[1]
    return table


def formation(events, frozen, edges, repeats):
    source = events.set_index("event_id")
    a = frozen.query("target == 'keyword'").drop(columns=["peer_asof"]).set_index("event_id")
    b = frozen.query("target == 'sae'").set_index("event_id")
    a = a.join(source[["event_date", "industry", "symbol"]]).reset_index()
    ix = events.event_id.reset_index().set_index("event_id").loc[a.event_id, "index"].to_numpy()
    y = a.actual.gt(0).to_numpy(dtype=int)
    a["hit"] = y
    a["state"] = np.select([a.ma4.eq(0), a["last"].eq(0)], [0, 1], default=2)
    a["last_hit"] = a.state.eq(2).astype(int)
    x = np.log1p(a[HISTORY]).assign(last_hit=a.last_hit, past4_hit=a.state.ne(0).astype(int))
    x_sae = x.join(np.log1p(b.loc[a.event_id, HISTORY]).reset_index(drop=True).add_prefix("sae_"))
    history = events.groupby("issuer_id", sort=False)
    fiscal = 4 * events.fiscal_year + events.fiscal_quarter
    valid = (fiscal - fiscal.groupby(events.issuer_id).shift()).eq(1)
    valid &= history.local_call_date.diff().dt.days.between(45, 150)
    a["continuous_four"] = np.logical_and.reduce([valid.groupby(events.issuer_id).shift(lag).eq(True)
                                                  for lag in range(4)])[ix]
    a["four_call_hits"] = ["".join(str(v) for v in row) for row in np.column_stack(
        [history.keyword.shift(lag).gt(0).astype(int).to_numpy()[ix] for lag in (4, 3, 2, 1)])]
    positive_history = history.keyword.transform(lambda z: z.where(z > 0).shift().expanding().mean())
    a["positive_history"] = positive_history.iloc[ix].to_numpy()
    events = events.assign(hit=events.keyword.gt(0).where(events.keyword.notna()).astype(float))
    history_graph = PeerHistory(events, edges)
    peer180, _ = history_graph.exposure()
    assert (a.own_asof < a.local_call_date).all()
    a = a.join(peer180.iloc[ix].reset_index(drop=True))
    folds = []
    fold_rows = []
    for quarter, block in a.groupby("quarter", sort=True):
        cutoff = pd.Period(quarter).start_time
        train = np.flatnonzero(a.local_call_date.lt(cutoff))
        if not len(train):
            continue
        test = block.index.to_numpy()
        folds.append((quarter, train, test))
        a.loc[test, "fit_cutoff"] = cutoff
        fold_rows.append({"quarter": quarter, "fit_cutoff": cutoff, "n_train": len(train), "n_test": len(test),
                          "last_train_call": a.local_call_date.iloc[train].max(), "positive_train": y[train].sum(),
                          "positive_fallback": int(y[train].sum() == 0), "n_peer": block.peer_asof.notna().sum()})
        a.loc[test, "F0"] = (y[train].sum() + 1) / (len(train) + 2)
        for model, kind in [("F1", "last_hit"), ("F2", "state")]:
            groups = a.iloc[train].groupby(kind).hit.agg(["sum", "size"])
            a.loc[test, model] = block[kind].map((groups["sum"] + 1) / (groups["size"] + 2)).fillna(a.F0.iloc[test[0]])
    for name, features, nonlinear in [("F3", x, False), ("F4", x_sae, False), ("F5", x_sae, True)]:
        a[name] = fold_prob(features, y, folds, nonlinear)
    # Fit the optional probability calibrator only on earlier out-of-fold F3 predictions.
    a["F3_calibrated"] = a.F3
    for row, (_, train, test) in zip(fold_rows, folds):
        validation = train[a.F3.iloc[train].notna()]
        row["calibration_oof_n"] = len(validation)
        if len(validation) >= 100 and len(np.unique(y[validation])) == 2:
            positive_odds = logit(a.F3.clip(1e-6, 1 - 1e-6)).to_numpy()[:, None]
            model = LogisticRegression(C=1, max_iter=1000).fit(positive_odds[validation], y[validation])
            a.loc[test, "F3_calibrated"] = model.predict_proba(positive_odds[test])[:, 1]
    a["K0"] = a.F3

    contexts = {}
    for days in (90, 180):
        heat = trailing_heat(events, "hit", days).iloc[ix].reset_index(drop=True)
        contexts[days] = x.join(heat)
    peer90, _ = history_graph.exposure(90)
    for suffix, base, peers in [("", contexts[90], peer180), ("_90", contexts[90], peer90),
                                ("_180", contexts[180], peer180)]:
        network = base.join(peers.iloc[ix][PEER].reset_index(drop=True))
        a["K1" + suffix] = fold_prob(base, y, folds)
        a["K2" + suffix] = fold_prob(network, y, folds)
        if not suffix:
            for name, features in [("K0_tree", x), ("K1_tree", base), ("K2_tree", network)]:
                a[name] = fold_prob(features, y, folds, nonlinear=True)

    for _, train, test in folds:
        positive = train[y[train] == 1]
        default = a.actual.iloc[positive].mean() if len(positive) else 1.
        a.loc[test, "mu_history"] = a.positive_history.iloc[test].fillna(default)
        for name, features, model in [
            ("gamma", x, glm(GammaRegressor(alpha=.1, max_iter=1000))),
            ("tree", x, tree(LGBMRegressor)),
            ("tree_peer", x.join(a[["peer_y", "peer_weight_covered", "peer_count", "peer_missing"]])
             .join(trailing_heat(events, "keyword").iloc[ix].reset_index(drop=True)), tree(LGBMRegressor)),
        ]:
            a.loc[test, "mu_" + name] = (model.fit(features.iloc[positive], a.actual.iloc[positive])
                                         .predict(features.iloc[test]).clip(min=np.finfo(float).eps)
                                         if len(positive) else default)
    a = a.assign(
        hurdle_history=a.F3 * a.mu_history, hurdle_gamma=a.F3 * a.mu_gamma,
        hurdle_tree=a.F3 * a.mu_tree, hurdle_peer=a.K2 * a.mu_tree_peer)
    data = a.loc[a.quarter.ge(SCORE_START)]
    assert data.groupby("state").size().to_dict() == {0: 2679, 1: 695, 2: 1484}
    losses = (data.K1 - data.hit) ** 2
    real_gain = (losses - (data.K2 - data.hit) ** 2).mean()
    rows = []
    for method in ("industry", "degrees"):
        for draw in range(repeats):
            seed = SEED + draw + (0 if method == "industry" else 10000)
            peer, audit = history_graph.exposure(method=method, seed=seed)
            p = fold_prob(contexts[90].join(peer.iloc[ix][PEER].reset_index(drop=True)), y, folds)[data.index]
            gain = (losses - (p - data.hit) ** 2).mean()
            rows.append({"method": method, "draw": draw + 1, "seed": seed, "n": len(data),
                         "n_covered": peer.iloc[ix[data.index]].peer_asof.notna().sum(),
                         "brier_gain": gain, "real_gain": real_gain, **audit})
    return a, pd.DataFrame(fold_rows), pd.DataFrame(rows)


def diagnostics(a):
    data = a.loc[a.quarter.ge(SCORE_START)]
    stages = ["F0", "F1", "F2", "F3", "F4", "F5"]
    peer = ["K0", "K1", "K2", "K1_90", "K2_90", "K1_180", "K2_180", "K0_tree", "K1_tree", "K2_tree"]
    probability = stages + ["F3_calibrated"] + peer
    assert data[probability].notna().all().all() and ((data[probability] >= 0) & (data[probability] <= 1)).all().all()
    intensity = [*REFS, "hurdle_history", "hurdle_gamma", "hurdle_tree", "hurdle_peer"]
    positive = ["mu_history", "mu_gamma", "mu_tree", "mu_tree_peer"]
    occurrence, strength, state, calibration = [], [], [], []
    state_groups = [(f"S{k}", g) for k, g in data.groupby("state")]
    samples = [("all", data), *data.groupby("quarter"), *state_groups,
               ("four_consecutive", data.loc[data.continuous_four]),
               ("complete_quarters", data.loc[data.quarter.ne("2025Q2")]),
               ("observed_peers", data.loc[data.peer_asof.notna()]), ("issuer_equal", data)]
    for name, frame in samples:
        w = 1 / frame.groupby("issuer_id").event_id.transform("size") if name == "issuer_equal" else np.ones(len(frame))
        for model in probability:
            loss = (frame[model] - frame.hit) ** 2
            occurrence.append({"sample": name, "model": model, "n": len(frame),
                               "issuers": frame.issuer_id.nunique(), "brier": np.average(loss, weights=w),
                               "log_loss": log_loss(frame.hit, frame[model], labels=[0, 1], sample_weight=w),
                               "ap": average_precision_score(frame.hit, frame[model], sample_weight=w)})
        for model in intensity + positive:
            keep = frame.hit.eq(1).to_numpy() if model in positive else np.ones(len(frame), dtype=bool)
            error = frame.loc[keep, model] - frame.loc[keep, "actual"]
            strength.append({"sample": name, "model": model, "n": len(error), "issuers": frame.loc[keep].issuer_id.nunique(),
                             "rmse": np.sqrt(np.average(error ** 2, weights=w[keep])),
                             "mae": np.average(abs(error), weights=w[keep])})
    for period, frame in [("all", data), *data.groupby("quarter")]:
        for k, g in frame.groupby("state"):
            low, high = proportion_confint(g.hit.sum(), len(g), method="wilson")
            state.append({"period": period, "state": k, "n": len(g), "hits": g.hit.sum(),
                          "hit_rate": g.hit.mean(), "ci_low": low, "ci_high": high})
    for model in ["F1", "F2", "F3", "F3_calibrated", "F4", "F5", "K2"]:
        bucket = pd.cut(data[model], np.linspace(0, 1, 11), include_lowest=True, labels=False)
        for key, frame in data.groupby(bucket):
            calibration.append({"model": model, "bin": key, "n": len(frame),
                                "mean_prediction": frame[model].mean(), "observed_rate": frame.hit.mean()})
    prob_loss = data[probability].sub(data.hit, axis=0).pow(2)
    prob_tests = [lift(data, prob_loss, [*zip(stages, stages[1:]), ("F3", "F3_calibrated")], "formation")]
    net_pairs = [("K0", "K1"), ("K1", "K2"), ("K1_tree", "K2_tree"),
                 ("K1_90", "K2_90"), ("K1_180", "K2_180")]
    for key, sample in [("all", data), ("covered", data.loc[data.peer_asof.notna()]), *state_groups]:
        prob_tests.append(lift(sample, prob_loss.loc[sample.index], net_pairs, key))
    error = data[intensity].sub(data.actual, axis=0)
    pairs = [(ref, model) for ref in REFS for model in intensity if model.startswith("hurdle_")]
    tests = [lift(data, error.pow(2), pairs, "intensity_mse"),
             lift(data, abs(error), pairs, "intensity_mae")]
    diff = prob_loss.K1 - prob_loss.K2
    design = np.column_stack([np.ones(len(data)), data.state.eq(1), data.state.eq(2)])
    fit = MODELS.clustered_fit(diff, design, data)
    contrasts = pd.DataFrame([{"contrast": f"S{k}-S0", **MODELS.coefficient(*fit, k)} for k in (1, 2)])
    contrasts["holm_p"] = multipletests(contrasts.p, method="holm")[1]
    return {"formation_metrics": pd.DataFrame(occurrence), "strength_metrics": pd.DataFrame(strength),
            "state_rates": pd.DataFrame(state), "calibration": pd.DataFrame(calibration),
            "formation_contrasts": prob_tests[0], "peer_ablation": pd.concat(prob_tests[1:], ignore_index=True),
            "peer_state_interaction": contrasts, "strength_contrasts": pd.concat(tests, ignore_index=True)}

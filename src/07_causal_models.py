"""Six estimators, purged nuisance fitting, and held-out honest forest inference."""

import argparse
import warnings

from econml.dml import CausalForestDML
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.stats import t as t_distribution
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from threadpoolctl import threadpool_limits

from cpu_events import atomic_parquet
from rebuild_common import OUT, OUTCOMES, SEED, save_table

TREATMENTS = ("t_ai", "t_subst", "t_wash")


def clustered_fit(y, design, panel):
    fit = sm.OLS(np.asarray(y, dtype=float), np.asarray(design, dtype=float)).fit()
    firms, weeks = (pd.factorize(panel[name])[0] for name in ("issuer_id", "event_week"))
    if min(len(np.unique(firms)), len(np.unique(weeks))) <= 1:
        raise ValueError("Two-way clustering needs multiple issuers and event weeks")
    covariance = cov_cluster_2groups(fit, firms, weeks)[0]
    return fit.params, covariance, min(len(np.unique(firms)), len(np.unique(weeks))) - 1


def interval(estimate, se, df):
    if se > 0:
        return {"estimate": estimate, "se": se,
                "ci_low": estimate - t_distribution.ppf(.975, df) * se,
                "ci_high": estimate + t_distribution.ppf(.975, df) * se,
                "p": 2 * t_distribution.sf(abs(estimate / se), df)}
    return {"estimate": estimate, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}


def coefficient(beta, covariance, df, index):
    variance = covariance[index, index]
    return interval(beta[index], np.sqrt(variance) if variance >= 0 else np.nan, df)
FINANCE = ["SUE", "rev_yoy", "eps_yoy", "gross_margin_change", "net_margin_change",
           "log_mcap", "bm", "roa", "lev", "rd_prior_filled", "rd_missing_prior", "capex_intensity"]
MARKET = ["car_m20_m6", "car_m5_m2", "mom_20d", "vol_60d", "turn_20d"]
OTHER = ["lag_ai", "lag_qa", "log_chunks", "net_sentiment"]
SHAP_OUTCOME = "bhar_2_60"


def open_panel():
    p = pd.read_parquet(OUT / "panel.parquet")
    p = p.loc[p.pricing_oos].copy()
    return p.replace([np.inf, -np.inf], np.nan)


def controls(panel, soft=False, placebo=False):
    m = ["car_m20_m11", "vol_60d", "turn_20d"] if placebo else MARKET
    cols = [*FINANCE, *m, *OTHER]
    if soft:
        cols.extend(name for name in panel if name.startswith("soft_"))
    # Do not use same-window return momentum to explain pre-event outcomes.
    return panel[cols].join(pd.get_dummies(panel[["sector", "quarter"]], dtype=float, drop_first=True))


def fit_scores(panel, groups, y):
    groups = np.asarray(groups)
    if groups.ndim == 1:
        groups = groups[:, None]
    design = np.column_stack([np.ones(len(panel)), groups])
    return clustered_fit(y, design, panel)


def regression(panel, t, y):
    return coefficient(*fit_scores(panel, t, y), 1)


def holdout(panel, embargo=90, count=5):
    """Two-sided calendar embargo plus disjoint NYSE label/target intervals."""
    from exchange_calendars import get_calendar

    sessions = get_calendar("XNYS", start="2020-01-01", end="2026-12-31").sessions.to_numpy("datetime64[D]")
    days = panel.event_date.to_numpy("datetime64[D]")
    loc = np.searchsorted(sessions, days)
    start, end = sessions[loc - 20], sessions[loc + 60]
    for block in np.array_split(np.unique(days), count):
        a, b = block[[0, -1]]
        it = np.flatnonzero((a <= days) & (days <= b))
        offset = np.timedelta64(embargo, "D")
        earlier = (days < a - offset) & (end < start[it].min())
        later = (days > b + offset) & (start > end[it].max())
        train = np.flatnonzero(earlier | later)
        if len(train) < 60:
            raise ValueError(f"Insufficient purged training support: {a}–{b}")
        yield train, it


class FoldWinsorizer(BaseEstimator, TransformerMixin):
    """Limit training and prediction values using thresholds learned within the fold."""

    def fit(self, x, y=None):
        low, high = np.quantile(x, [.01, .99], axis=0)
        continuous = (low < high) & ((x.max(axis=0) - x.min(axis=0)) > 1e-9)
        self.low_ = np.where(continuous, low, -np.inf)
        self.high_ = np.where(continuous, high, np.inf)
        return self

    def transform(self, x):
        return np.clip(x, self.low_, self.high_)


def ridge_model():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
                         FoldWinsorizer(), StandardScaler(), Ridge(alpha=20))


def boost(threads):
    return LGBMRegressor(n_estimators=80, learning_rate=.06, num_leaves=15,
                         min_child_samples=35, verbosity=-1, n_jobs=threads,
                         random_state=SEED, deterministic=True, force_col_wise=True)


def predictions(x, y, splits, make):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    fit = np.full_like(y, np.nan, dtype=float)
    for i, j in splits:
        fit[j] = make().fit(x[i], y[i]).predict(x[j])
    if not np.isfinite(fit).all():
        raise ValueError("Incomplete cross-fit predictions")
    return fit


def diagnostics(panel, t, y, th, yh):
    tr, yr = t - th, y - yh
    return regression(panel, tr, yr) | {"r2_y": r2_score(y, yh), "r2_t": r2_score(t, th),
                                        "residual_variance_ratio": np.var(tr) / np.var(t)}


def propensity(panel, features, t, y, splits, threads):
    d = t > 0  # A positive innovation, on the pre-quarter standardized scale.
    x = features.to_numpy()
    raw = np.full(len(d), np.nan)
    mu = np.full((len(d), 2), np.nan)
    for train, test in splits:
        clf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                            FoldWinsorizer(), StandardScaler(), LogisticRegression(max_iter=1000))
        raw[test] = clf.fit(x[train], d[train]).predict_proba(x[test])[:, 1]
        for level in (0, 1):
            rows = train[d[train] == level]
            mu[test, level] = boost(threads).fit(x[rows], y[rows]).predict(x[test])
    e = raw.clip(.05, .95)
    w1, w0 = d / e, (~d) / (1 - e)
    score = mu[:, 1] - mu[:, 0] + w1 * (y - mu[:, 1]) - w0 * (y - mu[:, 0])
    est = coefficient(*clustered_fit(score, np.ones((len(d), 1)), panel), 0)
    ipw = np.average(y, weights=w1) - np.average(y, weights=w0)
    diagnostics = {"treated_fraction": d.mean(), "clipping_fraction": (e != raw).mean(),
                   "ess_treated": w1.sum() ** 2 / (w1 @ w1), "ess_control": w0.sum() ** 2 / (w0 @ w0),
                   "hajek_ipw": ipw}
    return est | diagnostics, raw


def forest_features(p):
    x = p[["rd_prior_filled", "centrality", "log_mcap", "roa", "capex_intensity", "is_tech"]].copy()
    # Set values before folds; missingness is retained separately in W.
    return x.fillna({"centrality": 0, "log_mcap": np.log(1e9),
                    "roa": 0, "capex_intensity": 0, "is_tech": 0})


def forest_fold(panel, treatment, y, features, x, outer, trees, threads, explain):
    cate = np.full(len(panel), np.nan)
    groups = np.zeros(len(panel), dtype=int)
    shap_rows, pair_rows = [], []
    extra = panel[["centrality", "log_mcap", "roa", "capex_intensity"]].isna().astype(float)
    w = pd.concat([features.drop(columns=x.columns.intersection(features.columns)), extra.add_suffix("_missing")], axis=1)
    for fold, (train, test) in enumerate(outer, 1):
        design = list(holdout(panel.iloc[train], count=4))
        nuisance = ridge_model
        fit = CausalForestDML(model_y=nuisance(), model_t=nuisance(), cv=design,
                              honest=True, n_estimators=trees, min_samples_leaf=20, max_depth=8,
                              inference=False, allow_missing=True, n_jobs=threads, random_state=SEED + fold)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Input contains NaN")
            fit.fit(y[train], treatment[train], X=x.iloc[train], W=w.iloc[train], inference=None)
        cate[test] = fit.const_marginal_effect(x.iloc[test]).ravel()
        thresholds = np.quantile(fit.const_marginal_effect(x.iloc[train]), [.2, .4, .6, .8])
        groups[test] = np.searchsorted(thresholds, cate[test], side="left") + 1
        if not explain:
            continue
        import shap

        forest = fit.model_cate.estimators_[0]
        explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")
        sampled = np.random.default_rng(SEED + fold).choice(test, min(len(test), 100), replace=False)
        subset = x.iloc[sampled]
        values = explainer.shap_values(subset, check_additivity=False)
        interactions = explainer.shap_interaction_values(subset)
        values = values[:, :, 0] if values.ndim == 3 else values
        interactions = interactions[:, :, :, 0] if interactions.ndim == 4 else interactions
        base = np.ravel(explainer.expected_value)[0]
        reconstructed = values.sum(1) + base
        tree_mean = forest.predict_tree_average(subset.to_numpy()).ravel()
        if not np.allclose(reconstructed, tree_mean, atol=1e-5):
            raise ValueError("TreeSHAP values do not reconstruct the forest tree-average effect")
        for i, name in enumerate(subset.columns):
            for j, second in enumerate(subset.columns[i + 1:], i + 1):
                pair_rows.append({"fold": fold, "feature": name, "other": second,
                                  "n": len(subset), "mean_abs_interaction": np.abs(interactions[:, i, j]).mean()})
        for i, index in enumerate(sampled):
            shap_rows.append({"event_id": panel.event_id.iat[index], "fold": fold, "cate": cate[index],
                              "tree_average": tree_mean[i], "reconstructed": reconstructed[i],
                              **dict(zip(subset.columns, values[i]))})
    if not np.isfinite(cate).all():
        raise ValueError("No CATE estimate for some held-out events")
    return cate, groups, shap_rows, pair_rows


def heterogeneity(panel, score, cate, groups):
    slope = regression(panel, cate - cate.mean(), score)
    reports = [{"test": "BLP", "group": "calibration_slope", "n": len(panel), **slope}]
    d = (groups[:, None] == np.arange(1, 6))
    params, cov, df = clustered_fit(score, d.astype(float), panel)
    for i in range(1, 6):
        reports.append({"test": "GATES", "group": f"Q{i}", "n": d[:, i - 1].sum(),
                        **coefficient(params, cov, df, i - 1)})
    contrast = np.array([-1, 0, 0, 0, 1.])
    difference = interval(contrast @ params, np.sqrt(max(0, contrast @ cov @ contrast)), df)
    reports.append({"test": "GATES", "group": "Q5-Q1", "n": d[:, [0, 4]].sum(), **difference})
    return reports


def clan(panel, group):
    verdicts = []
    for name in ("rd_prior", "centrality", "qa_gap", "log_mcap", "roa", "capex_intensity"):
        extremes = panel[name].notna().to_numpy() & np.isin(group, [1, 5])
        p = panel.loc[extremes]
        high = group[extremes] == 5
        if len(p) < 20 or len(np.unique(high)) < 2:
            continue
        stat = regression(p, high, p[name])
        verdicts.append({"feature": name, "n_low": (~high).sum(), "n_high": high.sum(),
                         "low_mean": p.loc[~high, name].mean(), "high_mean": p.loc[high, name].mean(), **stat})
    return verdicts


def run(args):
    p = open_panel().dropna(subset=[*TREATMENTS, *OUTCOMES]).reset_index(drop=True)
    if len(p) < 500:
        raise ValueError(f"Only {len(p)} complete events for the common six-estimator panel")
    outer = list(holdout(p))
    random = list(KFold(5, shuffle=True, random_state=SEED).split(p))
    w = {False: controls(p), True: controls(p, soft=True)}
    models, calibration, profiles, shap_table, pairs = [], [], [], [], []
    keyed = p[["event_id", "issuer_id", "event_date", "quarter", "event_week", *TREATMENTS]].copy()
    for f, (_, test) in enumerate(outer, 1):
        keyed.loc[test, "fold"] = f
    save_table(pd.DataFrame([{"fold": f, "test_start": p.event_date.iloc[j].min(),
                             "test_end": p.event_date.iloc[j].max(),
                             "n_train": len(i), "n_test": len(j), "embargo_days": 90}
                            for f, (i, j) in enumerate(outer, 1)]), "crossfit_folds")
    keys = ["M3 Random-Fold DML", "M4 Traditional Purged DML", "M5 Text-Deconfounded Purged DML"]
    settings = dict(zip(keys, [(False, random), (False, outer), (True, outer)]))
    yp = {}
    for outcome in OUTCOMES:
        y = p[outcome].to_numpy()
        for name, (soft, splits) in settings.items():
            yp[name, outcome] = predictions(w[soft], y, splits, lambda: boost(args.threads))
    x = forest_features(p)
    for name in TREATMENTS:
        t = p[name].to_numpy()
        tp = {model: predictions(w[soft], t, splits, lambda: boost(args.threads))
              for model, (soft, splits) in settings.items()}
        t_res = t - tp[keys[-1]]
        conditional_var = np.empty(len(p))
        soft_x = w[True].to_numpy()
        for train, test in outer:
            nested = list(holdout(p.iloc[train], count=4))
            local_t = predictions(soft_x[train], t[train], nested, lambda: boost(args.threads))
            residual_squared = (t[train] - local_t) ** 2
            variance_model = boost(args.threads).fit(soft_x[train], residual_squared)
            floor = max(.001, np.mean(residual_squared) * .10)
            conditional_var[test] = np.maximum(floor, variance_model.predict(soft_x[test]))
        keyed[f"{name}_conditional_variance"] = conditional_var
        keyed[f"{name}_residual"] = t_res
        keyed[f"{name}_prediction"] = tp[keys[-1]]
        fitted = SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True).fit_transform(w[False])
        # Keep an independent basis for the fixed effects and missingness indicators.
        from scipy.linalg import qr
        fitted = FoldWinsorizer().fit_transform(fitted)
        z = fitted - fitted.mean(0)
        _, r, order = qr(z, mode="economic", pivoting=True)
        good = np.abs(np.diag(r)) > 1e-9
        traditional = np.column_stack([np.ones(len(p)), t, fitted[:, order[:len(good)][good]]])
        for outcome in OUTCOMES:
            y = p[outcome].to_numpy()
            meta = {"treatment": name, "outcome": outcome, "n": len(p), "estimand": "raw return per unit treatment"}
            m1 = coefficient(*clustered_fit(y, traditional, p), 1)
            models.append(meta | m1 | {"model": "M1 OLS-FE"})
            m2, prob = propensity(p, w[False], t, y, outer, args.threads)
            models.append(meta | m2 | {"model": "M2 AIPW", "estimand": "positive versus nonpositive treatment"})
            keyed[f"{name}_propensity"] = prob
            for model in keys:
                row = diagnostics(p, t, y, tp[model], yp[model, outcome])
                models.append(meta | row | {"model": model})
            y_res = y - yp[keys[-1], outcome]
            keyed[f"{outcome}_residual"] = y_res
            do_shap = outcome == SHAP_OUTCOME and name in ("t_subst", "t_wash")
            cate, group, effects, interactions = forest_fold(p, t, y, w[True], x, outer,
                                                            args.trees, args.threads, do_shap)
            shap_table.extend(meta | row for row in effects)
            pairs.extend(meta | row for row in interactions)
            keyed[f"cate_{name}_{outcome}"] = cate
            keyed[f"gates_{name}_{outcome}"] = group
            # Average an outcome-residual correction using fold-specific variance estimates.
            pseudo = cate + t_res * (y_res - t_res * cate) / conditional_var
            pred = coefficient(*clustered_fit(pseudo, np.ones((len(p), 1)), p), 0)
            models.append(meta | pred | {"model": "M6 Honest CausalForestDML",
                                        "estimand": "augmented average marginal effect",
                                        "forest_cate_mean": cate.mean()})
            calibration.extend(meta | row for row in heterogeneity(p, pseudo, cate, group))
            profiles.extend(meta | row for row in clan(p, group))
            print(f"Pricing {name} / {outcome}: {len(p):,} observations", flush=True)
    result = pd.DataFrame(models)
    for _, rows in result.groupby("model"):
        valid = rows.p.notna()
        result.loc[rows.index[valid], "p_holm"] = multipletests(rows.loc[valid, "p"], method="holm")[1]
    save_table(result, "model_matrix")
    save_table(pd.DataFrame(calibration), "blp_gates")
    save_table(pd.DataFrame(profiles), "clan")
    save_table(pd.DataFrame(shap_table), "treeshap")
    save_table(pd.DataFrame(pairs), "treeshap_interactions")
    atomic_parquet(keyed, OUT / "pricing_scores.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=int, default=96)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

"""Forward text pricing, dynamic estimates, falsification and scientific figures."""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from cpu_events import atomic_parquet
from rebuild_common import BENCHMARK_CUTOFF, FIG, HORIZONS, OUT, OUTCOMES, RELEASE, SEED, legacy, path_column, save_table

MODELS = legacy("07_causal_models")
PANEL = legacy("06_build_panel")
OLD = MODELS
FORWARD_ALPHAS = (1., 5., 20., 100., 500., 2_000., 10_000., 50_000., 100_000.)
FORWARD_CV_QUARTERS = 3


def valid_price_labels(frame, calendar, horizon):
    idx = calendar.searchsorted(frame.event_date)
    return calendar[idx + horizon]


def forward_splits(panel, outcome_end):
    """Select recent chronological validation quarters beyond every encoder's fit cutoff."""
    past_blocks = []
    eligible = panel.loc[panel.local_call_date.ge(BENCHMARK_CUTOFF) & panel.event_date.ge(BENCHMARK_CUTOFF)]
    for quarter, block in eligible.groupby("quarter", sort=True):
        cutoff = block.event_date.min()
        test = block.index.to_numpy()
        train = np.flatnonzero(outcome_end < cutoff)
        if len(train) < 400:
            continue
        if len(past_blocks) >= FORWARD_CV_QUARTERS:
            inner = [(fit, validation[outcome_end[validation] < cutoff])
                     for fit, validation in past_blocks[-FORWARD_CV_QUARTERS:]]
            if all(len(validation) for _, validation in inner):
                yield quarter, cutoff, train, test, inner
        past_blocks.append((train, test))


def tuned_forward_ridge(design, y, train, test, inner):
    errors = np.zeros(len(FORWARD_ALPHAS))
    for fit, validation in inner:
        preprocess = MODELS.ridge_model()[:-1]
        x_fit = preprocess.fit_transform(design[fit])
        x_val = preprocess.transform(design[validation])
        for idx, alpha in enumerate(FORWARD_ALPHAS):
            residual = y[validation] - Ridge(alpha=alpha).fit(x_fit, y[fit]).predict(x_val)
            errors[idx] += residual @ residual
    errors /= sum(len(validation) for _, validation in inner)
    best = int(np.argmin(errors))
    preprocess = MODELS.ridge_model()[:-1]
    x_train = preprocess.fit_transform(design[train])
    x_test = preprocess.transform(design[test])
    chosen = Ridge(alpha=FORWARD_ALPHAS[best]).fit(x_train, y[train]).predict(x_test)
    fixed = Ridge(alpha=20).fit(x_train, y[train]).predict(x_test) if FORWARD_ALPHAS[best] != 20 else chosen
    tuning = [{"alpha": alpha, "validation_mse": errors[idx], "selected": idx == best}
              for idx, alpha in enumerate(FORWARD_ALPHAS)]
    return chosen, fixed, tuning


def forward_text(panel):
    """Fit only on realized prior labels. Portfolio cut points use earlier predictions."""
    p = panel.sort_values("event_date").reset_index(drop=True)
    with np.load(OUT / "representations.npz", allow_pickle=False) as data:
        ids = pd.Index(data["event_id"]).get_indexer(p.event_id)
        codes = {name: data[name][ids] for name in data.files if name != "event_id"}
    codes["B5_prepared"] = codes["B5"][:, :1]
    codes["B5_qa"] = codes["B5"][:, 1:]
    codes["B3_single_ai"] = p[["b3_ai_share_prepared", "b3_ai_share_qa"]].to_numpy()[:, None]
    timestamps_known = p.latest_current_filed.le(p.event_date)
    financial = p.copy()
    release_keys = ["SUE", "rev_yoy", "eps_yoy", "gross_margin_change", "net_margin_change"]
    financial.loc[~timestamps_known, release_keys] = np.nan
    controls = MODELS.controls(financial).to_numpy()
    y = p.car_0_1.to_numpy()
    outcome_end = valid_price_labels(p, PANEL.EventReturns().sessions, 1)
    y_hat = np.full(len(p), np.nan)
    all_scores = {k: np.full(len(p), np.nan) for k in codes}
    fixed_predictions = {k: np.full(len(p), np.nan) for k in ("financial_baseline", *codes)}
    groups = {k: np.zeros(len(p), dtype=int) for k in [*codes, "financial_SUE"]}
    fold_rows, tuning_rows = [], []
    for quarter, cutoff, i, j, inner in forward_splits(p, outcome_end):
        fold_row = {"quarter": quarter, "n_fit": len(i), "n_test": len(j),
                    "first_score_date": cutoff, "last_fit_label": outcome_end[i].max(),
                    "n_inner_folds": len(inner)}
        for step, (fit, val) in enumerate(inner, 1):
            fold_row.update({f"inner_{step}_first_score": p.event_date.iloc[val].min(),
                             f"inner_{step}_last_fit_label": outcome_end[fit].max(),
                             f"inner_{step}_last_validation_label": outcome_end[val].max(),
                             f"inner_{step}_n_validation": len(val)})
        fold_rows.append(fold_row)
        for name in fixed_predictions:
            design = controls
            if name != "financial_baseline":
                design = np.column_stack([controls, codes[name].reshape(len(p), -1)])
            forecast, fixed, tuning = tuned_forward_ridge(design, y, i, j, inner)
            fixed_predictions[name][j] = fixed
            tuning_rows.extend({"quarter": quarter, "model": name, **entry} for entry in tuning)
            if name == "financial_baseline":
                y_hat[j] = forecast
            else:
                score = forecast - y_hat[j]
                historical = all_scores[name][i]
                historical = historical[np.isfinite(historical)]
                # The first scoring block is a burn-in for portfolio cut points.
                if len(historical) >= 100:
                    bounds = np.quantile(historical, [.2, .4, .6, .8])
                    groups[name][j] = np.searchsorted(bounds, score, side="left") + 1
                all_scores[name][j] = score
        sue = financial.SUE.to_numpy()
        bounds = np.nanquantile(sue[i], [.2, .4, .6, .8])
        groups["financial_SUE"][j] = np.where(np.isfinite(sue[j]),
                                             np.searchsorted(bounds, sue[j], side="left") + 1, 0)
    out = p[["event_id", "issuer_id", "event_week", "event_date", "quarter", "SUE", *OUTCOMES, "car_2_60"]].copy()
    out["baseline_return"] = y_hat
    out["financial_SUE_known"] = financial.SUE
    for name, score in all_scores.items():
        out[f"score_{name}"] = score
    for name, labels in groups.items():
        out[f"portfolio_{name}"] = labels
    atomic_parquet(out, OUT / "forward_text_scores.parquet")
    save_table(pd.DataFrame(fold_rows), "forward_text_folds")
    save_table(pd.DataFrame(tuning_rows), "forward_text_tuning")
    test = np.isfinite(y_hat)
    baseline_r2 = r2_score(y[test], y_hat[test])
    fixed_baseline_r2 = r2_score(y[test], fixed_predictions["financial_baseline"][test])
    gains = [{"model": name, "n": test.sum(), "baseline_r2": baseline_r2,
              "text_r2": r2_score(y[test], y_hat[test] + values[test]),
              "fixed_alpha_20_baseline_r2": fixed_baseline_r2,
              "fixed_alpha_20_incremental_r2": r2_score(y[test], fixed_predictions[name][test]) - fixed_baseline_r2}
             for name, values in all_scores.items()]
    gain_table = pd.DataFrame(gains).assign(incremental_r2=lambda t: t.text_r2 - t.baseline_r2)
    save_table(gain_table, "forward_text_gain")
    names = ["B5", "B5_prepared", "B5_qa", "financial_SUE"]
    common = np.logical_and.reduce([groups[name] > 0 for name in names])
    sample = p.loc[common]
    port, joint = [], []
    for name in names:
        labels = groups[name][common]
        ind = labels[:, None] == np.arange(1, 6)
        scores = p.SUE.to_numpy()[common] if name == "financial_SUE" else all_scores[name][common]
        for outcome in (*OUTCOMES, "car_2_60"):
            observed = sample[outcome].to_numpy()
            params, cov, df = OLD.clustered_fit(observed, ind, sample)
            for q in range(5):
                port.append({"model": name, "outcome": outcome, "group": f"Q{q + 1}",
                             "n": ind[:, q].sum(), **OLD.coefficient(params, cov, df, q)})
            contrast = np.array([-1, 0, 0, 0, 1])
            port.append({"model": name, "outcome": outcome, "group": "Q5-Q1", "n": len(sample),
                         "monotone": bool((np.diff(params) >= 0).all()),
                         **OLD.interval(contrast @ params, np.sqrt(max(0, contrast @ cov @ contrast)), df)})
            sp = (scores - scores.mean()) / scores.std()
            port.append({"model": name, "outcome": outcome, "group": "score_slope_1sd", "n": len(sample),
                         **MODELS.regression(sample, sp, observed)})
    for outcome in (*OUTCOMES, "car_2_60"):
        values = np.column_stack([p.SUE.to_numpy()[common], all_scores["B5_prepared"][common],
                                  all_scores["B5_qa"][common]])
        standardized = (values - values.mean(0)) / values.std(0)
        params, cov, df = MODELS.fit_scores(sample, standardized, sample[outcome])
        joint.extend({"outcome": outcome, "feature": name, "n": len(sample),
                      **OLD.coefficient(params, cov, df, j)}
                     for j, name in enumerate(["financial_SUE", "Prepared", "Q&A"], 1))
        difference = np.array([0, 0, -1, 1.])
        joint.append({"outcome": outcome, "feature": "Q&A minus Prepared", "n": len(sample),
                      **OLD.interval(difference @ params, np.sqrt(max(0, difference @ cov @ difference)), df)})
        denom = params[2]
        if abs(denom) > 1e-12:
            ratio = params[3] / denom
            g = np.array([0, 0, -ratio / denom, 1 / denom])
            joint.append({"outcome": outcome, "feature": "Q&A / Prepared slope ratio", "n": len(sample),
                          "estimate": ratio, "se": np.sqrt(max(0, g @ cov @ g))})
    save_table(pd.DataFrame(port), "text_quintiles")
    save_table(pd.DataFrame(joint), "text_prepared_qa")


def dynamics(p):
    cols = [path_column(h) for h in HORIZONS]
    x = MODELS.controls(p, soft=True, placebo=True).drop(columns=["vol_60d", "turn_20d"])
    y = p[cols].to_numpy()
    t_cols = ["t_subst", "t_wash"]
    t = p[t_cols].to_numpy()
    splits = list(MODELS.holdout(p))
    # Shared ridge factorization for all daily horizons keeps the same controls on both sides.
    scores = np.column_stack([t, y])
    residual = scores - MODELS.predictions(x, scores, splits, MODELS.ridge_model)
    reports = []
    for j, horizon in enumerate(HORIZONS, len(t_cols)):
        for i, name in enumerate(t_cols):
            stats = MODELS.regression(p, residual[:, i], residual[:, j])
            reports.append({"horizon": horizon, "treatment": name, "n": len(p),
                            "path_base": "-10" if horizon < 0 else "0",
                            "nuisance": "purged multitarget ridge", **stats})
    save_table(pd.DataFrame(reports), "dynamic_response")


def repricing(all_calls):
    """Compare exposure defined before ChatGPT with same-date risk-adjusted returns."""
    market = PANEL.EventReturns()
    dates = ["2022-10-14", "2022-11-04", "2022-11-18", "2022-11-30"]
    hist = all_calls[all_calls.local_call_date.between("2022-01-01", "2022-09-30")]
    initial = hist.groupby("issuer_id").agg(
        technical_text=("ai_prepared", "mean"), quantified_text=("quantified_all_prepared", "mean"),
        rd_pre=("rd_prior", "median"), lookback_calls=("event_id", "size"),
        symbol=("symbol", "last"), sector=("sector", "last"), size=("log_mcap", "last"))
    initial = initial[initial.lookback_calls.ge(2)].copy()
    initial["rd_unknown"] = initial.rd_pre.isna().astype(float)
    initial["rd_pre"] = initial.rd_pre.fillna(initial.rd_pre.median())
    # Standardize all components within the same frozen pre-release issuer panel.
    columns = ["technical_text", "quantified_text", "rd_pre"]
    z = initial[columns].rank(pct=True)
    initial["pre_exposure"] = z.mean(axis=1)
    initial["pre_high"] = initial.pre_exposure.ge(initial.pre_exposure.quantile(.75)).astype(float)
    future = all_calls[all_calls.local_call_date.between("2023-01-01", "2023-12-31")]
    future_mean = future.groupby("issuer_id").ai_prepared.mean()
    was_low = initial.technical_text.le(initial.technical_text.median())
    future_high = initial.index.to_series().map(future_mean)
    initial["post_adopter_description"] = was_low & future_high.ge(future_mean.quantile(.75)) & initial.pre_high.eq(0)
    details, rows = [], []
    for dt in dates:
        d = pd.Timestamp(dt)
        for firm, row in initial.iterrows():
            paths = market.paths(row.symbol, d, "ff6", longest=20)
            if paths is None:
                continue
            a, b, _, _ = paths
            rec = row.to_dict() | {"issuer_id": firm, "date": d}
            for name, window in {"m10_m2": (-10, -2), "0_1": (0, 1), "0_5": (0, 5),
                                 "1_5": (1, 5), "2_20": (2, 20)}.items():
                sl = slice(window[0] + 20, window[1] + 21)
                rec[name] = (a[sl] - b[sl]).sum()
            details.append(rec)
    detail = pd.DataFrame(details)
    for d, block in detail.groupby("date"):
        for window in ("m10_m2", "0_1", "0_5", "1_5", "2_20"):
            stat = block.dropna(subset=[window])
            root = pd.get_dummies(stat.sector, drop_first=True, dtype=float)
            import statsmodels.api as sm

            for contrast in ("pre_high", "pre_exposure"):
                design = np.column_stack([np.ones(len(stat)), stat[contrast], stat.rd_unknown,
                                          stat["size"].fillna(initial["size"].median()), root])
                fit = sm.OLS(stat[window], design).fit(cov_type="HC3")
                rows.append({"date": d, "window": window, "contrast": contrast, "n": len(stat),
                             "design": "frozen pre-release exposure, sector FE and HC3",
                             **OLD.interval(fit.params.iloc[1], fit.bse.iloc[1], fit.df_resid)})
            released = stat.loc[stat.pre_high.eq(1) | stat.post_adopter_description].copy()
            if d == RELEASE and released.post_adopter_description.any():
                contrasts = released.groupby("pre_high")[window].mean()
                rows.append({"date": d, "window": window, "contrast": "pre_high_minus_future_adopter",
                             "n": len(released), "estimate": contrasts.get(1, np.nan) - contrasts.get(0, np.nan),
                             "design": "ex post descriptive comparison"})
    save_table(pd.DataFrame(rows), "chatgpt_repricing")
    atomic_parquet(detail, OUT / "chatgpt_issuer_windows.parquet")


def permutation(p, t, y, draws):
    rng = np.random.default_rng(SEED)
    groups = [np.asarray(indices) for indices in p.groupby(["peer_block", "quarter"]).indices.values()
              if len(indices) >= 2]
    movable = sum(len(g) for g in groups)
    t_within = np.zeros_like(t)
    y_within = np.zeros_like(y)
    for block in groups:
        t_within[block] = t[block] - t[block].mean()
        y_within[block] = y[block] - y[block].mean()
    denominator = t_within @ t_within
    if denominator <= 0:
        raise ValueError("No within-peer treatment variation to permute")
    actual = (t_within @ y_within) / denominator
    null = np.empty(draws)
    for j in range(draws):
        shuffle = t_within.copy()
        for block in groups:
            shuffle[block] = rng.permutation(t_within[block])
        null[j] = (shuffle @ y_within) / denominator
    empirical = (1 + (np.abs(null) >= abs(actual)).sum()) / (1 + len(null))
    return actual, null, empirical, movable


def robustness(p, args):
    estimate_rows, permutation_rows = [], []
    base = p.copy()
    settings = [
        ("01_main_ff6_bhar60", "bhar_2_60", None, 90, False),
        ("02_ff3_bhar60", "ff3_bhar_2_60", None, 90, False),
        ("03_ff6_car60", "car_2_60", None, 90, False),
        ("04_ff6_bhar20", "bhar_2_20", None, 90, False),
        ("05_immediate_m1_p1", "car_m1_1", None, 90, False),
        ("06_confirmed_premarket", "car_0_1", base.premarket & ~base.time_suspect, 90, False),
        ("07_confirmed_after_close", "car_0_1", base.after_close & ~base.time_suspect, 90, False),
        ("08_wider_120d_embargo", "bhar_2_60", None, 120, False),
        ("09_exclude_five_hubs", "bhar_2_60", ~base.symbol.isin(["NVDA", "MSFT", "GOOGL", "META", "CRM"]), 90, False),
        ("10_pre_event_falsification", "car_m20_m2", None, 90, True),
    ]
    for label, outcome, mask, embargo, placebo in settings:
        s = base.loc[mask] if mask is not None else base
        s = s.dropna(subset=[outcome]).reset_index(drop=True)
        w = MODELS.controls(s, soft=True, placebo=placebo)
        if placebo:
            w = w.drop(columns=["car_m20_m11", "vol_60d", "turn_20d"])
        splits = list(MODELS.holdout(s, embargo))
        y = s[outcome].to_numpy()
        yh = MODELS.predictions(w, y, splits, lambda: MODELS.boost(args.threads))
        for name in MODELS.TREATMENTS:
            t = s[name].to_numpy()
            th = MODELS.predictions(w, t, splits, lambda: MODELS.boost(args.threads))
            row = {"specification": label, "outcome": outcome, "treatment": name,
                   "n": len(s), "embargo_days": embargo, **MODELS.diagnostics(s, t, y, th, yh)}
            if label.startswith("01"):
                actual, null, pval, moved = permutation(s, t - th, y - yh, args.draws)
                permutation_rows.extend({"treatment": name, "draw": k, "estimate": v,
                                         "observed": actual, "p_empirical": pval, "n_movable": moved}
                                        for k, v in enumerate(null))
            estimate_rows.append(row)
    alt = MODELS.open_panel().dropna(subset=["t_ai_b4", "bhar_2_60"]).reset_index(drop=True)
    w = MODELS.controls(alt, soft=True)
    t, y = alt.t_ai_b4.to_numpy(), alt.bhar_2_60.to_numpy()
    splits = list(MODELS.holdout(alt))
    th, yh = (MODELS.predictions(w, value, splits, lambda: MODELS.boost(args.threads)) for value in (t, y))
    estimate_rows.append({"specification": "supplement_full_early_encoder", "outcome": "bhar_2_60",
                          "treatment": "t_ai_b4", "n": len(alt), "embargo_days": 90,
                          **MODELS.diagnostics(alt, t, y, th, yh)})
    # Record treatment-specific support and the original observed-R&D specification.
    full = MODELS.open_panel()
    for name in ("t_ai", "t_subst", "t_wash"):
        treatment = "t_wash_observed_rd" if name == "t_wash" else name
        specification = ("supplement_original_observed_rd" if name == "t_wash"
                         else "supplement_treatment_available_support")
        subset = [*MODELS.TREATMENTS, treatment] if name == "t_wash" else [treatment]
        available = full.dropna(subset=[*subset, *OUTCOMES]).reset_index(drop=True)
        w = MODELS.controls(available, soft=True)
        splits = list(MODELS.holdout(available))
        t = available[treatment].to_numpy()
        th = MODELS.predictions(w, t, splits, lambda: MODELS.boost(args.threads))
        for outcome in OUTCOMES:
            y = available[outcome].to_numpy()
            yh = MODELS.predictions(w, y, splits, lambda: MODELS.boost(args.threads))
            estimate_rows.append({"specification": specification, "outcome": outcome,
                                  "treatment": name, "n": len(available), "embargo_days": 90,
                                  **MODELS.diagnostics(available, t, y, th, yh)})
    save_table(pd.DataFrame(estimate_rows), "robustness_matrix")
    save_table(pd.DataFrame(permutation_rows), "peer_quarter_permutation")


BLUE, ORANGE, GREY, TEAL = "#225184", "#AE562A", "#647184", "#298278"
COLORS = [BLUE, ORANGE, TEAL, GREY]
SHORT = {"t_ai": "AI innovation", "t_subst": "Substantive AI", "t_wash": "Promotional disclosure"}
WINDOW_LABEL = {"car_0_1": "CAR [0, +1]", "bhar_2_20": "BHAR [+2, +20]", "bhar_2_60": "BHAR [+2, +60]"}


def table(name):
    return pd.read_csv(OUT / "tables" / f"{name}.csv")


def ci_x(ax, rows, positions, color=BLUE, scale=100):
    """Plot point estimates and the actual table interval, including asymmetric intervals."""
    lower = rows.ci_low.to_numpy(dtype=float) * scale
    upper = rows.ci_high.to_numpy(dtype=float) * scale
    estimates = rows.estimate.to_numpy(dtype=float) * scale
    ax.hlines(positions, lower, upper, color=color, lw=.9, alpha=.8)
    ax.scatter(estimates, positions, color=color, s=11, zorder=3)


def figure_style():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.use("Agg")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.titlesize": 8,
                         "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#7D8995",
                         "axes.linewidth": .55, "xtick.major.width": .55, "ytick.major.width": .55,
                         "axes.labelcolor": "#182739", "text.color": "#182739",
                         "xtick.color": "#26384A", "ytick.color": "#26384A"})
    return plt


def label(ax, char, title):
    ax.set_title(rf"$\bf{{{char}}}$" + "   " + title, loc="left", pad=6)


def save(fig, name, plt):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = []
    for axis in fig.axes:
        p = axis.get_position()
        box = axis.get_tightbbox(renderer)
        if box is not None:
            bounds.append({"axis": len(bounds), "x0": p.x0, "x1": p.x1, "y0": p.y0, "y1": p.y1,
                           "tight_left_px": box.x0, "tight_right_px": box.x1,
                           "tight_bottom_px": box.y0, "tight_top_px": box.y1})
    fig.savefig(FIG / f"{name}.pdf", facecolor="white")
    fig.savefig(FIG / f"{name}.png", dpi=450, facecolor="white")
    plt.close(fig)
    return [{"figure": name, **row} for row in bounds]


def render(p):
    plt = figure_style()
    audit = []
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.65), layout="constrained", width_ratios=[1.05, 1])
    label(ax[0], "a", "Formation, diffusion and pricing")
    ax[0].axis("off")
    import json
    from cpu_events import GPU

    blocks = json.loads((GPU / "gpu_run.json").read_text())["bge_chunks"]
    steps = [("Formation", f"{blocks:,} BGE blocks · 768 dimensions\nPCA(48) → Top-K SAE(128, 8)"),
             ("Diffusion", "Quarterly lagged peer graph\n30-day Hawkes attribution"),
             ("Pricing", "FF5 + Momentum outcomes\nPurged DML and honest forest")]
    for i, (title, detail) in enumerate(steps):
        y = .88 - i * .31
        ax[0].text(.06, y, title, color=COLORS[i], weight="bold", transform=ax[0].transAxes)
        ax[0].text(.06, y - .12, detail, transform=ax[0].transAxes, linespacing=1.25)
        if i < 2:
            ax[0].annotate("", xy=(.035, y - .23), xytext=(.035, y - .08), xycoords="axes fraction",
                           arrowprops={"arrowstyle": "->", "color": "#A2AFBA", "lw": .75})
    label(ax[1], "b", "Sample counts")
    funnel = table("sample_funnel")
    main = funnel.iloc[[0, 1, -3, -2, -1]]
    tags = ["Raw transcripts", "GPU-aligned", "Market-ready", "After encoder freeze", "Common treatment sample"]
    positions = np.arange(len(tags))[::-1]
    ax[1].barh(positions, main.remaining, color=[GREY] * 4 + [BLUE], height=.56)
    ax[1].set_yticks(positions, tags)
    ax[1].set_xlim(0, main.remaining.max() * 1.22)
    for y, n in zip(positions, main.remaining):
        ax[1].text(n + 150, y, f"{n:,}", va="center")
    ax[1].set_xlabel("Calls")
    audit += save(fig, "figure_1_pipeline", plt)

    rep = table("representation_comparison")
    gain = table("forward_text_gain").set_index("model")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.65), layout="constrained")
    label(ax[0, 0], "a", "Reconstruction and sparsity")
    x = 100 * rep.nonzero_share
    y = rep.r2_common_block_space.fillna(rep.r2_original_space)
    top = rep.model.str.startswith("B4")
    ax[0, 0].scatter(x[top], y[top], color="#A3BCD4", s=14, label="SAE grid")
    offsets = {"B1": (-11, 8), "B2_dense": (-42, -10), "B2": (3, 5), "B3": (4, -8)}
    for i, row in rep[rep.model.isin(offsets)].iterrows():
        ax[0, 0].scatter(x[i], y[i], color=BLUE, s=13)
        ax[0, 0].annotate(row.model, (x[i], y[i]), xytext=offsets[row.model],
                          textcoords="offset points", fontsize=6)
    for name, marker, color in [("B4", "o", BLUE), ("B5", "x", ORANGE)]:
        index = rep.index[rep.model.eq(name)][0]
        # Separate coincident points visually while preserving the plotted coordinates.
        ax[0, 0].scatter(x[index], y[index], color=color, s=30, marker=marker, label=name)
    ax[0, 0].legend(frameon=False, loc="upper right", ncol=3)
    ax[0, 0].set(xlabel="Nonzero activations (%)", ylabel="Held-out block reconstruction R²", ylim=(0, .51))
    label(ax[0, 1], "b", "Topic coherence and length")
    main = rep.set_index("model").loc[["B1", "B2", "B3", "B4", "B5"]]
    pos = np.arange(len(main))
    ax[0, 1].bar(pos - .17, main.coherence, .32, color=BLUE, label="Top-block coherence")
    ax[0, 1].bar(pos + .17, main.log_chunks_corr, .32, color=GREY, label="Log-chunks correlation")
    ax[0, 1].set_xticks(pos, main.index)
    ax[0, 1].axhline(0, color="#B5BFC7", lw=.6)
    ax[0, 1].legend(frameon=False, loc="best")
    label(ax[1, 0], "c", "Forward text gain with tuned ridge")
    scores = gain.loc[main.index].incremental_r2 * 100
    ax[1, 0].bar(scores.index, scores, color=[GREY] * 4 + [BLUE])
    ax[1, 0].axhline(0, color="#B5BFC7", lw=.6)
    ax[1, 0].set_ylabel("Incremental R² (pp)")
    label(ax[1, 1], "d", "Narrative themes in prepared remarks")
    trend = table("topic_quarters").set_index("quarter")
    trace = {"ai_prepared": "AI exposure", "topic_prepared_shareholder_cash": "Shareholder returns",
             "topic_prepared_guidance_demand": "Guidance and demand", "topic_prepared_margin_supply": "Margin and supply"}
    baseline = trend.loc["2022Q1", list(trace)]
    if not (np.isfinite(baseline).all() and baseline.gt(0).all()):
        raise ValueError("2022Q1 topic means must be positive for indexing")
    indexed = trend[list(trace)].divide(baseline) * 100
    pos = np.arange(len(trend))
    ax[1, 1].axhline(100, color="#B5BFC7", lw=.6)
    for (topic, name), color, style in zip(trace.items(), COLORS, ["-", "--", "-.", ":"]):
        ax[1, 1].plot(pos, indexed[topic], color=color, ls=style, lw=1.3, label=name)
    ax[1, 1].set_xticks(pos[::4], trend.index[::4])
    ax[1, 1].set_ylabel("Activation index (2022Q1 = 100)")
    ax[1, 1].legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -.23))
    audit += save(fig, "figure_2_representation", plt)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.15), layout="constrained", width_ratios=[1.2, 1])
    label(ax[0], "a", "Selected hubs and receiving sectors")
    ax[0].set(xlim=(0, 1), ylim=(0, 1))
    ax[0].axis("off")
    edges = pd.read_parquet(OUT / "peer_edges.parquet")
    hubs = ["NVDA", "MSFT", "GOOGL", "META", "CRM"]
    recent = edges[(edges.quarter >= "2024Q1") & edges.to_symbol.isin(hubs)].copy()
    recent["display_sector"] = recent.from_sector.replace({"Communication Services": "Communication",
                                                          "Financial Services": "Financials",
                                                          "Industrials": "Industrial",
                                                          "Healthcare": "Health care"})
    vals = recent.groupby(["to_symbol", "display_sector"]).weight.sum()
    sectors = vals.groupby("display_sector").sum().nlargest(7).index.tolist()
    for i, item in enumerate(hubs):
        a = .85 - .17 * i
        ax[0].text(.06, a, item, color=BLUE, weight="bold", va="center")
        for j, sector in enumerate(sectors):
            w = vals.get((item, sector), 0)
            if w <= 0:
                continue
            b = .90 - j * .12
            ax[0].annotate("", xy=(.64, b), xytext=(.27, a),
                           arrowprops={"arrowstyle": "->", "lw": .28 + w / vals.max() * 2.2,
                                       "color": BLUE, "alpha": .34, "connectionstyle": "arc3,rad=.10"})
    for j, sector in enumerate(sectors):
        ax[0].text(.67, .90 - j * .12, sector, va="center", fontsize=6.3)
    ax[0].text(.06, .035, "Edge width shows summed lagged graph weights", color=GREY, fontsize=6)
    label(ax[1], "b", "Effective Hawkes branching ratio")
    h = table("hawkes_parameters")
    for i, half in enumerate([15, 30, 60]):
        data = h[h.half_life.eq(half)].set_index("phase").loc[["Pre", "Boom", "2025H1"]]
        ax[1].plot(range(len(data)), data.branching_ratio, color=COLORS[i], linestyle=["--", "-", ":"][i],
                   marker="o", ms=3, label=f"{half} days")
    ax[1].set_xticks([0, 1, 2], ["Pre-launch", "Boom", "2025 H1"])
    ax[1].set_ylabel("Expected offspring per mark")
    ax[1].legend(title="Half-life", frameon=False, loc="best")
    audit += save(fig, "figure_3_diffusion", plt)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    ports = table("text_quintiles")
    for axis, letter, outcome in zip(ax, "ab", ("car_0_1", "bhar_2_60")):
        label(axis, letter, WINDOW_LABEL[outcome])
        for i, (method, desc) in enumerate(zip(["B5", "B5_qa", "B5_prepared", "financial_SUE"],
                                               ["SUE.txt", "Q&A", "Prepared", "Financial SUE"])):
            df = ports[(ports.outcome == outcome) & ports.model.eq(method)].iloc[:5]
            xpos = np.arange(1, 6) + (i - 1.5) * .085
            axis.vlines(xpos, df.ci_low * 100, df.ci_high * 100, color=COLORS[i], alpha=.50, lw=.7)
            axis.plot(xpos, df.estimate * 100, color=COLORS[i], lw=1.25, marker=["o", "s", "^", "D"][i],
                      ms=3, label=desc)
        axis.axhline(0, color="#9BA7AE", lw=.6)
        axis.set_xticks(range(1, 6), [f"Q{i}" for i in range(1, 6)])
        axis.set(xlabel="Group from historical score cut points", ylabel="Mean abnormal return (%)")
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + .21 * (hi - lo))
    ax[0].legend(frameon=False, ncol=2, loc="upper left")
    audit += save(fig, "figure_4_text_pricing", plt)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained", width_ratios=[1, 2.35])
    dynamic = table("dynamic_response")
    for axis, letter, before, title in zip(ax, "ab", (True, False), ("Before the event", "Event and subsequent response")):
        label(axis, letter, title)
        for i, key in enumerate(("t_subst", "t_wash")):
            rows = dynamic[dynamic.treatment.eq(key) & (dynamic.horizon.lt(0) == before)]
            axis.fill_between(rows.horizon, 100 * rows.ci_low, 100 * rows.ci_high,
                              color=COLORS[i], alpha=.17, lw=0)
            axis.plot(rows.horizon, rows.estimate * 100, label=SHORT[key], color=COLORS[i], lw=1.3)
        axis.axhline(0, color=GREY, lw=.65)
        axis.set(xlabel="Trading days relative to call", ylabel="Effect on cumulative CAR (pp)")
    ax[1].legend(frameon=False, loc="best")
    audit += save(fig, "figure_5_dynamic", plt)

    models = table("model_matrix")
    names = models.model.drop_duplicates().tolist()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained", width_ratios=[1.9, 1])
    label(ax[0], "a", "Continuous estimates")
    label(ax[1], "b", "Binary treatment contrast")
    shortlist = ["OLS-FE", "Random DML", "Purged DML", "Text + purged DML", "Honest forest"]
    selected = [m for m in names if "M2" not in m]
    for k, (outcome, color) in enumerate([("car_0_1", BLUE), ("bhar_2_60", ORANGE)]):
        data = models[models.outcome.eq(outcome) & models.treatment.eq("t_ai")].set_index("model")
        ci_x(ax[0], data.loc[selected], np.arange(5) + (k - .5) * .19, color)
        ci_x(ax[1], data.loc[[m for m in names if "M2" in m]], [1 - k], color)
    for axis in ax:
        axis.axvline(0, color=GREY, lw=.6)
    ax[0].set_yticks(np.arange(5), shortlist)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Return difference per unit of AI innovation (pp)")
    ax[1].set_yticks([1, 0], ["Immediate", "Drift"])
    ax[1].set_xlabel("AIPW return difference (pp)")
    for outcome, color in [("car_0_1", BLUE), ("bhar_2_60", ORANGE)]:
        ax[0].plot([], [], "o", color=color, ms=3, label=WINDOW_LABEL[outcome])
    ax[0].legend(frameon=False)
    audit += save(fig, "figure_6_estimators", plt)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.35), layout="constrained", width_ratios=[1.05, .9, 1.15])
    gates = table("blp_gates")
    label(ax[0], "a", "Held-out GATES")
    for i, key in enumerate(("t_subst", "t_wash")):
        g = gates[gates.outcome.eq("bhar_2_60") & gates.treatment.eq(key) &
                  gates.group.isin([f"Q{x}" for x in range(1, 6)])]
        ci_x(ax[0], g, np.arange(1, 6) + (i - .5) * .22, COLORS[i])
        ax[0].plot([], [], "o", color=COLORS[i], ms=3, label=SHORT[key])
    ax[0].set_yticks(np.arange(1, 6), [f"Q{x}" for x in range(1, 6)])
    ax[0].axvline(0, ymax=.83, color=GREY, lw=.6)
    ax[0].set_xlabel("BHAR difference (pp)")
    ax[0].set_ylim(.60, 6.15)
    ax[0].legend(frameon=False, loc="upper left")
    label(ax[1], "b", "CLAN profiles")
    cl = table("clan")
    cl = cl[cl.outcome.eq("bhar_2_60") & cl.treatment.eq("t_wash")].copy()
    cl["standardized_difference"] = cl.estimate / p[cl.feature].std().reindex(cl.feature).to_numpy()
    ax[1].barh(np.arange(len(cl)), cl.standardized_difference, color=ORANGE, height=.56)
    ax[1].set_yticks(np.arange(len(cl)), [name.replace("_", " ") for name in cl.feature])
    ax[1].axvline(0, color=GREY, lw=.6)
    ax[1].set_xlabel("Q5 − Q1 (SD)")
    label(ax[2], "c", "TreeSHAP interactions")
    inte = table("treeshap_interactions")
    pairs = inte[inte.treatment.eq("t_wash")].groupby(["feature", "other"]).mean_abs_interaction.mean().nlargest(6)
    ax[2].barh(np.arange(len(pairs)), pairs.to_numpy() * 100, color=ORANGE, height=.56)
    words = {"rd_prior_filled": "R&D", "centrality": "Network", "log_mcap": "Size", "roa": "ROA",
             "capex_intensity": "Capex", "is_tech": "Tech"}
    ax[2].set_yticks(np.arange(len(pairs)), [f"{words[a]} × {words[b]}" for a, b in pairs.index])
    ax[2].invert_yaxis()
    ax[2].set_xlabel("Mean absolute attribution (pp)")
    audit += save(fig, "figure_7_heterogeneity", plt)

    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.75), layout="constrained")
    q = table("chatgpt_repricing")
    q = q[q.window.eq("0_1") & q.contrast.eq("pre_high")]
    label(ax[0, 0], "a", "ChatGPT release and placebo dates")
    ci_x(ax[0, 0], q.iloc[:-1], np.arange(len(q) - 1), GREY)
    ci_x(ax[0, 0], q.iloc[-1:], [len(q) - 1], BLUE)
    ax[0, 0].set_yticks(np.arange(len(q)), pd.to_datetime(q.date).dt.strftime("%b %d"))
    ax[0, 0].axvline(0, color=GREY, lw=.6)
    ax[0, 0].set_xlabel("High pre-exposure CAR difference (pp)")
    label(ax[0, 1], "b", "Peer-group × quarter permutation")
    for i, (name, key) in enumerate(table("peer_quarter_permutation").groupby("treatment")):
        ax[0, 1].hist(key.estimate * 100, bins=33, histtype="step", color=COLORS[i], label=SHORT[name])
        ax[0, 1].axvline(key.observed.iloc[0] * 100, color=COLORS[i], lw=.8, ls="--")
    ax[0, 1].set(xlabel="Permuted BHAR coefficient (pp)", ylabel="Draws")
    ax[0, 1].legend(frameon=False, loc="best")
    label(ax[1, 0], "c", "Positive innovation overlap")
    overlap = pd.read_parquet(OUT / "pricing_scores.parquet")
    for i, mask in enumerate([overlap.t_ai.le(0), overlap.t_ai.gt(0)]):
        ax[1, 0].hist(overlap.loc[mask, "t_ai_propensity"], bins=np.linspace(0, 1, 24),
                     density=True, histtype="step", lw=1.1, color=COLORS[i], label=["Nonpositive", "Positive"][i])
    ax[1, 0].set(xlabel="Held-out propensity", ylabel="Density")
    ax[1, 0].legend(frameon=False)
    label(ax[1, 1], "d", "Return benchmark and outcome window")
    r = table("robustness_matrix")
    r = r[r.specification.str[:2].isin(["01", "02", "03", "04"])]
    for i, key in enumerate(MODELS.TREATMENTS):
        s = r[r.treatment.eq(key)]
        ci_x(ax[1, 1], s, np.arange(4) + (i - 1) * .19, COLORS[i])
    ax[1, 1].axvline(0, color=GREY, lw=.6)
    ax[1, 1].set_yticks(range(4), ["FF6 BHAR +60", "FF3 BHAR +60", "FF6 CAR +60", "FF6 BHAR +20"])
    ax[1, 1].set_xlabel("Return difference (pp)")
    audit += save(fig, "figure_8_robustness", plt)
    save_table(pd.DataFrame(audit), "figure_layout")


def analysis(args):
    all_calls = pd.read_parquet(OUT / "panel.parquet")
    base = MODELS.open_panel().dropna(subset=[*MODELS.TREATMENTS, *OUTCOMES])
    themes = pd.read_parquet(OUT / "theme_hypergraph.parquet")
    theme = themes.assign(peer_block=themes.sector.astype(str) + ":" + themes.atom.astype(str))
    base = base.merge(theme[["issuer_id", "quarter", "peer_block"]], on=["issuer_id", "quarter"], validate="many_to_one")
    if args.figures_only:
        render(base)
        return
    forward_text(all_calls)
    print("Forward text pricing and quintile portfolios completed.", flush=True)
    dynamics(base)
    repricing(all_calls)
    print("Dynamic responses and release-date repricing completed.", flush=True)
    robustness(base, args)
    print("Robustness matrix and permutation completed.", flush=True)
    if not args.analysis_only:
        render(base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--draws", type=int, default=499)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figures-only", action="store_true")
    mode.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        analysis(args)

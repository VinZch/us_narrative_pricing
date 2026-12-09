"""Fit a predictable quarterly peer graph and daily marked network Hawkes model."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from cpu_events import GPU, MARKET, atomic_parquet, regime
from rebuild_common import ENCODER_CUTOFF, HALF_LIVES, OUT, legacy, save_table

FORM = legacy("04_sparse_narrative_sae")


def graph(snapshot, doc, codes, quarter):
    """Latest four historical quarters; center firm vectors before cosine matching."""
    grouped = snapshot.groupby("issuer_i", sort=True)
    issuers = np.asarray(list(grouped.indices))
    histories = [snapshot.iloc[rows].idx.to_numpy() for rows in grouped.indices.values()]
    profile = np.vstack([doc[rows].mean(axis=0) for rows in histories])
    topic_profile = np.vstack([codes[rows].mean(axis=0) for rows in histories])
    profile -= profile.mean(axis=0)
    profile /= np.maximum(1e-9, np.linalg.norm(profile, axis=1, keepdims=True))
    sims = profile @ profile.T
    np.fill_diagonal(sims, -1)
    best = np.argsort(-sims, axis=1, kind="stable")[:, :10]
    source = np.repeat(np.arange(len(issuers)), best.shape[1])
    dest = best.ravel()
    good = sims[source, dest] >= .20
    source, dest = source[good], dest[good]
    raw = sims[source, dest]
    weights = raw / np.bincount(source, weights=raw, minlength=len(issuers))[source]
    last = grouped.last()
    latest = last.local_call_date.to_numpy()
    edges = pd.DataFrame({"quarter": str(quarter), "from_i": issuers[source], "to_i": issuers[dest],
                          "similarity": raw, "weight": weights, "from_asof": latest[source],
                          "to_asof": latest[dest], "from_symbol": last.symbol.to_numpy()[source],
                          "to_symbol": last.symbol.to_numpy()[dest],
                          "from_sector": last.sector.to_numpy()[source], "to_sector": last.sector.to_numpy()[dest]})
    dominant = topic_profile.argmax(axis=1)
    labels = last.sector.to_numpy()
    hyper = pd.DataFrame({"quarter": str(quarter), "issuer_i": issuers, "sector": labels,
                          "atom": dominant, "weight": topic_profile.max(axis=1), "source_asof": latest})
    matrices = {"text": csr_matrix((weights, (source, dest)), shape=sims.shape)}
    for key, values in [("sic", last.sic2.to_numpy()), ("sector", labels), ("hyper", dominant)]:
        same = (values[:, None] == values[None, :])
        if key == "sic":
            same[values == "<NA>", :] = False
        np.fill_diagonal(same, False)
        matrices[key] = csr_matrix(same / np.maximum(1, same.sum(1, keepdims=True)))
    return issuers, edges, hyper, matrices, last.is_tech.to_numpy()


def intensity_fit(history):
    """Discrete daily intensity with a strictly lagged exponential history.

    Minimize the Poisson log likelihood for eligible issuer-days, including zero-event days.
    Coefficients are constrained nonnegative for the Hawkes interpretation.
    """
    d = history[["constant", "tech", "earnings_season", "trend", "self_history", "peer"]].to_numpy()
    outcome = history.high.to_numpy()
    x_event = d[outcome > 0]
    weights = outcome[outcome > 0]
    exposed = d.sum(0)
    def objective(params):
        lam = np.maximum(x_event @ params, 1e-12)
        return exposed @ params - weights @ np.log(lam), exposed - x_event.T @ (weights / lam)
    fit = minimize(objective, [.001, .001, .001, .001, .001, .001], jac=True,
                   bounds=[(1e-8, None), *[(0, None)] * 5], method="L-BFGS-B",
                   options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-6})
    if not fit.success:
        raise RuntimeError(f"Hawkes likelihood failed: {fit.message}")
    return fit.x


def abnormal_market():
    px = pd.read_parquet(MARKET / "prices.parquet", columns=["symbol", "date", "adj_close"])
    close = px.pivot(index="date", columns="symbol", values="adj_close").sort_index()
    ret = close.pct_change(fill_method=None)
    return ret.sub(ret.SPY, axis=0)


def daily_panel(events, doc, code, issuers):
    """Build history from records before midnight and use only lagged quarterly graph inputs."""
    periods = pd.period_range(events.quarter.iloc[0], events.quarter.iloc[-1], freq="Q")
    days = pd.date_range(events.local_call_date.min(), events.local_call_date.max(), freq="D")
    marked = np.zeros((len(days), len(issuers)))
    highs = np.zeros_like(marked)
    rows = days.get_indexer(events.local_call_date)
    np.add.at(marked, (rows, events.issuer_i), events.mark.to_numpy())
    np.add.at(highs, (rows, events.issuer_i), events.high.to_numpy())
    history = {}
    for half in HALF_LIVES:
        decay = 2 ** (-1 / half)
        matrix = np.zeros_like(marked)
        for t in range(1, len(days)):
            matrix[t] = decay * (matrix[t - 1] + marked[t - 1])
        history[half] = matrix
    rm = abnormal_market()
    edge_frames, hyper_frames, exposures, validations = [], [], [], []
    last_quarter = days.to_period("Q")
    for quarter in periods[1:]:
        snapshot = events[events.quarter.ge(str(quarter - 4)) & events.quarter.lt(str(quarter))]
        if snapshot.empty:
            continue
        eligible, edge, hyper, matrices, is_tech = graph(snapshot, doc, code, quarter)
        edge_frames.append(edge)
        hyper_frames.append(hyper)
        time = np.flatnonzero(last_quarter == quarter)
        dates = days[time]
        expiry = (dates - quarter.start_time).days.to_numpy()
        shape = (len(time), len(eligible))
        base = pd.DataFrame({
            "date": np.repeat(dates, len(eligible)), "quarter": str(quarter),
            "issuer_i": np.tile(eligible, len(time)), "constant": 1.,
            "tech": np.tile(is_tech, len(time)), "trend": np.repeat((time + 1) / len(days), len(eligible)),
            "earnings_season": np.repeat(np.exp(-.5 * ((expiry - 33) / 15) ** 2), len(eligible)),
            "high": highs[np.ix_(time, eligible)].ravel()})
        base["trend"] = (base.date - pd.Timestamp("2021-01-01")).dt.days / 365.25
        base["mark"] = marked[np.ix_(time, eligible)].ravel()
        base["centrality"] = np.tile(np.asarray(matrices["text"].sum(axis=0)).ravel(), len(time))
        base["neighbor_count"] = np.tile(np.asarray(matrices["text"].getnnz(axis=1)), len(time))
        for half in HALF_LIVES:
            self_hist = history[half][np.ix_(time, eligible)]
            peer = (matrices["text"] @ self_hist.T).T
            exposures.append(base.assign(self_history=self_hist.ravel(), peer=peer.ravel(), half_life=half))
        symbols = snapshot.groupby("issuer_i", sort=True).last().symbol
        realized = rm.reindex(index=dates, columns=symbols.loc[eligible]).to_numpy()
        has_price = np.isfinite(realized)
        safe_returns = np.nan_to_num(realized, nan=0)
        medium = history[30][np.ix_(time, eligible)]
        compare = base[["date", "issuer_i", "quarter", "high"]].copy()
        compare["realized_return"] = realized.ravel()
        compare["sic_available"] = np.tile(matrices["sic"].getnnz(axis=1) > 0, len(time))
        for name, matrix in matrices.items():
            values = (matrix @ safe_returns.T).T
            mass = (matrix @ has_price.astype(float).T).T
            compare[f"{name}_return"] = np.divide(values, mass, out=np.full(shape, np.nan), where=mass > 0).ravel()
            compare[f"{name}_narrative"] = (matrix @ medium.T).T.ravel()
        validations.append(compare)
    return pd.concat(edge_frames), pd.concat(hyper_frames), pd.concat(exposures), pd.concat(validations)


def compare_networks(validation, calls):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    samples = [("return", validation, "realized_return"),
               ("narrative", validation.merge(calls[["issuer_i", "local_call_date", "event_id"]],
                left_on=["issuer_i", "date"], right_on=["issuer_i", "local_call_date"],
                validate="one_to_one"), "high")]
    rows = []
    for key, base, outcome in samples:
        for comparison in [("text", "sector", "hyper"), ("text", "sic")]:
            cols = [f"{i}_{key}" for i in comparison]
            common = base.dropna(subset=[outcome, *cols])
            if "sic" in comparison and key == "narrative":
                common = common.loc[common.sic_available]
            train, test = common[common.date.lt("2023-01-01")], common[common.date.ge("2023-01-01")]
            for model in comparison:
                x = [f"{model}_{key}"]
                row = {"outcome": outcome, "network": model, "comparison": "/".join(comparison),
                       "n_train": len(train), "n_test": len(test), "evaluation_start": test.date.min()}
                if len(train) < 25 or len(test) < 25:
                    rows.append(row | {"status": "insufficient_common_support"})
                    continue
                fit = Ridge(alpha=.001).fit(train[x], train[outcome])
                pred = fit.predict(test[x])
                rows.append(row | {"status": "estimated", "r2_oos": r2_score(test[outcome], pred),
                                   "test_correlation": np.corrcoef(test[x[0]], test[outcome])[0, 1]})
    return pd.DataFrame(rows)


def run():
    frame = pd.read_parquet(OUT / "events_audit.parquet")
    events = frame[frame["filter"].eq("kept")].sort_values(["local_call_date", "event_id"]).reset_index(drop=True)
    if events.duplicated(["issuer_id", "local_call_date"]).any():
        raise ValueError("Duplicate issuer-day in diffusion inputs")
    issuers, names = pd.factorize(events.issuer_id, sort=True)
    events["issuer_i"] = issuers
    events["idx"] = events.index
    with np.load(GPU / "embeddings_bge.npz", allow_pickle=False) as bge:
        index = pd.Index(bge["event_id"]).get_indexer(events.event_id)
        doc = bge["mgmt"][index]
    with np.load(OUT / "representations.npz", allow_pickle=False) as bge:
        index = pd.Index(bge["event_id"]).get_indexer(events.event_id)
        codes = bge["B5"][index, 0]
    atoms = pd.read_csv(OUT / "tables/narrative_atoms.csv").query("representation == 'B5'")
    events["strength"] = codes @ FORM.ai_atom_weights(atoms)
    fit = events.loc[events.local_call_date.lt(ENCODER_CUTOFF), "strength"]
    threshold = fit.quantile(.90)
    if threshold <= 0:
        threshold = fit[fit.gt(0)].median()
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("No valid training-era threshold")
    events["high"] = events.strength.gt(threshold).astype(int)
    events["mark"] = (events.strength / threshold).clip(upper=10) * events.high
    edges, hyper, daily, validation = daily_panel(events, doc, codes, names)
    edges["from_issuer"] = names.take(edges.pop("from_i")).to_numpy()
    edges["to_issuer"] = names.take(edges.pop("to_i")).to_numpy()
    hyper["issuer_id"] = names.take(hyper.pop("issuer_i")).to_numpy()
    atomic_parquet(edges, OUT / "peer_edges.parquet")
    atomic_parquet(hyper, OUT / "theme_hypergraph.parquet")
    save_table(compare_networks(validation, events), "network_comparison")
    daily["phase"] = regime(daily.date)
    report = []
    for (half, phase), block in daily[daily.date.ge(ENCODER_CUTOFF)].groupby(["half_life", "phase"]):
        beta = np.log(2) / half
        params = intensity_fit(block)
        mean_mark = block.loc[block.high.gt(0), "mark"].mean()
        last = edges[edges.quarter.eq(block.quarter.max())]
        all_issuers = pd.Index(hyper.loc[hyper.quarter.eq(block.quarter.max()), "issuer_id"])
        # Positive diagonal plus row-normalized peer kernel. The row sums bound its spectral radius.
        kernel = np.eye(len(all_issuers)) * params[4]
        np.add.at(kernel, (all_issuers.get_indexer(last.from_issuer),
                           all_issuers.get_indexer(last.to_issuer)), params[5] * last.weight.to_numpy())
        branching = np.max(np.abs(np.linalg.eigvals(kernel))) * mean_mark / np.expm1(beta)
        report.append({"phase": phase, "half_life": half, "issuer_days": len(block),
                       "events": block.high.sum(), "mu0": params[0], "tech": params[1],
                       "season": params[2], "trend": params[3], "alpha": params[4], "gamma": params[5],
                       "branching_ratio": branching, "theta": threshold,
                       "first_date": block.date.min(), "last_date": block.date.max()})
    save_table(pd.DataFrame(report), "hawkes_parameters")
    estimates, timing = [], []
    medium = daily[daily.half_life.eq(30)]
    for quarter, current in medium.groupby("quarter", sort=True):
        prior = medium[medium.quarter.lt(quarter)]
        if prior.high.sum() < 30:
            continue
        params = intensity_fit(prior)
        x = current[["constant", "tech", "earnings_season", "trend", "self_history", "peer"]].to_numpy()
        overall = x @ params
        peer_share = x[:, -1] * params[-1] / overall
        pioneer_share = (x[:, :4] @ params[:4]) / overall
        estimates.append(current[["date", "issuer_i", "self_history", "peer", "centrality", "neighbor_count"]].assign(
            hawkes_intensity=overall, peer_share=peer_share, pioneer_share=pioneer_share,
            self_share=1 - peer_share - pioneer_share))
        timing.append({"quarter": quarter, "last_fit_date": prior.date.max(),
                       "n_fit_days": len(prior), "n_marks": prior.high.sum(),
                       "gamma": params[-1], "alpha": params[-2]})
    estimates = pd.concat(estimates).rename(columns={"date": "local_call_date"})
    out = events[["event_id", "local_call_date", "issuer_i", "strength", "mark", "high"]].merge(
        estimates, on=["local_call_date", "issuer_i"], how="left", validate="one_to_one"
    ).drop(columns=["local_call_date", "issuer_i"])
    out["herding_mark"] = out.strength * out.peer_share
    out["pioneer_mark"] = out.strength * out.pioneer_share
    out["self_mark"] = out.strength * out.self_share
    atomic_parquet(out, OUT / "diffusion_features.parquet")
    save_table(pd.DataFrame(timing), "hawkes_rolling_fits")
    print(f"Diffusion: {len(edges):,} directed edges, {len(hyper):,} hypergraph memberships and "
          f"{out.peer_share.notna().sum():,} past-only decompositions", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()

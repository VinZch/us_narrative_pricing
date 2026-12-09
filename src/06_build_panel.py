"""Point-in-time FF6 and FF3 event outcomes, finance controls and treatment assembly."""

import argparse
from datetime import date
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from cpu_events import (GPU, MARKET, TECH, atomic_parquet, duplicate_rows,
                        issuer_ids, quarter_keep, regime, trading_dates)
from rebuild_common import ENCODER_CUTOFF, HORIZONS, OUT, legacy, path_column, save_table
from sec_fundamentals import CompanyFacts

FORM = legacy("04_sparse_narrative_sae")
WINDOWS = {"car_0_1": (0, 1), "car_m1_1": (-1, 1), "car_2_20": (2, 20),
           "car_2_60": (2, 60), "car_m20_m6": (-20, -6), "car_m5_m2": (-5, -2),
           "car_m20_m2": (-20, -2), "car_m20_m11": (-20, -11),
           "bhar_2_20": (2, 20), "bhar_2_60": (2, 60)}
FACTOR_COLUMNS = {"ff6": ["mktrf", "smb", "hml", "rmw", "cma", "mom"],
                  "ff3": ["mktrf", "smb", "hml"]}
RD_SECTOR_MIN_CALLS = 20
RD_SECTOR_MIN_ISSUERS = 5


class EventReturns:
    """Cached FF6/FF3 factor alignment, split-basis lookup and risk-adjusted event returns."""

    def __init__(self):
        self.factors = {
            key: pd.read_parquet(MARKET / (name + ".parquet")).set_index("date").sort_index()
            for key, name in [("ff6", "ff5_mom"), ("ff3", "ff3")]
        }
        self.sessions = self.factors["ff6"].index
        self.positions = dict(zip(self.sessions, range(len(self.sessions))))
        self.arrays = {key: (frame.reindex(self.sessions)[FACTOR_COLUMNS[key]].to_numpy(),
                             frame.rf.reindex(self.sessions).to_numpy())
                       for key, frame in self.factors.items()}
        self.yields, self.markets, self.bases = {}, {}, {}
        for symbol, group in pd.read_parquet(MARKET / "prices.parquet").groupby("symbol", sort=False):
            price = group.set_index("date").reindex(self.sessions)
            self.yields[symbol] = price.adj_close.pct_change(fill_method=None).to_numpy()
            self.markets[symbol] = price
            self.bases[symbol] = price.split_basis.dropna()

    def share_basis(self, symbol, shares_end):
        if not np.isfinite(shares_end):
            return np.nan
        stock = self.bases[symbol]
        date_value = pd.Timestamp(date.fromordinal(int(shares_end)))
        index = stock.index.searchsorted(date_value, side="right") - 1
        return stock.iat[max(index, 0)] if not stock.empty else np.nan

    def paths(self, symbol, event_date, model, longest=60):
        t = self.positions.get(event_date, -1)
        if symbol not in self.yields or t < 31 or t + longest >= len(self.sessions):
            return None
        returns = self.yields[symbol]
        factors, rf = self.arrays[model]
        est = slice(max(0, t - 250), t - 29)
        design = np.column_stack([np.ones(len(rf[est])), factors[est]])
        y = returns[est] - rf[est]
        complete = np.isfinite(y) & np.isfinite(design).all(axis=1)
        if complete.sum() < 120:
            return None
        coefficients, _, rank, _ = np.linalg.lstsq(design[complete], y[complete], rcond=None)
        if rank != design.shape[1]:
            return None
        win = slice(t - 20, t + longest + 1)
        # The fit includes an intercept to estimate beta. Expected returns omit that intercept.
        return returns[win], rf[win] + factors[win] @ coefficients[1:], coefficients, int(complete.sum())

    def event(self, symbol, event_date):
        base = self.paths(symbol, event_date, "ff6")
        if base is None:
            return {"market_status": "no_price_or_insufficient_estimation"}
        values = {}
        windows = WINDOWS | {path_column(h): (-10, h) if h < 0 else (0, h) for h in HORIZONS}
        for model, result in [("ff6", base), ("ff3", self.paths(symbol, event_date, "ff3"))]:
            if result is None:
                continue
            actual, expected, beta, count = result
            prefix = "" if model == "ff6" else "ff3_"
            values[f"{prefix}fitted_alpha_diagnostic"] = beta[0]
            values[f"{prefix}n_estimation"] = count
            for name, (a, b) in windows.items():
                if model == "ff3" and name.startswith("dyn_"):
                    continue
                sl = slice(a + 20, b + 21)
                obs, ref = actual[sl], expected[sl]
                if not (np.isfinite(obs).all() and np.isfinite(ref).all()):
                    values[prefix + name] = np.nan
                elif name.startswith("bhar"):
                    values[prefix + name] = np.prod(1 + obs) - np.prod(1 + ref)
                else:
                    values[prefix + name] = (obs - ref).sum()
        if any(not np.isfinite(values[k]) for k in ("car_0_1", "bhar_2_60", "car_m20_m2")):
            return {"market_status": "incomplete_event_window"}
        t = self.positions[event_date]
        pre = t - 2
        price = self.markets[symbol]
        start = max(0, pre - 20)
        before = price.iloc[pre]
        old = price.adj_close.iat[start]
        return values | {"market_status": "ok", "preceding_market_date": self.sessions[pre],
                         "market_price": before.close, "daily_volumes": price.volume.iloc[start + 1:pre + 1].mean(),
                         "mom_20d": before.adj_close / old - 1 if old > 0 else np.nan,
                         "vol_60d": np.nanstd(self.yields[symbol][max(0, pre - 59):pre + 1], ddof=1)}


def prepare():
    events = pd.read_parquet(GPU / "aligned_events.parquet")
    metadata = pd.read_parquet(MARKET / "issuer_metadata.parquet")
    if set(events.event_id) != set(metadata.event_id):
        raise ValueError("SEC metadata keys disagree with GPU handoff")
    events = events.drop(columns=["cik", "sector", "symbol", "event_date"]).merge(
        metadata, on="event_id", validate="one_to_one")
    events["sector"] = events.sector.replace("Information Technology", "Technology").fillna("Unknown")
    events["sic2"] = pd.to_numeric(events.sec_sic, errors="coerce").floordiv(100).astype("Int64").astype(str)
    events["issuer_id"] = issuer_ids(events)
    events = events.join(trading_dates(events))
    events["quarter"] = events.local_call_date.dt.to_period("Q").astype(str)
    events["event_week"] = events.event_date.dt.to_period("W-SUN").astype(str)
    events["regime"] = regime(events.local_call_date)
    events["is_tech"] = events.sector.isin(TECH).astype(int)
    events["filter"] = "kept"
    events.loc[events.event_id.isin(duplicate_rows(events)), "filter"] = "duplicate_issuer_date"
    events.loc[events["filter"].eq("kept") & events.prepared_words.lt(200), "filter"] = "short_prepared"
    candidates = events.loc[events["filter"].eq("kept")]
    events.loc[candidates.index[~quarter_keep(candidates)], "filter"] = "special_call"
    atomic_parquet(events, OUT / "events_audit.parquet")
    market = EventReturns()
    retained = events[events["filter"].eq("kept")].sort_values(["issuer_id", "local_call_date"]).copy()
    returns = [market.event(row.symbol, row.event_date) for row in retained.itertuples()]
    retained = retained.join(pd.DataFrame(returns, index=retained.index))
    market_counts = retained.market_status.value_counts()
    retained = retained.loc[retained.market_status.eq("ok")].copy()
    firms = lru_cache(maxsize=8)(CompanyFacts)
    records = [firms(row.cik).features(
        row.event_date, row.local_call_date, row.preceding_market_date, row.market_price,
        row.daily_volumes, lambda end: market.share_basis(row.symbol, end))
        for row in retained.itertuples()]
    retained = retained.join(pd.DataFrame(records, index=retained.index))
    for key in ("fiscal_end", "latest_current_filed", "lag_fiscal_end", "shares_end", "shares_filed"):
        retained[key] = pd.to_datetime(retained[key].map(
            lambda x: date.fromordinal(int(x)) if pd.notna(x) else pd.NaT))
    sentiment = pd.read_parquet(GPU / "sentiment_finbert.parquet", columns=["event_id", "net_sentiment"])
    retained = retained.merge(sentiment, on="event_id", validate="one_to_one")
    # A tiny recorded share count combined with extreme turnover indicates a bad
    # share denominator. Keep price outcomes, flag and suppress its derived ratios.
    retained["share_basis_suspect"] = retained.turn_20d.gt(2) & retained.log_mcap.lt(np.log(1e8))
    retained.loc[retained.share_basis_suspect, ["turn_20d", "log_mcap", "bm"]] = np.nan
    out = retained.drop(columns=["market_status", "filter"])
    atomic_parquet(out, OUT / "market_event_panel.parquet")
    manifest = json.loads((GPU / "gpu_run.json").read_text())
    funnel = [("Raw transcripts", manifest["funnel"]["raw"]), ("GPU-aligned calls", len(events))]
    remaining = len(events)
    for key in ("duplicate_issuer_date", "short_prepared", "special_call"):
        removed = events["filter"].eq(key).sum()
        remaining -= removed
        funnel.append((key, remaining))
    for key, count in market_counts.items():
        if key != "ok":
            remaining -= count
            funnel.append((key, remaining))
    if remaining != len(out):
        raise ValueError("Event funnel does not reconcile")
    save_table(pd.DataFrame(funnel, columns=["step", "remaining"]), "sample_funnel")
    print(f"Market panel: {len(out):,} events, {out.issuer_id.nunique():,} issuers", flush=True)


def prior_expanding(frame, column):
    earlier = frame.groupby("issuer_id", sort=False)[column].shift()
    return earlier.groupby(frame.issuer_id, sort=False).expanding().mean().droplevel(0).reindex(frame.index)


def prequarter_scale(frame, column):
    scaled = pd.Series(np.nan, index=frame.index)
    meta = []
    for quarter, current in frame.groupby("quarter", sort=True):
        before = frame.loc[frame.quarter.lt(quarter), column].dropna()
        if len(before) < 40 or before.std(ddof=0) <= 1e-10:
            continue
        mean, sd = before.mean(), before.std(ddof=0)
        scaled.loc[current.index] = (current[column] - mean) / sd
        meta.append({"feature": column, "quarter": quarter, "calibration_n": len(before),
                     "prior_max_quarter": frame.loc[before.index, "quarter"].max(), "mean": mean, "sd": sd})
    return scaled, meta


def prior_rd_reference(frame):
    """Use an earlier-quarter sector median of reported R&D, with a pooled fallback."""
    reference = pd.Series(np.nan, index=frame.index)
    for quarter, current in frame.groupby("quarter", sort=True):
        past = frame.loc[frame.quarter.lt(quarter)].dropna(subset=["rd_prior"])
        if past.empty:
            continue
        sectors = past.groupby("sector").agg(
            median=("rd_prior", "median"), calls=("rd_prior", "size"), issuers=("issuer_id", "nunique"))
        supported = sectors.calls.ge(RD_SECTOR_MIN_CALLS) & sectors.issuers.ge(RD_SECTOR_MIN_ISSUERS)
        medians = current.sector.map(sectors.loc[supported, "median"])
        reference.loc[current.index] = medians.fillna(past.rd_prior.median()).clip(lower=.001)
    return reference


def assemble():
    market = pd.read_parquet(OUT / "market_event_panel.parquet")
    diffusion = pd.read_parquet(OUT / "diffusion_features.parquet")
    features = pd.read_parquet(OUT / "narrative_features.parquet")
    frame = market.merge(features, on="event_id", validate="one_to_one").merge(
        diffusion, on="event_id", validate="one_to_one")
    if len(frame) != len(market):
        raise ValueError("Join lost market events")
    with np.load(OUT / "representations.npz", allow_pickle=False) as representations:
        order = pd.Index(representations["event_id"]).get_indexer(frame.event_id)
        b5 = representations["B5"][order]
        b4 = representations["B4"][order]
    atoms = pd.read_csv(OUT / "tables/narrative_atoms.csv").query("representation == 'B5'")
    ai = FORM.ai_atom_weights(atoms)
    other = (ai == 0) & atoms.top20_ai.lt(3).to_numpy()
    index = np.flatnonzero(other)
    taxonomy = {}
    for i, side in enumerate(("prepared", "qa")):
        for topic in sorted(FORM.TOPICS):
            mask = atoms.topic.eq(topic).to_numpy()
            taxonomy[f"topic_{side}_{topic}"] = b5[:, i, mask].sum(1)
        taxonomy[f"ai_{side}"] = b5[:, i] @ ai
        for atom in index:
            taxonomy[f"soft_{side}_{atom:03d}"] = b5[:, i, atom]
    a4 = pd.read_csv(OUT / "tables/narrative_atoms.csv").query("representation == 'B4'")
    taxonomy["ai_b4"] = b4[:, 0] @ FORM.ai_atom_weights(a4)
    frame = pd.concat([frame, pd.DataFrame(taxonomy, index=frame.index)], axis=1)
    frame = frame.sort_values(["issuer_id", "local_call_date", "event_id"]).reset_index(drop=True)
    frame["lag_ai"] = prior_expanding(frame, "ai_prepared")
    frame["lag_qa"] = prior_expanding(frame, "ai_qa")
    frame["raw_innovation"] = (frame.ai_prepared - frame.lag_ai + frame.ai_qa - frame.lag_qa) / 2
    frame["raw_alt_ai"] = frame.ai_b4 - prior_expanding(frame, "ai_b4")
    frame["log_chunks"] = np.log1p(frame.chunks_prepared)
    # CompanyFacts already measures R&D with a prior-filing cutoff.
    frame["rd_prior"] = frame.rd_intensity.where(
        frame.rd_missing.eq(0) & np.isfinite(frame.rd_intensity)).clip(lower=0)
    frame["rd_missing_prior"] = frame.rd_prior.isna().astype(int)
    frame["rd_prior_filled"] = frame.rd_prior.fillna(0)
    frame["rd_reference_prior"] = prior_rd_reference(frame)
    quantified = (frame.quantified_prepared + frame.quantified_response) / 2
    signed = (frame.b1_positive_response - frame.b1_negative_response) - (
        frame.b1_positive_prepared - frame.b1_negative_prepared)
    frame["qa_verification"] = (1 - np.exp(-frame.confirmed_ai_answers)) * (
        frame.ai_qa / (frame.ai_qa + frame.ai_prepared + 1e-8))
    frame["raw_substantive"] = frame.raw_innovation * quantified * frame.qa_verification
    unquantified = frame.ai_prepared * (1 - quantified)
    rd_scale = frame.rd_reference_prior
    frame["mismatch"] = unquantified * (rd_scale / (frame.rd_prior_filled + rd_scale))
    # Retain the original observed-R&D score as a sensitivity specification.
    past_rd = frame.groupby("quarter", sort=True).rd_prior.median().expanding().median().shift()
    legacy_scale = frame.quarter.map(past_rd).clip(lower=.001)
    frame["mismatch_observed_rd"] = unquantified * (legacy_scale / (frame.rd_prior + legacy_scale))
    frame["qa_gap"] = (frame.ai_prepared - frame.ai_qa).clip(lower=0) * (1 + (-signed).clip(lower=0) / 10)
    frame["peer_wash"] = frame.herding_mark
    summaries = []
    for col in ("raw_innovation", "raw_substantive", "mismatch", "mismatch_observed_rd",
                "qa_gap", "peer_wash", "raw_alt_ai"):
        frame[f"z_{col}"], rows = prequarter_scale(frame, col)
        summaries.extend(rows)
    frame["t_ai"] = frame.z_raw_innovation
    frame["t_subst"] = frame.z_raw_substantive
    frame["t_ai_b4"] = frame.z_raw_alt_ai.where(frame.local_call_date.ge("2023-01-01"))
    for suffix in ("", "_observed_rd"):
        raw = f"raw_wash{suffix}"
        frame[raw] = frame[[f"z_mismatch{suffix}", "z_qa_gap", "z_peer_wash"]].mean(axis=1, skipna=False)
        frame[f"t_wash{suffix}"], rows = prequarter_scale(frame, raw)
        summaries.extend(rows)
    # Text state is frozen from 2021. 2021 serves as calibration history, not a pricing evaluation sample.
    frame["pricing_oos"] = frame.local_call_date.ge(ENCODER_CUTOFF)
    atomic_parquet(frame, OUT / "panel.parquet")
    topic_keys = [name for name in taxonomy if name.startswith("topic_")]
    quarters = frame.loc[frame.pricing_oos].groupby("quarter")[topic_keys + ["ai_prepared", "ai_qa"]].mean().reset_index()
    save_table(quarters, "topic_quarters")
    save_table(pd.DataFrame(summaries), "treatment_scaling")
    support = frame.loc[frame.pricing_oos].assign(
        common=lambda p: p[["t_ai", "t_subst", "t_wash"]].notna().all(axis=1),
        common_observed_rd=lambda p: p[["t_ai", "t_subst", "t_wash_observed_rd"]].notna().all(axis=1))
    by_sector = support.groupby("sector").agg(
        pricing_pool=("event_id", "size"), rd_observed=("rd_prior", "count"),
        capex_observed=("capex_intensity", "count"), common=("common", "sum"),
        common_observed_rd=("common_observed_rd", "sum"))
    save_table(by_sector.reset_index(), "rd_support_by_sector")
    funnel = pd.read_csv(OUT / "tables/sample_funnel.csv")
    funnel = funnel[~funnel.step.isin(["Post-encoder pricing pool", "Complete three-treatment overlap"])]
    after = pd.DataFrame({"step": ["Post-encoder pricing pool", "Complete three-treatment overlap"],
                          "remaining": [frame.pricing_oos.sum(),
                                        frame.loc[frame.pricing_oos, ["t_ai", "t_subst", "t_wash"]].dropna().shape[0]]})
    save_table(pd.concat([funnel, after], ignore_index=True), "sample_funnel")
    print(f"Joined {len(frame):,} market calls; priced OOS {frame.pricing_oos.sum():,}; "
          f"common treatment support {support.common.sum():,}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()
    if not args.assemble_only:
        prepare()
    if not args.prepare_only:
        assemble()

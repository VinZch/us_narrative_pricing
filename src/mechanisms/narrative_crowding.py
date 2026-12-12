"""Event-time network exposures using earlier calls and the frozen BGE peer graph."""

import numpy as np
import pandas as pd


LOOKBACK_DAYS = 180


def network_exposure(events, edges, signal, threshold):
    quarter_start = pd.PeriodIndex(edges.quarter, freq="Q").start_time
    if (edges.from_issuer.eq(edges.to_issuer).any()
            or (edges.from_asof >= quarter_start).any() or (edges.to_asof >= quarter_start).any()):
        raise ValueError("BGE network must exclude self-edges and use pre-quarter calls")
    groups = edges.groupby(["quarter", "from_issuer"])
    totals = groups.weight.sum()
    if (edges.weight <= 0).any() or not np.allclose(totals.to_numpy(), 1):
        raise ValueError("BGE graph rows must have positive weights summing to one")
    targets = events[["event_id", "issuer_id", "quarter", "local_call_date"]]
    joined = targets.merge(edges[["quarter", "from_issuer", "to_issuer", "weight"]],
                           left_on=["quarter", "issuer_id"], right_on=["quarter", "from_issuer"])
    history = events[["local_call_date", "issuer_id", signal]].dropna(subset=[signal])
    history = history.rename(columns={"local_call_date": "peer_date", "issuer_id": "to_issuer"})
    joined["local_call_date"] = joined.local_call_date.astype("datetime64[ns]")
    history["peer_date"] = history.peer_date.astype("datetime64[ns]")
    pairs = pd.merge_asof(joined.sort_values("local_call_date"), history.sort_values("peer_date"),
                          left_on="local_call_date", right_on="peer_date", by="to_issuer",
                          tolerance=pd.Timedelta(days=LOOKBACK_DAYS), allow_exact_matches=False)
    if (pairs.peer_date >= pairs.local_call_date).any():
        raise ValueError("Peer exposure included a same-day or later observation")
    valid = pairs.dropna(subset=[signal]).copy()
    valid["weighted_ai"] = valid.weight * valid[signal]
    valid["weighted_high"] = valid.weight * valid[signal].gt(threshold)
    exposure = valid.groupby("event_id").agg(
        peer_weight_covered=("weight", "sum"), peer_count=("to_issuer", "size"),
        peer_asof=("peer_date", "max"), peer_ai=("weighted_ai", "sum"),
        crowding=("weighted_high", "sum"))
    for key in ("peer_ai", "crowding"):
        exposure[key] /= exposure.peer_weight_covered
    return exposure.reset_index()


def trailing_heat(events, signal):
    """Recent call averages for the industry and market. Exclude the focal issuer."""
    days = events.local_call_date.to_numpy(dtype="datetime64[D]")
    days_before = days - np.timedelta64(90, "D")
    values = events[signal].to_numpy()

    def sums(keys):
        total, count = np.zeros(len(events)), np.zeros(len(events), dtype=int)
        for index in events.groupby(keys, sort=False).indices.values() if keys else [np.arange(len(events))]:
            order = index[np.argsort(days[index], kind="stable")]
            date, value = days[order], values[order]
            left, right = date.searchsorted(days_before[index]), date.searchsorted(days[index])
            cum_sum = np.r_[0, np.cumsum(np.nan_to_num(value, nan=0.))]
            cum_count = np.r_[0, np.cumsum(np.isfinite(value))]
            total[index] = cum_sum[right] - cum_sum[left]
            count[index] = cum_count[right] - cum_count[left]
        return total, count

    def exclude(group, own):
        total, count = sums(group)
        own_total, own_count = sums(own)
        return np.divide(total - own_total, count - own_count, out=np.full(len(events), np.nan),
                         where=count > own_count)

    return pd.DataFrame({"industry_heat": exclude(["industry"], ["industry", "issuer_id"]),
                         "market_heat": exclude([], ["issuer_id"])}, index=events.index)

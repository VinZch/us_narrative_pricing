"""Frozen quarterly graph with strictly earlier peer observations and randomized controls."""

import numpy as np
import pandas as pd
from numba import njit


@njit
def swap_destinations(source, target, draws, n):
    target = target.copy()
    adjacent = np.zeros((n, n), dtype=np.bool_)
    for u, v in zip(source, target):
        adjacent[u, v] = True
    accepted = 0
    for i, j in draws:
        a, b, x, y = source[i], source[j], target[i], target[j]
        if a == b or x == y or a == y or b == x or adjacent[a, y] or adjacent[b, x]:
            continue
        adjacent[a, x] = adjacent[b, y] = False
        adjacent[a, y] = adjacent[b, x] = True
        target[i], target[j] = y, x
        accepted += 1
    return target, accepted


class PeerHistory:
    def __init__(self, events, edges):
        start = pd.PeriodIndex(edges.quarter, freq="Q").start_time
        assert edges.from_asof.lt(start).all() and edges.to_asof.lt(start).all()
        assert not edges.duplicated(["quarter", "from_issuer", "to_issuer"]).any()
        assert edges.from_issuer.ne(edges.to_issuer).all() and edges.weight.gt(0).all()
        assert np.allclose(edges.groupby(["quarter", "from_issuer"]).weight.sum(), 1)
        nodes = pd.Index(events.issuer_id.unique())
        self.days = events.local_call_date.to_numpy(dtype="datetime64[D]").astype("int64")
        self.values = np.full((len(events), len(nodes)), np.nan)
        self.dates = np.zeros(self.values.shape, dtype=np.int32)
        for issuer, data in events.dropna(subset=["keyword"]).groupby("issuer_id"):
            j = nodes.get_loc(issuer)
            days = self.days[data.index]
            last = np.searchsorted(days, self.days, side="left") - 1
            self.values[last >= 0, j] = data.keyword.to_numpy()[last[last >= 0]]
            self.dates[last >= 0, j] = days[last[last >= 0]]
        self.blocks = []
        for quarter, graph in edges.groupby("quarter"):
            block = events.loc[events.quarter.eq(quarter)]
            i, j = nodes.get_indexer(graph.from_issuer), nodes.get_indexer(graph.to_issuer)
            assert min(i.min(), j.min()) >= 0
            cut = pd.Period(quarter).start_time
            industries = events.loc[events.local_call_date.lt(cut)].drop_duplicates("issuer_id", keep="last")
            allowed = set(np.r_[i, j])
            groups = [np.array([k for k in nodes.get_indexer(g.issuer_id) if k in allowed], dtype=int)
                      for _, g in industries.groupby("industry")]
            weight = graph.weight.to_numpy()
            self.blocks.append((block.index.to_numpy(), nodes.get_indexer(block.issuer_id),
                                i, j, weight, groups))
        self.n_nodes = len(nodes)

    def exposure(self, lookback=180, method="real", seed=None):
        rng = np.random.default_rng(seed)
        result = np.full((len(self.days), 5), np.nan)
        result[:, 2:4] = 0
        changed = switched = edges = small = 0
        for rows, owners, source, target, weight, groups in self.blocks:
            if method == "industry":
                permutation = np.arange(self.n_nodes)
                for ids in groups:
                    permutation[ids] = rng.permutation(ids)
                u, v = permutation[source], permutation[target]
                small += sum(len(ids) == 1 for ids in groups)
            elif method == "degrees":
                u = source
                v, count = swap_destinations(source, target, rng.integers(
                    len(source), size=(4 * len(source), 2)), self.n_nodes)
                switched += count
                assert np.array_equal(np.bincount(target), np.bincount(v))
            else:
                u, v = source, target
            assert not np.any(u == v)
            assert len(np.unique(u * self.n_nodes + v)) == len(u)
            changed += (~np.isin(u * self.n_nodes + v, source * self.n_nodes + target)).sum()
            edges += len(u)
            order = np.argsort(u, kind="stable")
            count = np.bincount(u, minlength=self.n_nodes)
            starts = np.r_[0, count.cumsum()]
            positions = starts[owners, None] + np.arange(count.max())
            valid = positions < starts[owners + 1, None]
            index = order[np.where(valid, positions, 0)]
            dates = self.dates[rows[:, None], v[index]]
            age = self.days[rows, None] - dates
            valid &= (age > 0) & (age <= lookback) & (dates != 0)
            y = np.where(valid, self.values[rows[:, None], v[index]], 0)
            w = np.where(valid, weight[index], 0)
            total = w.sum(axis=1)
            denom = np.where(total > 0, total, np.nan)
            result[rows] = np.column_stack([(w * (y > 0)).sum(axis=1) / denom,
                                             (w * y).sum(axis=1) / denom,
                                             total, valid.sum(axis=1),
                                             np.where(total > 0, np.where(valid, dates, 0).max(axis=1), np.nan)])
        frame = pd.DataFrame(result, columns=["peer_hit", "peer_y", "peer_weight_covered", "peer_count", "peer_day"])
        frame["peer_asof"] = pd.to_datetime(frame.pop("peer_day"), unit="D")
        frame["peer_missing"] = frame.peer_asof.isna().astype(int)
        assert np.all(frame.peer_asof.dropna().to_numpy(dtype="datetime64[D]").astype("int64")
                      < self.days[frame.peer_asof.notna()])
        return frame, {"changed_share": changed / edges, "swaps": switched, "singleton_groups": small,
                       "self_loops": 0, "duplicate_edges": 0}


def trailing_heat(events, signal, lookback=90):
    """Recent call averages for the industry and market. Exclude the focal issuer."""
    days = events.local_call_date.to_numpy(dtype="datetime64[D]")
    days_before = days - np.timedelta64(lookback, "D")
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

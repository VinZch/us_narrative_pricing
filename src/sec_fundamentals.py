"""Quarterly XBRL extraction with separate current and as-of availability rules."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date
import json

import numpy as np

from cpu_events import CACHE

TAGS = {
    "eps": ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"),
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet", "SalesRevenueGoodsNet"),
    "gross": ("GrossProfit",),
    "income": ("NetIncomeLoss", "ProfitLoss"),
    "rd": ("ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
    "assets": ("Assets",),
    "liabilities": ("Liabilities",),
    "equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "shares": ("EntityCommonStockSharesOutstanding",),
}
FLOW = ("eps", "revenue", "gross", "income", "rd", "capex")
BALANCE = ("assets", "liabilities", "equity", "shares")
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F", "6-K"}


def day(value):
    return date.fromisoformat(str(value)[:10]).toordinal()


def ratio(num, denom):
    return num / denom if np.isfinite(denom) and denom != 0 else np.nan


class CompanyFacts:
    def __init__(self, cik):
        path = CACHE / "facts" / f"CIK{cik}.json"
        facts = json.loads(path.read_bytes()).get("facts", {}) if path.is_file() else {}
        self.facts = {name: self.index(facts, name) for name in TAGS}
        self.ends = sorted(set(self.facts["eps"]) | set(self.facts["revenue"]))
        self.ends = [end for end in self.ends if any(
            65 <= row[2] <= 115 or 330 <= row[2] <= 390
            for key in ("eps", "revenue") for row in self.facts[key].get(end, [])
        )]
        self.instants = {name: sorted(self.facts[name]) for name in BALANCE}

    @staticmethod
    def index(facts, name):
        namespace = facts.get("dei" if name == "shares" else "us-gaap", {})
        unit = {"shares": "shares", "eps": "USD/shares"}.get(name, "USD")
        grouped = defaultdict(list)
        for priority, tag in enumerate(TAGS[name]):
            for item in namespace.get(tag, {}).get("units", {}).get(unit, []):
                if not (item.get("end") and item.get("filed") and item.get("form") in FORMS):
                    continue
                end, filed = day(item["end"]), day(item["filed"])
                start = day(item["start"]) if item.get("start") else end
                grouped[end].append((filed, priority, end - start + 1, start, float(item["val"])))
        return {end: sorted(set(rows)) for end, rows in grouped.items()}

    def value(self, name, end, available, min_days, max_days, start=None, original=True, tag=None):
        rows = [row for row in self.facts[name].get(end, []) if row[0] <= available
                and min_days <= row[2] <= max_days and (start is None or abs(row[3] - start) <= 5)
                and (tag is None or row[1] == tag)]
        if not rows:
            return None
        if original:
            return min(rows, key=lambda row: (row[0], row[1]))
        return min(rows, key=lambda row: (-row[0], row[1]))

    def quarter(self, name, end, available):
        single = self.value(name, end, available, 65, 115)
        if single is not None:
            return single[4], single[0], "reported"
        if name == "capex":
            ytd = self.value(name, end, available, 155, 300)
            if ytd is not None:
                start = ytd[3]
                possible = [old for old in self.facts[name] if 65 <= end - old <= 115]
                for old in sorted(possible, key=lambda old: abs(end - old - 91)):
                    prior = self.value(name, old, available, 65, 235, start=start, tag=ytd[1])
                    if prior is not None:
                        return ytd[4] - prior[4], max(ytd[0], prior[0]), "ytd_minus_prior_ytd"
        annual = self.value(name, end, available, 330, 390)
        if annual is None:
            return np.nan, np.nan, "missing"
        start = annual[3]
        q3_candidates = [date for date in self.facts[name] if 245 <= date - start + 1 <= 300
                         and 65 <= end - date <= 115]
        for q3 in sorted(q3_candidates, key=lambda date: abs(end - date - 91)):
            cumulative = self.value(name, q3, available, 245, 300, start=start, tag=annual[1])
            if cumulative is not None:
                return annual[4] - cumulative[4], max(annual[0], cumulative[0]), "annual_minus_ytd"
            quarters = []
            prior_end = q3
            for _ in range(3):
                reported = self.value(name, prior_end, available, 65, 115, tag=annual[1])
                if reported is None:
                    break
                quarters.append(reported)
                prior_end = reported[3] - 1
            if len(quarters) == 3 and abs(prior_end + 1 - start) <= 5:
                filed = max(annual[0], *(row[0] for row in quarters))
                return annual[4] - sum(row[4] for row in quarters), filed, "annual_minus_quarters"
        return np.nan, np.nan, "missing"

    def balance(self, name, cutoff):
        for end in reversed(self.instants[name][:bisect_left(self.instants[name], cutoff)]):
            if cutoff - end > (370 if name == "shares" else 180):
                break
            row = self.value(name, end, cutoff - 1, 1, 1, original=False)
            if row is not None and (name != "shares" or row[4] > 0):
                return row[4], end, row[0]
        return np.nan, np.nan, np.nan

    def prior_year(self, end):
        if not np.isfinite(end):
            return np.nan
        target = end - 365
        left, right = bisect_left(self.ends, target - 20), bisect_right(self.ends, target + 20)
        return min(self.ends[left:right], key=lambda value: abs(value - target), default=np.nan)

    def features(self, event, call, predate, close, daily_volumes, share_basis):
        actual_date = day(call)
        reaction_date = day(event)
        # Use the release-date proxy only for the current surprise. First filed numbers
        # are restricted to the earliest post-call reporting window.
        hi = bisect_right(self.ends, actual_date)
        end = next((period for period in reversed(self.ends[:hi]) if actual_date - period <= 100),
                   None)
        prior_cutoff = min(actual_date, reaction_date)
        lag = day(predate)
        availability = min(lag + 1, prior_cutoff)

        def flow(name, period, cutoff):
            return self.quarter(name, period, cutoff)[0] if period is not None and np.isfinite(period) else np.nan

        def trend(name, period, current_cutoff):
            return (flow(name, period, current_cutoff), flow(name, self.prior_year(period), prior_cutoff - 1))

        current = actual_date + 120
        eps, eps_prev = trend("eps", end, current) if end is not None else (np.nan, np.nan)
        sales, old_sales = trend("revenue", end, current) if end is not None else (np.nan, np.nan)
        releases = [self.quarter(tag, end, current) for tag in FLOW[:4]] if end is not None else []
        current_filings = [row[1] for row in releases if np.isfinite(row[1])]
        candidates = [period for period in self.ends if period < prior_cutoff and prior_cutoff - period <= 230]
        lag_end = next((period for period in reversed(candidates) if
                        any(np.isfinite(flow(tag, period, prior_cutoff - 1)) for tag in ("revenue", "income", "eps"))),
                       None)
        prior_eps_changes = []
        if end is not None:
            for period in self.ends[max(0, hi - 9):max(0, hi - 1)]:
                a, b = trend("eps", period, prior_cutoff - 1)
                prior_eps_changes.append(a - b)
        std = np.std(prior_eps_changes, ddof=1) if len(prior_eps_changes) == 8 else np.nan
        shares, shares_end, shares_filed = self.balance("shares", availability)
        assets, _, _ = self.balance("assets", prior_cutoff)
        liabilities, _, _ = self.balance("liabilities", prior_cutoff)
        equity, _, _ = self.balance("equity", prior_cutoff)
        # Yahoo presents Close and Volume on a split-adjusted share basis.
        # Bring SEC shares from their observation date onto the same basis.
        shares_adjusted = shares * share_basis(shares_end)
        cap = shares_adjusted * close
        lag_cutoff = prior_cutoff - 1
        lag_revenue = flow("revenue", lag_end, lag_cutoff)
        lag_income = flow("income", lag_end, lag_cutoff)
        rd = flow("rd", lag_end, lag_cutoff)
        capex = self.quarter("capex", lag_end, lag_cutoff) if lag_end is not None else (np.nan, np.nan, "missing")
        return {
            "SUE": ratio(eps - eps_prev, std), "eps_yoy": eps - eps_prev,
            "rev_yoy": ratio(sales - old_sales, abs(old_sales)),
            "gross_margin_change": (ratio(flow("gross", end, current), sales)
                                     - ratio(flow("gross", lag_end, lag_cutoff), lag_revenue)),
            "net_margin_change": (ratio(flow("income", end, current), sales)
                                   - ratio(lag_income, lag_revenue)),
            "log_mcap": np.log(cap) if cap > 0 else np.nan,
            "turn_20d": ratio(daily_volumes, shares_adjusted),
            "bm": ratio(equity, cap), "lev": ratio(liabilities, assets),
            "roa": ratio(lag_income, assets),
            "rd_intensity": 0.0 if not np.isfinite(rd) else ratio(rd, lag_revenue),
            "rd_missing": int(not np.isfinite(rd) or not np.isfinite(lag_revenue) or lag_revenue <= 0),
            "capex_intensity": ratio(capex[0], assets), "capex_quarter_source": capex[2],
            "fiscal_end": end, "latest_current_filed": max(current_filings, default=np.nan),
            "lag_fiscal_end": lag_end, "shares_end": shares_end, "shares_filed": shares_filed,
            "eps_q4_proxy": bool(releases and releases[0][2].startswith("annual_minus")),
        }

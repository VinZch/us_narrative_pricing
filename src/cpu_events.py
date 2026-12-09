"""Shared issuer and event-date rules for the CPU handoff."""

import re
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / "data/interim"
MARKET = ROOT / "data/market"
CACHE = ROOT / "data/cache/market"
OUTPUT = ROOT / "outputs"
PREFERRED = {"GOOGL": 0, "NWSA": 0, "WBD": 0}
TECH = {"Technology", "Information Technology", "Communication Services"}


def normalize_cik(value):
    if pd.isna(value):
        return None
    match = re.fullmatch(r"(?:CIK)?0*(\d+)(?:\.0+)?", str(value).strip(), re.I)
    return str(int(match[1])).zfill(10) if match and int(match[1]) else None


def issuer_ids(events):
    return events.cik.map(normalize_cik).fillna("symbol:" + events.symbol)


def duplicate_rows(events):
    ordered = events.assign(
        issuer_id=issuer_ids(events), priority=events.symbol.map(PREFERRED).fillna(1)
    ).sort_values(["priority", "prepared_words", "event_id"], ascending=[True, False, True])
    return ordered.loc[ordered.duplicated(["issuer_id", "call_date"]), "event_id"]


def trading_dates(events):
    calendar = xcals.get_calendar("XNYS", start="2019-01-01", end="2026-12-31")
    sessions = calendar.sessions.to_numpy(dtype="datetime64[D]")
    dates = events.call_date.to_numpy(dtype="datetime64[D]")
    stamp = events.call_timestamp_source.str.extract(
        r"[T ](?P<hour>\d{2}):(?P<minute>\d{2})(?::\d{2}(?:\.\d+)?)?(?P<zone>Z|[+-]\d{2}:?\d{2})?$"
    )
    hour = pd.to_numeric(stamp.hour, errors="coerce")
    minute = pd.to_numeric(stamp.minute, errors="coerce")
    valid = hour.between(0, 23) & minute.between(0, 59)
    tagged = valid & stamp.zone.notna()
    if tagged.any():
        local = pd.to_datetime(events.loc[tagged, "call_timestamp_source"], utc=True, format="mixed")
        local = local.dt.tz_convert("America/New_York")
        dates[tagged.to_numpy()] = local.dt.tz_localize(None).to_numpy(dtype="datetime64[D]")
        hour.loc[tagged], minute.loc[tagged] = local.dt.hour, local.dt.minute
    idx = sessions.searchsorted(dates)
    on_session = sessions[idx] == dates
    close = calendar.schedule.close.dt.tz_convert("America/New_York")
    close_minute = close.dt.hour.to_numpy() * 60 + close.dt.minute.to_numpy()
    time = (60 * hour + minute).to_numpy(dtype=float, na_value=np.nan)
    after_close = valid & on_session & (time >= close_minute[idx])
    return pd.DataFrame({
        "event_date": pd.to_datetime(sessions[idx + after_close.to_numpy(dtype=int)]),
        "after_close": after_close,
        "time_suspect": ~valid | (~tagged & ((time < 7 * 60) | (time >= 18 * 60))),
        "premarket": valid & on_session & (time < 570),
        "local_call_date": pd.to_datetime(dates),
    }, index=events.index)


def quarter_keep(events):
    """For each issuer/quarter, choose the call closest to 91 days after its last retained call."""
    frame = events[["issuer_id", "call_date", "prepared_words", "event_id"]].dropna(
        subset=["issuer_id", "call_date"],
    ).sort_values(
        ["issuer_id", "call_date", "prepared_words", "event_id"],
        ascending=[True, True, False, True],
    )
    issuers = pd.factorize(frame.issuer_id)[0]
    dates = frame.call_date.to_numpy(dtype="datetime64[D]")
    quarters = dates.astype("datetime64[M]").astype(np.int64) // 3
    if not len(dates):
        return np.zeros(len(events), dtype=bool)
    days = dates.astype(np.int64)
    starts = np.r_[0, np.flatnonzero((issuers[1:] != issuers[:-1]) |
                                     (quarters[1:] != quarters[:-1])) + 1, len(days)]
    choices = starts[:-1].copy()
    for i in np.flatnonzero(np.diff(starts) > 1):
        start, stop = starts[i:i + 2]
        last = choices[i - 1]
        if i and issuers[start] == issuers[last]:
            choices[i] += np.abs(days[start:stop] - days[last] - 91).argmin()
    return events.index.isin(frame.index[choices])


def regime(date):
    return np.select([date.lt("2022-11-30"), date.lt("2025-01-01")],
                     ["Pre", "Boom"], default="2025H1")


def atomic_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.part")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)

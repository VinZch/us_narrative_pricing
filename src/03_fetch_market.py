"""Cache Yahoo prices, French daily factors and SEC filings for the event universe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
import re
import threading
import time
from zipfile import ZipFile

import pandas as pd
import requests
import yfinance as yf

from cpu_events import CACHE, GPU, MARKET, atomic_parquet, normalize_cik

FF_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
          "ftp/F-F_Research_Data_Factors_daily_CSV.zip")
SEC = "https://data.sec.gov"
TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
START, END = "2020-01-01", "2025-10-01"
SEC_BULK = {
    "facts": ("companyfacts.zip", "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"),
    "submissions": ("submissions.zip", "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"),
}
SEC_LOCK = threading.Lock()
NEXT_REQUEST = 0.0
# Fiserv kept the same security when it moved back to Nasdaq in November 2025.
PRICE_ALIASES = {"FI": "FISV"}
# These chartered banks' filings are absent from the current SEC ticker index.
HISTORICAL_CIK = {"FRC": "0001132979", "SBNY": "0001288784"}


def download(url, target, contact=None):
    global NEXT_REQUEST
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": contact or "Mozilla/5.0"}
    if contact:
        with SEC_LOCK:
            time.sleep(max(0, NEXT_REQUEST - time.monotonic()))
            NEXT_REQUEST = time.monotonic() + 0.15
    temporary = target.with_suffix(target.suffix + ".part")
    with requests.get(url, timeout=(10, 90), headers=headers, stream=True) as response:
        response.raise_for_status()
        with temporary.open("wb") as stream:
            for block in response.iter_content(1024 * 1024):
                stream.write(block)
    temporary.replace(target)


def daily_factors(url, name, columns, offline=False):
    source = CACHE / (name + ".zip")
    if offline and not source.is_file():
        raise FileNotFoundError(f"Missing offline factor archive: {source}")
    download(url, source)
    with ZipFile(source) as archive:
        rows = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    csv = "\n".join(line for line in rows if re.match(r"^\s*\d{8},", line))
    frame = pd.read_csv(BytesIO(csv.encode()), header=None,
                        names=["date", *columns])
    frame["date"] = pd.to_datetime(frame.date.astype(str), format="%Y%m%d")
    frame = frame[frame.date.ge(START) & frame.date.lt(END)].copy()
    frame[columns] = frame[columns].where(frame[columns].gt(-99)) / 100
    if frame.empty or frame[columns].isna().any().any() or not frame.date.is_unique:
        raise ValueError(f"Invalid daily archive: {name}")
    return frame.sort_values("date").reset_index(drop=True)


def factors(offline=False):
    frame = daily_factors(FF_URL, "ff3", ["mktrf", "smb", "hml", "rf"], offline)
    atomic_parquet(frame, MARKET / "ff3.parquet")
    print(f"FF3: {len(frame):,} trading days", flush=True)
    return frame


def six_factors(offline=False):
    base = FF_URL.rsplit("/", 1)[0] + "/"
    ff5 = daily_factors(base + "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
                        "ff5", ["mktrf", "smb", "hml", "rmw", "cma", "rf"], offline)
    mom = daily_factors(base + "F-F_Momentum_Factor_daily_CSV.zip",
                        "momentum", ["mom"], offline)
    ff3_path = MARKET / "ff3.parquet"
    ff3 = pd.read_parquet(ff3_path) if ff3_path.is_file() else factors(offline)
    if not set(ff5.date) == set(mom.date) == set(ff3.date):
        raise ValueError("Official FF3, FF5 and momentum dates do not match")
    frame = ff5.merge(mom, on="date", validate="one_to_one")
    atomic_parquet(frame, MARKET / "ff5_mom.parquet")
    print(f"FF5+Mom: {len(frame):,} trading days", flush=True)


def yahoo_ticker(symbol):
    return symbol.replace(".", "-")


def extract_price(frame):
    frame = frame.rename(columns={"Adj Close": "adj_close", "Close": "close",
                                  "Volume": "volume", "Stock Splits": "splits"})
    columns = ["adj_close", "close", "volume", "splits"]
    if not set(columns).issubset(frame):
        return pd.DataFrame()
    frame = frame[columns].dropna(subset=["adj_close", "close"]).copy()
    frame = frame[~frame.index.duplicated()].sort_index()
    date = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    # Yahoo Close adjusts for splits. Undo future splits for point-in-time SEC shares.
    split = frame.splits.where(frame.splits.gt(0), 1).iloc[::-1].cumprod().iloc[::-1]
    frame["raw_close"] = frame.close * split.shift(-1, fill_value=1)
    frame["split_basis"] = split.shift(-1, fill_value=1)
    frame["date"] = date
    return frame.loc[date < pd.Timestamp(END)].reset_index(drop=True)


def prices(symbols):
    symbols = sorted(set(symbols) | {"SPY"})
    directory = CACHE / "prices"
    directory.mkdir(parents=True, exist_ok=True)
    mapping = {symbol: PRICE_ALIASES.get(symbol, yahoo_ticker(symbol)) for symbol in symbols}
    pending = sorted({ticker for ticker in mapping.values()
                      if not (directory / f"{ticker}.parquet").exists()})
    for i in range(0, len(pending), 24):
        batch = pending[i:i + 24]
        tickers = batch
        try:
            downloaded = yf.download(tickers, start=START, auto_adjust=False, actions=True,
                                     threads=4, progress=False, group_by="ticker", timeout=12)
            for ticker in tickers:
                if downloaded.empty or ticker not in downloaded.columns.get_level_values(0):
                    continue
                data = extract_price(downloaded[ticker])
                if not data.empty:
                    atomic_parquet(data, directory / f"{ticker}.parquet")
        except Exception as exc:
            print(f"Yahoo batch {i // 24 + 1}: {type(exc).__name__}", flush=True)
        print(f"Yahoo progress: {min(i + 24, len(pending))}/{len(pending)}", flush=True)
    failed = sorted({ticker for ticker in mapping.values()
                     if not (directory / f"{ticker}.parquet").exists()})
    for ticker in failed:
        try:
            individual = yf.Ticker(ticker).history(start=START, auto_adjust=False,
                                                  actions=True, timeout=12, raise_errors=True)
            frame = extract_price(individual)
            if not frame.empty:
                atomic_parquet(frame, directory / f"{ticker}.parquet")
        except Exception as exc:
            print(f"Yahoo retry {ticker}: {type(exc).__name__}", flush=True)
    parts, report = [], []
    for symbol, ticker in mapping.items():
        path = directory / f"{ticker}.parquet"
        frame = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
        report.append({"symbol": symbol, "yahoo_symbol": ticker, "days": len(frame),
                       "first_date": frame.date.min() if not frame.empty else pd.NaT,
                       "last_date": frame.date.max() if not frame.empty else pd.NaT,
                       "status": "ok" if not frame.empty else "no_price"})
        if not frame.empty:
            parts.append(frame.assign(symbol=symbol))
    pd.DataFrame(report).to_csv(MARKET / "price_download_log.csv", index=False)
    if not parts:
        raise RuntimeError("Yahoo returned no usable prices")
    atomic_parquet(pd.concat(parts, ignore_index=True), MARKET / "prices.parquet")


def sic_sector(sic):
    """Broad project crosswalk from SEC SIC to the eleven Yahoo-style sectors."""
    try:
        code = int(sic)
    except (ValueError, TypeError):
        return None
    if code in {2833, 2834, 2835, 2836, 3841, 3842, 3845, 5047, 5122} or 8000 <= code <= 8099:
        return "Healthcare"
    if code in {1520, 1531, 1540} or 6500 <= code <= 6799 and code != 6719:
        return "Real Estate"
    if 6000 <= code <= 6499 or code == 6719:
        return "Financial Services"
    if 4800 <= code <= 4899 or 7810 <= code <= 7841 or code == 7311:
        return "Communication Services"
    if 4900 <= code <= 4999:
        return "Utilities"
    if 1300 <= code <= 1399 or 2900 <= code <= 2999 or code in {5171, 5172}:
        return "Energy"
    if 3570 <= code <= 3579 or 3660 <= code <= 3692 or 7370 <= code <= 7379 or code == 5045:
        return "Technology"
    if code < 1000 or 2000 <= code <= 2199 or code in {2840, 2844, 5140, 5141, 5912} or 5400 <= code <= 5499:
        return "Consumer Defensive"
    if (2200 <= code <= 2399 or 2500 <= code <= 2599 or 3710 <= code <= 3799
            or 5000 <= code <= 5999 or 7000 <= code <= 7299 or 7900 <= code <= 7999):
        return "Consumer Cyclical"
    if 1000 <= code <= 1499 or 2400 <= code <= 2499 or 2600 <= code <= 2899 or 3200 <= code <= 3399:
        return "Basic Materials"
    if 1500 <= code <= 1799 or 3000 <= code <= 4799 or 7300 <= code <= 8999:
        return "Industrials"
    return None


def sec_document(cik, kind, contact, archive):
    key = f"CIK{cik}.json"
    target = CACHE / kind / key
    if target.is_file():
        return json.loads(target.read_bytes())
    if archive is not None:
        try:
            raw = archive.read(key)
        except KeyError:
            return {}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return json.loads(raw)
    path = "api/xbrl/companyfacts" if kind == "facts" else "submissions"
    try:
        download(f"{SEC}/{path}/{key}", target, contact)
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else type(exc).__name__
        return {"_http_error": status}
    return json.loads(target.read_bytes())


def sec_metadata(events, contact, bulk):
    ticker_file = CACHE / "company_tickers.json"
    download(TICKER_URL, ticker_file, contact)
    mapping = {yahoo_ticker(item["ticker"]): normalize_cik(item["cik_str"])
               for item in json.loads(ticker_file.read_bytes()).values()}
    events = events[["event_id", "symbol", "cik", "sector"]].copy()
    events["cik"] = events.cik.map(normalize_cik)
    known = events.dropna(subset=["cik"]).groupby("symbol").cik.agg(
        lambda values: values.iloc[0] if values.nunique() == 1 else None)
    events["cik"] = (events.cik.fillna(events.symbol.map(known))
                     .fillna(events.symbol.map(yahoo_ticker).map(mapping))
                     .fillna(events.symbol.map(HISTORICAL_CIK)))
    if bulk:
        for filename, url in SEC_BULK.values():
            download(url, CACHE / filename, contact)
    unique_ciks = sorted(events.cik.dropna().unique())
    missing_sector = set(events.loc[events.sector.isna(), "cik"].dropna())
    for kind, ciks in [("submissions", sorted(missing_sector)), ("facts", unique_ciks)]:
        bulk_path = CACHE / SEC_BULK[kind][0]
        archive = ZipFile(bulk_path) if bulk_path.is_file() else None
        def one(cik):
            doc = sec_document(cik, kind, contact, archive)
            return {"cik": cik, "sic": doc.get("sic"),
                    "status": ("ok" if ("facts" if kind == "facts" else "cik") in doc
                               else str(doc.get("_http_error", "not_in_archive")))}
        try:
            with ThreadPoolExecutor(max_workers=6) as executor:
                records = []
                for index, entry in enumerate(executor.map(one, ciks), 1):
                    records.append(entry)
                    if index % 50 == 0:
                        print(f"SEC {kind}: {index}/{len(ciks)}", flush=True)
            report = pd.DataFrame(records, columns=["cik", "sic", "status"])
            report.to_csv(MARKET / f"sec_{kind}_log.csv", index=False)
        finally:
            if archive is not None:
                archive.close()
        if kind == "submissions":
            events["sec_sic"] = events.cik.map(report.set_index("cik").sic)
            events["sector"] = events.sector.fillna(events.sec_sic.map(sic_sector))
            atomic_parquet(events, MARKET / "issuer_metadata.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["prices", "ff3", "ff6", "sec"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--sec-bulk", action="store_true")
    args = parser.parse_args()
    MARKET.mkdir(parents=True, exist_ok=True)
    events = pd.read_parquet(GPU / "aligned_events.parquet")
    if args.only in (None, "ff3"):
        factors(args.offline)
    if args.only == "ff6":
        six_factors(args.offline)
    if args.only in (None, "prices"):
        prices(events.symbol.unique())
    if args.only in (None, "sec"):
        contact = os.environ.get("SEC_USER_AGENT", "").strip()
        if "@" not in contact:
            parser.error("set SEC_USER_AGENT to a name and contact email")
        sec_metadata(events, contact, args.sec_bulk)


if __name__ == "__main__":
    main()

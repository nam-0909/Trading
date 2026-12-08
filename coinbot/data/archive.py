"""Downloader for Binance's public market-data archive (data.binance.vision).

The archive holds one zip per symbol/interval/month (plus daily files for the
current month) for spot and USDⓈ-M futures. The file list comes from the S3
bucket behind the site. Nothing here needs an API key.
"""
from __future__ import annotations

import io
import logging
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILE_URL = "https://data.binance.vision/"

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
KEEP_COLS = ["ts", "open", "high", "low", "close", "volume", "quote_volume",
             "trades", "taker_buy_base", "taker_buy_quote"]

MARKET_PREFIX = {"spot": "data/spot", "um": "data/futures/um"}

_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
        s.mount("https://", adapter)
        _local.session = s
    return s


def http_get(url: str, params: dict | None = None, timeout: float = 60, retries: int = 6):
    """GET with retry/backoff. Returns None on 404."""
    for attempt in range(retries):
        try:
            r = _session().get(url, params=params, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            wait = min(60, 1.5 * 2 ** attempt)
            log.debug("retry %s in %.1fs: %s", url, wait, exc)
            time.sleep(wait)
    return None


def _list(prefix: str, delimiter: str | None) -> tuple[list[str], list[tuple[str, int]]]:
    prefixes: list[str] = []
    keys: list[tuple[str, int]] = []
    marker = ""
    while True:
        params = {"prefix": prefix, "marker": marker}
        if delimiter:
            params["delimiter"] = delimiter
        r = http_get(LIST_URL, params=params, timeout=60)
        text = r.text if r is not None else ""
        prefixes += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", text)
        for m in re.finditer(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text, re.S):
            keys.append((m.group(1), int(m.group(2))))
        if "<IsTruncated>true</IsTruncated>" not in text:
            break
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", text)
        marker = nm.group(1) if nm else (keys[-1][0] if keys else prefixes[-1])
    return prefixes, keys


def list_symbols(market: str = "spot", kind: str = "klines") -> list[str]:
    prefixes, _ = _list(f"{MARKET_PREFIX[market]}/monthly/{kind}/", "/")
    return sorted(p.rstrip("/").split("/")[-1] for p in prefixes)


def list_files(prefix: str) -> list[tuple[str, int]]:
    _, keys = _list(prefix, None)
    return [(k, s) for k, s in keys if k.endswith(".zip")]


def fetch_zip_csv(key: str) -> bytes | None:
    r = http_get(FILE_URL + key, timeout=120)
    if r is None:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        name = zf.namelist()[0]
        return zf.read(name)


def parse_klines(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLS, dtype=str)
    if len(df) and not df.iloc[0, 0].strip().isdigit():  # some files carry a header row
        df = df.iloc[1:]
    ts = df["open_time"].astype("int64").to_numpy()
    # From 2025 the spot archive switched to microsecond timestamps.
    ts = np.where(ts > 10**14, ts // 1000, ts)
    out = pd.DataFrame({"ts": ts})
    for c in ["open", "high", "low", "close", "volume", "quote_volume",
              "taker_buy_base", "taker_buy_quote"]:
        out[c] = df[c].astype("float64").to_numpy()
    out["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype("int64").to_numpy()
    return out[KEEP_COLS]


def _month_of(key: str) -> tuple[int, int] | None:
    m = re.search(r"-(\d{4})-(\d{2})\.zip$", key)
    return (int(m.group(1)), int(m.group(2))) if m else None


def fetch_klines(market: str, symbol: str, interval: str, pool: ThreadPoolExecutor,
                 include_daily: bool = True, today: date | None = None) -> pd.DataFrame | None:
    """Download the full kline history of one symbol/interval."""
    base = MARKET_PREFIX[market]
    files = [k for k, _ in list_files(f"{base}/monthly/klines/{symbol}/{interval}/")]
    files.sort()
    keys = list(files)
    today = today or datetime.now(timezone.utc).date()
    if include_daily and files:
        last = _month_of(files[-1])
        first_of_this_month = today.replace(day=1)
        prev_month = (first_of_this_month - timedelta(days=1)).replace(day=1)
        # Only active symbols (monthly file for last month exists) get daily files for this month.
        if last == (prev_month.year, prev_month.month):
            d = first_of_this_month
            while d < today:
                keys.append(f"{base}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{d:%Y-%m-%d}.zip")
                d += timedelta(days=1)
    if not keys:
        return None
    frames = []
    for raw in pool.map(fetch_zip_csv, keys):
        if raw:
            frames.append(parse_klines(raw))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return df


def fetch_funding(symbol: str, pool: ThreadPoolExecutor) -> pd.DataFrame | None:
    files = sorted(k for k, _ in list_files(f"data/futures/um/monthly/fundingRate/{symbol}/"))
    frames = []
    for raw in pool.map(fetch_zip_csv, files):
        if not raw:
            continue
        df = pd.read_csv(io.BytesIO(raw))
        df.columns = [c.strip().lower() for c in df.columns]
        tcol = next(c for c in df.columns if "time" in c)
        rcol = next(c for c in df.columns if "rate" in c)
        ts = df[tcol].astype("int64").to_numpy()
        ts = np.where(ts > 10**14, ts // 1000, ts)
        frames.append(pd.DataFrame({"ts": ts, "funding_rate": df[rcol].astype(float).to_numpy()}))
    if not frames:
        return None
    return pd.concat(frames).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(path)

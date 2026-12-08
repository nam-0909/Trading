"""Load raw bars and build higher timeframes by exact OHLCV aggregation."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
from pandas.tseries.frequencies import to_offset

from coinbot.config import DERIVED, RAW, RESAMPLE_RULE

AGG = {
    "open": "first", "high": "max", "low": "min", "close": "last",
    "volume": "sum", "quote_volume": "sum", "trades": "sum",
    "taker_buy_base": "sum", "taker_buy_quote": "sum",
}
# Which stored raw interval each timeframe is built from.
SOURCE = {"1m": "1m", "5m": "1m", "15m": "1m", "1h": "1h", "4h": "1h",
          "1d": "1h", "1w": "1h", "1M": "1h"}


def raw_path(market: str, interval: str, symbol: str) -> Path:
    return RAW / market / interval / f"{symbol}.parquet"


def available(market: str, interval: str) -> list[str]:
    d = RAW / market / interval
    return sorted(p.stem for p in d.glob("*.parquet")) if d.exists() else []


def to_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out.pop("ts"), unit="ms", utc=True)
    out.index.name = "time"
    return out


def load_raw(market: str, interval: str, symbol: str) -> pd.DataFrame:
    return to_frame(pd.read_parquet(raw_path(market, interval, symbol)))


def resample(df: pd.DataFrame, tf: str, drop_partial: bool = True) -> pd.DataFrame:
    rule = RESAMPLE_RULE[tf]
    cols = {c: a for c, a in AGG.items() if c in df.columns}
    out = df.resample(rule, closed="left", label="left").agg(cols)
    out = out.dropna(subset=["open", "close"])
    if drop_partial and len(out) and len(df) > 1:
        step = df.index[-1] - df.index[-2]
        last_bar_end = out.index[-1] + to_offset(rule)
        if df.index[-1] + step < last_bar_end:
            out = out.iloc[:-1]
    return out


def load_bars(symbol: str, tf: str, market: str = "spot", cache: bool = True) -> pd.DataFrame:
    src = SOURCE[tf]
    if tf == src:
        return load_raw(market, src, symbol)
    cpath = DERIVED / "bars" / market / tf / f"{symbol}.parquet"
    rpath = raw_path(market, src, symbol)
    if cache and cpath.exists() and cpath.stat().st_mtime >= rpath.stat().st_mtime:
        return pd.read_parquet(cpath)
    bars = resample(load_raw(market, src, symbol), tf)
    if cache:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(cpath, compression="zstd")
    return bars


@lru_cache(maxsize=4)
def load_fng() -> pd.Series:
    df = pd.read_parquet(RAW / "sentiment" / "fng.parquet")
    s = pd.Series(df["fng"].to_numpy(), index=pd.to_datetime(df["ts"], unit="ms", utc=True), name="fng")
    return s


def load_funding(symbol: str) -> pd.Series | None:
    p = RAW / "um" / "funding" / f"{symbol}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    return pd.Series(df["funding_rate"].to_numpy(),
                     index=pd.to_datetime(df["ts"], unit="ms", utc=True), name="funding_rate")

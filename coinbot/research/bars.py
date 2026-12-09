"""k-minute bars built exactly from 1-minute bars.

Bars are aligned to the Unix epoch: a k-minute bar covers minutes [g*k, (g+1)*k) counted from
1970-01-01 00:00 UTC. For k that divides a day (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 60 ...)
that is the familiar grid starting at midnight; for other k (7, 11, 13 ...) the grid simply keeps
running across midnight. The live bot uses the same rule, so research and trading see the same bars.

The bar index is the bar's open time; a bar is usable only after open + k minutes.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from coinbot.config import RAW

MIN_MS = 60_000
FIELDS = ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote", "trades")


@lru_cache(maxsize=4)
def load_1m(symbol: str, market: str = "spot") -> pd.DataFrame:
    """market: 'spot' (Binance spot), 'um' (Binance USDⓈ-M perpetual) or 'legacy' (pre-Binance)."""
    df = pd.read_parquet(RAW / market / "1m" / f"{symbol}.parquet")
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return df


def resample_minutes(m1: pd.DataFrame, k: int, base: int = 1) -> pd.DataFrame:
    """Aggregate rows of `base`-minute bars (with a 'ts' ms column; usually 1m) into k-minute bars.
    k must be a multiple of base. Drops a final unfinished bar."""
    ts = m1["ts"].to_numpy(np.int64)
    g = ts // (k * MIN_MS)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    out = {
        "open": m1["open"].to_numpy(np.float64)[starts],
        "high": np.maximum.reduceat(m1["high"].to_numpy(np.float64), starts),
        "low": np.minimum.reduceat(m1["low"].to_numpy(np.float64), starts),
        "close": m1["close"].to_numpy(np.float64)[np.r_[starts[1:] - 1, len(ts) - 1]],
    }
    for c in ("volume", "quote_volume", "taker_buy_quote", "trades"):
        out[c] = np.add.reduceat(m1[c].to_numpy(np.float64), starts)
    bar_open = g[starts] * k * MIN_MS
    df = pd.DataFrame(out, index=pd.to_datetime(bar_open, unit="ms", utc=True))
    df.index.name = "time"
    # the last group is complete only if its final minute is present
    if len(df) and ts[-1] + base * MIN_MS < bar_open[-1] + k * MIN_MS:
        df = df.iloc[:-1]
    return df


def kbars(symbol: str, k: int, market: str = "spot") -> pd.DataFrame:
    return resample_minutes(load_1m(symbol, market), k)


def available(market: str = "spot") -> list[str]:
    d = RAW / market / "1m"
    return sorted(p.stem for p in d.glob("*.parquet")) if d.exists() else []

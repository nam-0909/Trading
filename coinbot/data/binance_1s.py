"""Binance BTCUSDT 1-second closes from the public archive (data.binance.vision), on a full 1 s grid.

    python -m coinbot.data.binance_1s 2024-01 2026-12

One file per month: data/raw/binance_1s/BTCUSDT_YYYY-MM.npz with t0 (ms of the first second) and close
(float64, one per second, carried forward over seconds with no trade). Months that are not complete yet
are built from the daily files. The archive switched spot timestamps to microseconds in 2025.
"""
from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from coinbot.config import RAW

OUT = RAW / "binance_1s"
URL = "https://data.binance.vision/data/spot/{freq}/klines/BTCUSDT/1s/BTCUSDT-1s-{tag}.zip"


def _get(freq: str, tag: str) -> pd.DataFrame | None:
    for attempt in range(4):
        try:
            r = requests.get(URL.format(freq=freq, tag=tag), timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4], names=["t", "close"])
            if not str(df.t.iloc[0]).isdigit():                   # some files carry a header row
                df = df.iloc[1:].astype({"t": "int64", "close": "float64"})
            t = df.t.to_numpy(np.int64)
            df["t"] = np.where(t > 10**14, t // 1000, t)          # microseconds since 2025
            return df
        except Exception:
            if attempt == 3:
                raise
    return None


def month(m: str) -> Path | None:
    path = OUT / f"BTCUSDT_{m}.npz"
    if path.exists():
        return path
    start = pd.Timestamp(m + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    df = _get("monthly", m)
    if df is None:                                                # current month: daily files so far
        days = pd.date_range(start, min(end, pd.Timestamp.now(tz="UTC").normalize()), freq="D", inclusive="left")
        parts = [d for d in (_get("daily", str(x.date())) for x in days) if d is not None]
        if not parts:
            return None
        df = pd.concat(parts)
    t = df.t.to_numpy(np.int64)
    t0 = int(start.value // 10**6)
    n = int((t.max() - t0) // 1000) + 1
    close = np.full(n, np.nan)
    close[(t - t0) // 1000] = df.close.to_numpy(float)
    close = pd.Series(close).ffill().bfill().to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t0=t0, close=close)
    return path


def load(m0: str, m1: str) -> pd.Series:
    """Closes per second, index = ms, for months m0..m1 that exist on disk."""
    parts = []
    for m in pd.period_range(m0, m1, freq="M").astype(str):
        p = OUT / f"BTCUSDT_{m}.npz"
        if p.exists():
            z = np.load(p)
            parts.append(pd.Series(z["close"], index=int(z["t0"]) + 1000 * np.arange(len(z["close"]), dtype=np.int64)))
    return pd.concat(parts) if parts else pd.Series(dtype=float)


if __name__ == "__main__":
    months = pd.period_range(sys.argv[1], sys.argv[2], freq="M").astype(str)
    with ThreadPoolExecutor(4) as ex:
        for m, p in zip(months, ex.map(month, months)):
            print(m, p, flush=True)

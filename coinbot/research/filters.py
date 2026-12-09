"""Day-level entry filters taken from what well-known traders say they do (reports/traders.md).

A filter answers, for each UTC day D, "may a long open today?" and "may a short open today?".
Every answer for day D uses only data that existed before D 00:00 UTC: daily BTC bars up to D-1,
the Fear & Greed value published for D-1 and funding paid before D. Days a filter has no data for
(the start of a series) pass.

Names (comma-separated on the command line):
  sma50, sma100, sma200  trade with the daily trend: longs only above the N-day average, shorts only below
                         (DonAlt, Glen Goodman, Peter Brandt, many Korean traders)
  adx20, adx25           sit out chop: no new trade unless daily ADX(14) >= N (Pentoshi, 코인형제)
  noweekend              no new trade on Saturday or Sunday UTC (Scott Melker)
  fng                    against the crowd: no longs at extreme greed (>= 75), no shorts at extreme fear (<= 25)
  funding                against crowded positioning: no longs when the last day's funding is above the
                         90th percentile of the previous year, no shorts below the 10th
  cycle                  halving cycle (Rekt Capital, Bob Loukas): no shorts 0-540 days after a halving,
                         no longs 540-900 days after
  longonly               never open a short (spot accounts such as Coinone KRW)
Sizing (not a filter): vol_mult() scales each trade by (1-year median ATR%) / (yesterday's ATR%),
clipped to [0.5, 2] (fixed risk per trade: Peter Brandt, CryptoCred)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import bars as B

DAY_MS = 86_400_000
# Bitcoin halvings (UTC dates). The next (block 1,050,000) is expected around April 2028: add its real
# date here when it happens; the bot warns once the last one listed is more than 1,400 days old.
HALVINGS = ("2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20")


def days_since_last_halving(day_ms: int) -> float:
    hv = [pd.Timestamp(x, tz="UTC").value // 1_000_000 for x in HALVINGS]
    past = [h for h in hv if h <= day_ms]
    return (day_ms - max(past)) / DAY_MS if past else float("inf")
NAMES = ("sma50", "sma100", "sma200", "adx20", "adx25", "noweekend", "fng", "funding", "cycle", "longonly")


@lru_cache(maxsize=1)
def btc_daily() -> pd.DataFrame:
    """Daily BTC bars: Binance spot, with the older legacy series in front of it."""
    spot = B.kbars("BTCUSDT", 1440, "spot")
    try:
        old = B.kbars("BTCUSDT", 1440, "legacy")
        old = old[old.index < spot.index[0]]
        spot = pd.concat([old, spot])
    except FileNotFoundError:
        pass
    return spot


def _adx(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    sm = lambda x: pd.Series(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
    up = np.diff(h, prepend=np.nan)
    dn = -np.diff(l, prepend=np.nan)
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = sm(tr)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi, mdi = 100 * sm(pdm) / a, 100 * sm(mdm) / a
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    return sm(dx), a / c


def table(daily: pd.DataFrame | None = None, fng: pd.DataFrame | None = None,
          funding: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per UTC day (index = day start, ms): long_ok_<name>, short_ok_<name> and vol_mult.
    Values on row D are computed from data before D."""
    d = btc_daily() if daily is None else daily
    day = d.index.as_unit("ns").asi8 // 1_000_000
    c, h, l = (d[x].to_numpy(np.float64) for x in ("close", "high", "low"))
    adx, natr = _adx(h, l, c)
    out = pd.DataFrame(index=pd.Index(day + DAY_MS, name="day"))     # row D uses the bar of D-1
    yes = np.ones(len(day), bool)
    for n in (50, 100, 200):
        sma = pd.Series(c).rolling(n).mean().to_numpy()
        known = ~np.isnan(sma)
        out[f"long_ok_sma{n}"] = ~known | (c > sma)
        out[f"short_ok_sma{n}"] = ~known | (c < sma)
    for n in (20, 25):
        ok = np.isnan(adx) | (adx >= n)
        out[f"long_ok_adx{n}"] = ok
        out[f"short_ok_adx{n}"] = ok
    wd = pd.to_datetime(out.index, unit="ms", utc=True).weekday.to_numpy()
    out["long_ok_noweekend"] = out["short_ok_noweekend"] = wd < 5
    # fear & greed: the value for D-1 (published at D-1 00:00 UTC)
    if fng is None:
        try:
            fng = pd.read_parquet(B.RAW / "sentiment" / "fng.parquet")
        except FileNotFoundError:
            fng = pd.DataFrame({"ts": [], "fng": []})
    f = pd.Series(fng["fng"].to_numpy(np.float64), index=fng["ts"].to_numpy(np.int64) + DAY_MS)
    f = f[~f.index.duplicated()].reindex(out.index)
    out["long_ok_fng"] = ~(f >= 75).to_numpy()
    out["short_ok_fng"] = ~(f <= 25).to_numpy()
    # funding: mean of the payments in the 24 h before D, ranked against the previous 365 such days
    if funding is None:
        try:
            funding = pd.read_parquet(B.RAW / "um" / "funding" / "BTCUSDT.parquet")
        except FileNotFoundError:
            funding = pd.DataFrame({"ts": [], "funding_rate": []})
    fr = pd.Series(funding["funding_rate"].to_numpy(np.float64),
                   index=(funding["ts"].to_numpy(np.int64) // DAY_MS) * DAY_MS + DAY_MS)   # paid before D
    fd = fr.groupby(level=0).mean().reindex(out.index)
    prev = fd.shift(1)
    hi = prev.rolling(365, min_periods=90).quantile(0.9)
    lo = prev.rolling(365, min_periods=90).quantile(0.1)
    out["long_ok_funding"] = ~(fd > hi).to_numpy()
    out["short_ok_funding"] = ~(fd < lo).to_numpy()
    # halving cycle
    hv = np.array([pd.Timestamp(x, tz="UTC").value // 1_000_000 for x in HALVINGS])
    k = np.searchsorted(hv, out.index.to_numpy(), "right") - 1
    since = np.where(k >= 0, (out.index.to_numpy() - hv[np.clip(k, 0, None)]) / DAY_MS, -1)
    out["long_ok_cycle"] = ~((since >= 540) & (since < 900))
    out["short_ok_cycle"] = ~((since >= 0) & (since < 540))
    out["long_ok_longonly"], out["short_ok_longonly"] = True, False
    # volatility-scaled size
    med = pd.Series(natr).rolling(365, min_periods=60).median().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        vm = np.clip(med / natr, 0.5, 2.0)
    out["vol_mult"] = np.where(np.isfinite(vm), vm, 1.0)
    for col in out.columns:
        if col != "vol_mult":
            out[col] = out[col].astype(bool) & yes
    return out


def lookup(tab: pd.DataFrame, t_ms: np.ndarray) -> np.ndarray:
    """Row of `tab` for the UTC day each time falls in; -1 where the table has no such day."""
    days = tab.index.to_numpy(np.int64)
    d = (np.asarray(t_ms, np.int64) // DAY_MS) * DAY_MS
    i = np.searchsorted(days, d)
    ok = (i < len(days)) & (days[np.clip(i, 0, len(days) - 1)] == d)
    return np.where(ok, i, -1)


def allowed(tab: pd.DataFrame, names: list[str], t_ms: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """True where a trade opening at t_ms in `direction` (+1/-1) passes every named filter."""
    for nm in names:
        if nm not in NAMES:
            raise ValueError(f"unknown filter {nm!r}; known: {', '.join(NAMES)}")
    i = lookup(tab, t_ms)
    ok = np.ones(len(i), bool)
    has = i >= 0
    for nm in names:
        lo = tab[f"long_ok_{nm}"].to_numpy()[np.clip(i, 0, None)]
        so = tab[f"short_ok_{nm}"].to_numpy()[np.clip(i, 0, None)]
        ok &= ~has | np.where(np.asarray(direction) > 0, lo, so)
    return ok


def vol_mult(tab: pd.DataFrame, t_ms: np.ndarray) -> np.ndarray:
    i = lookup(tab, t_ms)
    return np.where(i >= 0, tab["vol_mult"].to_numpy()[np.clip(i, 0, None)], 1.0)

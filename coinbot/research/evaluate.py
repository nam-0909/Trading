"""Performance of daily P&L series, split into the three research periods.

Each rule runs on every coin with the same small slice of capital (1x notional per coin sleeve);
the daily return of a rule is the average over the coins that had data that day of the net returns
of the trades that closed that day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY0 = pd.Timestamp("2017-01-01", tz="UTC")
ND = (pd.Timestamp("2027-01-01", tz="UTC") - DAY0).days
DAY_MS = 86_400_000
DAY0_MS = DAY0.value // 1_000_000
PERIODS = {"IS": ("2017-01-01", "2024-01-01"), "VAL": ("2024-01-01", "2025-07-01"), "TEST": ("2025-07-01", "2027-01-01")}
DATES = pd.date_range(DAY0, periods=ND, freq="D")


def day_index(ms: np.ndarray) -> np.ndarray:
    return ((ms - DAY0_MS) // DAY_MS).astype(np.int64)


def period_slice(name: str) -> slice:
    a, b = PERIODS[name]
    return slice((pd.Timestamp(a, tz="UTC") - DAY0).days, (pd.Timestamp(b, tz="UTC") - DAY0).days)


def mdd(cum: np.ndarray) -> np.ndarray:
    """Max drawdown of cumulative simple-sum P&L along the last axis (as a negative number)."""
    peak = np.maximum.accumulate(np.concatenate([np.zeros(cum.shape[:-1] + (1,)), cum], axis=-1), axis=-1)[..., 1:]
    return (cum - peak).min(axis=-1)


def summarize(daily: np.ndarray, n: np.ndarray, wins: np.ndarray, raw: np.ndarray, active: np.ndarray,
              period: str, last_day: int | None = None) -> dict[str, np.ndarray]:
    """daily: (K, ND) normalized daily return; n/wins/raw: (K, ND) trade counts, winners, raw net sums.
    Returns per-candidate metric arrays for the period (only days on which some coin had data)."""
    sl = period_slice(period)
    lo, hi = sl.start, sl.stop if last_day is None else min(sl.stop, last_day + 1)
    act = active[lo:hi] > 0
    if not act.any():
        z = np.zeros(daily.shape[0])
        return {k: z for k in ("days", "trades", "per_day", "mean_bp", "win", "total", "sharpe", "pos_days",
                               "worst_day", "mdd", "pos_months", "pf_day")}
    first = lo + int(np.argmax(act))
    d = daily[:, first:hi]
    nn, ww, rr = n[:, first:hi].sum(1), wins[:, first:hi].sum(1), raw[:, first:hi].sum(1)
    days = d.shape[1]
    mu, sd = d.mean(1), d.std(1)
    traded = n[:, first:hi] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(sd > 0, mu / sd * np.sqrt(365), 0.0)
        pos_days = np.where(traded.sum(1) > 0, ((d > 0) & traded).sum(1) / traded.sum(1), np.nan)
        mean_bp = np.where(nn > 0, rr / nn * 1e4, np.nan)
        win = np.where(nn > 0, ww / nn, np.nan)
        gp, gl = np.where(d > 0, d, 0).sum(1), -np.where(d < 0, d, 0).sum(1)
        pf_day = np.where(gl > 0, gp / gl, np.inf)
    months = DATES[first:hi].to_period("M")
    starts = np.flatnonzero(np.r_[True, months[1:] != months[:-1]])
    msum = np.add.reduceat(d, starts, axis=1)
    mtr = np.add.reduceat(n[:, first:hi], starts, axis=1) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_months = np.where(mtr.sum(1) > 0, ((msum > 0) & mtr).sum(1) / mtr.sum(1), np.nan)
    return {"days": np.full(len(d), days), "trades": nn, "per_day": nn / days, "mean_bp": mean_bp, "win": win,
            "total": d.sum(1), "sharpe": sharpe, "pos_days": pos_days, "worst_day": d.min(1),
            "mdd": mdd(np.cumsum(d, axis=1)), "pos_months": pos_months, "pf_day": pf_day}


def yearly(daily: np.ndarray, active: np.ndarray, years=range(2017, 2027)) -> dict[int, np.ndarray]:
    out = {}
    for y in years:
        a = (pd.Timestamp(f"{y}-01-01", tz="UTC") - DAY0).days
        b = (pd.Timestamp(f"{y + 1}-01-01", tz="UTC") - DAY0).days
        if (active[a:b] > 0).sum() >= 60:
            out[y] = daily[:, a:b].sum(1)
    return out

"""What happened *after* each bar: the targets the patterns are judged against.

* forward_z: forward log return over h bars, in units of the bar's volatility
  (ATR/close * sqrt(h)), so coins and eras with different volatility compare.
* triple_barrier: +1 if price reaches close*exp(k*natr) before close*exp(-k*natr)
  within `horizon` bars, -1 for the reverse, 0 if neither (or both inside one
  bar, where the order is unknowable from candles).
* zigzag: swing highs/lows, i.e. the up- and down-trends seen in hindsight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


def forward_z(close: pd.Series, natr: pd.Series, h: int) -> pd.Series:
    fr = np.log(close.shift(-h) / close)
    return fr / (natr * np.sqrt(h))


@njit(cache=True)
def _triple_barrier(close, high, low, width_up, width_dn, horizon):
    n = close.shape[0]
    label = np.full(n, np.nan)
    bars = np.full(n, np.nan)
    for t in range(n):
        wu = width_up[t]
        wd = width_dn[t]
        if not (np.isfinite(wu) and np.isfinite(wd)) or t + horizon >= n:
            continue
        up = close[t] * np.exp(wu)
        dn = close[t] * np.exp(-wd)
        lab = 0.0
        k = horizon
        for j in range(t + 1, t + horizon + 1):
            hu = high[j] >= up
            hd = low[j] <= dn
            if hu and hd:
                lab = 0.0
                k = j - t
                break
            if hu:
                lab = 1.0
                k = j - t
                break
            if hd:
                lab = -1.0
                k = j - t
                break
        label[t] = lab
        bars[t] = k
    return label, bars


def triple_barrier(df: pd.DataFrame, natr: pd.Series, k_up: float = 2.0, k_dn: float = 2.0,
                   horizon: int = 24) -> tuple[pd.Series, pd.Series]:
    w = natr.to_numpy(np.float64)
    lab, bars = _triple_barrier(df.close.to_numpy(np.float64), df.high.to_numpy(np.float64),
                                df.low.to_numpy(np.float64), k_up * w, k_dn * w, horizon)
    return pd.Series(lab, index=df.index), pd.Series(bars, index=df.index)


@njit(cache=True)
def _zigzag(high, low, atr, k):
    n = high.shape[0]
    piv_idx = np.empty(n, dtype=np.int64)
    piv_typ = np.empty(n, dtype=np.int64)   # +1 swing high, -1 swing low
    conf_idx = np.empty(n, dtype=np.int64)  # bar at which the pivot became known
    m = 0
    direction = 0
    ext_i = 0
    ext_hi = high[0]
    ext_lo = low[0]
    lo_i = 0
    hi_i = 0
    for t in range(1, n):
        a = atr[t]
        if not np.isfinite(a):
            continue
        if direction == 0:
            if high[t] > ext_hi:
                ext_hi = high[t]
                hi_i = t
            if low[t] < ext_lo:
                ext_lo = low[t]
                lo_i = t
            if ext_hi - low[t] > k * a and hi_i < t:
                direction = -1
                piv_idx[m] = hi_i; piv_typ[m] = 1; conf_idx[m] = t; m += 1
                ext_i = t; ext_lo = low[t]
            elif high[t] - ext_lo > k * a and lo_i < t:
                direction = 1
                piv_idx[m] = lo_i; piv_typ[m] = -1; conf_idx[m] = t; m += 1
                ext_i = t; ext_hi = high[t]
        elif direction == 1:
            if high[t] >= ext_hi:
                ext_hi = high[t]
                ext_i = t
            elif ext_hi - low[t] > k * a:
                piv_idx[m] = ext_i; piv_typ[m] = 1; conf_idx[m] = t; m += 1
                direction = -1
                ext_i = t
                ext_lo = low[t]
        else:
            if low[t] <= ext_lo:
                ext_lo = low[t]
                ext_i = t
            elif high[t] - ext_lo > k * a:
                piv_idx[m] = ext_i; piv_typ[m] = -1; conf_idx[m] = t; m += 1
                direction = 1
                ext_i = t
                ext_hi = high[t]
    return piv_idx[:m], piv_typ[:m], conf_idx[:m]


def zigzag(df: pd.DataFrame, atr: pd.Series, k: float = 5.0) -> pd.DataFrame:
    """Swing pivots; a pivot is confirmed once price reverses k*ATR from the extreme."""
    idx, typ, conf = _zigzag(df.high.to_numpy(np.float64), df.low.to_numpy(np.float64),
                             atr.to_numpy(np.float64), k)
    price = np.where(typ == 1, df.high.to_numpy()[idx], df.low.to_numpy()[idx])
    return pd.DataFrame({"i": idx, "type": typ, "conf_i": conf, "price": price,
                         "time": df.index[idx]})


def swings(df: pd.DataFrame, piv: pd.DataFrame) -> pd.DataFrame:
    """Turn pivots into up/down legs with size, duration and how much was left after confirmation."""
    if len(piv) < 2:
        return pd.DataFrame()
    a, b = piv.iloc[:-1].reset_index(drop=True), piv.iloc[1:].reset_index(drop=True)
    close = df.close.to_numpy()
    legs = pd.DataFrame({
        "start": a.time, "end": b.time,
        "dir": np.where(a.type == -1, 1, -1),          # leg starting at a low is an up-leg
        "bars": (b.i - a.i).to_numpy(),
        "move": (b.price / a.price - 1).to_numpy(),
        "start_i": a.i.to_numpy(), "end_i": b.i.to_numpy(), "conf_i": a.conf_i.to_numpy(),
    })
    conf_px = close[legs.conf_i.clip(upper=len(close) - 1)]
    # Return still available when the swing start became knowable (trend-following capture).
    legs["move_after_conf"] = b.price.to_numpy() / conf_px - 1
    legs.loc[legs.conf_i >= legs.end_i, "move_after_conf"] = np.nan
    return legs

"""Technical indicators. Every value at row t uses only rows <= t (no look-ahead)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder((-d).clip(lower=0), n)
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0).where(up.notna())


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    pc = close.shift(1)
    return pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)


def atr(high, low, close, n: int = 14) -> pd.Series:
    return wilder(true_range(high, low, close), n)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    m = ema(close, fast) - ema(close, slow)
    s = m.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return m, s, m - s


def bollinger(close: pd.Series, n=20, k=2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    upper, lower = mid + k * sd, mid - k * sd
    pctb = (close - lower) / (upper - lower).replace(0, np.nan)
    width = (upper - lower) / mid
    return pctb, width


def adx(high, low, close, n: int = 14):
    up = high.diff()
    dn = -low.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = wilder(true_range(high, low, close), n)
    pdi = 100 * wilder(pd.Series(plus_dm, index=close.index), n) / tr
    mdi = 100 * wilder(pd.Series(minus_dm, index=close.index), n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return wilder(dx, n), pdi, mdi


def stochastic(high, low, close, n=14, d=3):
    ll = low.rolling(n).min()
    hh = high.rolling(n).max()
    k = 100 * (close - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(d).mean()


def williams_r(high, low, close, n=14):
    hh = high.rolling(n).max()
    ll = low.rolling(n).min()
    return -100 * (hh - close) / (hh - ll).replace(0, np.nan)


def cci(high, low, close, n=20):
    tp = (high + low + close) / 3
    ma = tp.rolling(n).mean()
    md = (tp - ma).abs().rolling(n).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def mfi(high, low, close, volume, n=14):
    tp = (high + low + close) / 3
    mf = tp * volume
    pos = mf.where(tp.diff() > 0, 0.0).rolling(n).sum()
    neg = mf.where(tp.diff() < 0, 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg.replace(0, np.nan))


def obv(close, volume):
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()


@njit(cache=True)
def _streak(sign: np.ndarray) -> np.ndarray:
    out = np.zeros(sign.shape[0])
    run = 0.0
    for i in range(sign.shape[0]):
        s = sign[i]
        if s > 0:
            run = run + 1 if run > 0 else 1
        elif s < 0:
            run = run - 1 if run < 0 else -1
        else:
            run = 0
        out[i] = run
    return out


def streak(close: pd.Series) -> pd.Series:
    """Consecutive up (+n) / down (-n) closes."""
    return pd.Series(_streak(np.sign(close.diff().fillna(0).to_numpy())), index=close.index)


@njit(cache=True)
def _divergence(low, high, osc, lookback, gap):
    """+1 bullish (lower low in price, higher low in oscillator), -1 bearish."""
    n = low.shape[0]
    out = np.zeros(n)
    for t in range(lookback, n):
        # bullish: price at t is below the lowest low of [t-lookback, t-gap] ...
        j_lo = -1
        v_lo = np.inf
        j_hi = -1
        v_hi = -np.inf
        for j in range(t - lookback, t - gap + 1):
            if low[j] < v_lo:
                v_lo = low[j]
                j_lo = j
            if high[j] > v_hi:
                v_hi = high[j]
                j_hi = j
        if j_lo >= 0 and low[t] < v_lo and osc[t] > osc[j_lo] and osc[t] < 40:
            out[t] = 1.0
        elif j_hi >= 0 and high[t] > v_hi and osc[t] < osc[j_hi] and osc[t] > 60:
            out[t] = -1.0
    return out


def divergence(low, high, osc, lookback=30, gap=5) -> pd.Series:
    o = osc.fillna(50).to_numpy(dtype=np.float64)
    return pd.Series(_divergence(low.to_numpy(np.float64), high.to_numpy(np.float64), o, lookback, gap),
                     index=low.index)

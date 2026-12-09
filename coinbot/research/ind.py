"""Indicators on one coin's bars, computed once and cached (every value at bar t uses bars <= t)."""
from __future__ import annotations

import numba as nb
import numpy as np
import pandas as pd


@nb.njit(cache=True)
def _streak(c):
    out = np.zeros(len(c))
    for i in range(1, len(c)):
        if c[i] > c[i - 1]:
            out[i] = out[i - 1] + 1 if out[i - 1] > 0 else 1
        elif c[i] < c[i - 1]:
            out[i] = out[i - 1] - 1 if out[i - 1] < 0 else -1
    return out


class Ctx:
    """Bars of one coin on one timeframe plus a memo of indicators."""

    def __init__(self, bars: pd.DataFrame, step_ms: int, btc: pd.DataFrame | None = None):
        self.bars = bars
        self.t = bars.index.as_unit("ns").asi8 // 1_000_000        # bar open, ms
        self.step = step_ms
        self.o, self.h, self.l, self.c = (bars[x].to_numpy(np.float64) for x in ("open", "high", "low", "close"))
        self.qv = bars["quote_volume"].to_numpy(np.float64)
        self.taker = bars["taker_buy_quote"].to_numpy(np.float64)
        self.n = len(bars)
        self._m: dict = {}
        self.btc = None
        if btc is not None:
            b = btc.reindex(bars.index)
            self.btc = b

    def _s(self, x):
        return pd.Series(x, copy=False)

    def memo(self, key, fn):
        if key not in self._m:
            self._m[key] = fn()
        return self._m[key]

    # ---- moving averages / volatility ----
    def ema(self, n):
        return self.memo(("ema", n), lambda: self._s(self.c).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy())

    def sma(self, n):
        return self.memo(("sma", n), lambda: self._s(self.c).rolling(n).mean().to_numpy())

    def std(self, n):
        return self.memo(("std", n), lambda: self._s(self.c).rolling(n).std(ddof=0).to_numpy())

    def atr(self, n=14):
        def f():
            pc = np.r_[np.nan, self.c[:-1]]
            tr = np.nanmax(np.vstack([self.h - self.l, np.abs(self.h - pc), np.abs(self.l - pc)]), axis=0)
            return self._s(tr).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
        return self.memo(("atr", n), f)

    def natr(self, n=14):
        return self.memo(("natr", n), lambda: self.atr(n) / self.c)

    # ---- oscillators ----
    def rsi(self, n):
        def f():
            d = np.diff(self.c, prepend=np.nan)
            up = self._s(np.where(d > 0, d, 0.0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
            dn = self._s(np.where(d < 0, -d, 0.0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                r = 100 - 100 / (1 + up / dn)
            r[(dn == 0) & (up > 0)] = 100.0
            return r
        return self.memo(("rsi", n), f)

    def bb(self, n, k):
        def f():
            m, s = self.sma(n), self.std(n)
            return m - k * s, m, m + k * s
        return self.memo(("bb", n, k), f)

    def pctb(self, n=20, k=2.0):
        def f():
            lo, _, up = self.bb(n, k)
            with np.errstate(divide="ignore", invalid="ignore"):
                return (self.c - lo) / (up - lo)
        return self.memo(("pctb", n, k), f)

    def bbw_rank(self, n=20, look=120):
        def f():
            lo, m, up = self.bb(n, 2.0)
            w = (up - lo) / m
            return self._s(w).rolling(look, min_periods=look // 2).rank(pct=True).to_numpy()
        return self.memo(("bbw_rank", n, look), f)

    def zscore(self, n):
        def f():
            with np.errstate(divide="ignore", invalid="ignore"):
                return (self.c - self.sma(n)) / self.std(n)
        return self.memo(("z", n), f)

    def stoch(self, n=14, d=3):
        def f():
            hh = self._s(self.h).rolling(n).max().to_numpy()
            ll = self._s(self.l).rolling(n).min().to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                k = 100 * (self.c - ll) / (hh - ll)
            return k, self._s(k).rolling(d).mean().to_numpy()
        return self.memo(("stoch", n, d), f)

    def macd(self, f=12, s=26, sig=9):
        def g():
            m = self._s(self.c).ewm(span=f, adjust=False).mean() - self._s(self.c).ewm(span=s, adjust=False).mean()
            sg = m.ewm(span=sig, adjust=False).mean()
            m, sg = m.to_numpy().copy(), sg.to_numpy().copy()
            m[: s + sig] = np.nan
            return m, sg, m - sg
        return self.memo(("macd", f, s, sig), g)

    def adx(self, n=14):
        def f():
            up = np.diff(self.h, prepend=np.nan)
            dn = -np.diff(self.l, prepend=np.nan)
            pdm = np.where((up > dn) & (up > 0), up, 0.0)
            mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
            a = self.atr(n)
            sm = lambda x: self._s(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                pdi, mdi = 100 * sm(pdm) / a, 100 * sm(mdm) / a
                dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
            return sm(dx), pdi, mdi
        return self.memo(("adx", n), f)

    # ---- price structure ----
    def hh_prev(self, n):   # highest high of the n bars BEFORE this one
        return self.memo(("hhp", n), lambda: self._s(self.h).rolling(n).max().shift(1).to_numpy())

    def ll_prev(self, n):
        return self.memo(("llp", n), lambda: self._s(self.l).rolling(n).min().shift(1).to_numpy())

    def ret(self, n):
        return self.memo(("ret", n), lambda: np.log(self.c) - np.log(np.r_[np.full(n, np.nan), self.c[:-n]]))

    def zret(self, n):  # return over n bars in units of typical n-bar move
        return self.memo(("zret", n), lambda: self.ret(n) / (self.natr() * np.sqrt(n)))

    def streak(self):
        return self.memo("streak", lambda: _streak(self.c))

    def vol_z(self, n=50):
        def f():
            lv = self._s(np.log1p(self.qv))
            with np.errstate(divide="ignore", invalid="ignore"):
                return ((lv - lv.rolling(n).mean()) / lv.rolling(n).std()).to_numpy()
        return self.memo(("volz", n), f)

    def taker_ratio(self, n=1):
        def f():
            r = np.where(self.qv > 0, self.taker / np.maximum(self.qv, 1e-12), 0.5)
            return r if n == 1 else self._s(r).rolling(n).mean().to_numpy()
        return self.memo(("taker", n), f)

    def range_pos(self, n):
        def f():
            hh = self._s(self.h).rolling(n).max().to_numpy()
            ll = self._s(self.l).rolling(n).min().to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                return (self.c - ll) / (hh - ll)
        return self.memo(("rpos", n), f)

    # ---- BTC context (same bar times) ----
    def btc_zret(self, n=1):
        def f():
            if self.btc is None:
                return np.full(self.n, np.nan)
            c = self.btc["close"].to_numpy(np.float64)
            h, l = self.btc["high"].to_numpy(np.float64), self.btc["low"].to_numpy(np.float64)
            pc = np.r_[np.nan, c[:-1]]
            tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
            natr = self._s(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy() / c
            r = np.log(c) - np.log(np.r_[np.full(n, np.nan), c[:-n]])
            return r / (natr * np.sqrt(n))
        return self.memo(("btczret", n), f)

    def btc_trend(self, n=200):
        def f():
            if self.btc is None:
                return np.full(self.n, np.nan)
            c = self.btc["close"].to_numpy(np.float64)
            e = self._s(c).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()
            return np.sign(c - e)
        return self.memo(("btctrend", n), f)

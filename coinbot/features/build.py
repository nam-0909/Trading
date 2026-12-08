"""Feature tables: one row per bar, all values known at that bar's close.

Higher-timeframe context (e.g. the daily trend for an hourly bar) is joined on
bar *close* times, so an hourly row only sees daily bars that had already
closed. Bitcoin context, the Fear & Greed index and perpetual funding are
joined the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from coinbot.config import RESAMPLE_RULE
from coinbot.data.store import load_bars, load_fng, load_funding
from coinbot.features import indicators as ta
from coinbot.features.candles import candle_patterns

TF_PREFIX = {"1m": "m1_", "5m": "m5_", "15m": "m15_", "1h": "h1_", "4h": "h4_",
             "1d": "d1_", "1w": "w1_", "1M": "mo1_"}
TF_DELTA = {"1m": pd.Timedelta(minutes=1), "5m": pd.Timedelta(minutes=5),
            "15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1),
            "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1),
            "1w": pd.Timedelta(days=7)}

CONTEXT_COLS = ["rsi14", "macd_hist_n", "bb_pctb", "adx", "di_diff", "dist_ema20", "dist_ema50",
                "slope_ema20", "ema_stack", "ret_1", "ret_3", "zret_3", "range_pos_24", "natr",
                "vol_z20", "taker_ratio_ma6", "streak", "stoch_k"]
BTC_COLS = ["ret_1", "ret_6", "ret_24", "rsi14", "dist_ema50", "natr", "ema_stack", "zret_24"]


def bar_close_times(index: pd.DatetimeIndex, tf: str) -> pd.DatetimeIndex:
    if tf == "1M":
        return index + to_offset("MS")
    return index + TF_DELTA[tf]


def bar_features(df: pd.DataFrame, with_patterns: bool = True) -> pd.DataFrame:
    o, h, l, c = df.open, df.high, df.low, df.close
    qv = df.quote_volume
    f: dict = {}   # columns gathered in a dict and framed once: inserting one by one is slow
    a = ta.atr(h, l, c, 14)
    natr = a / c
    f["natr"] = natr
    f["rsi14"] = ta.rsi(c, 14)
    f["rsi6"] = ta.rsi(c, 6)
    m, s, hist = ta.macd(c)
    f["macd_n"] = m / a
    f["macd_hist_n"] = hist / a
    f["macd_cross"] = np.sign(hist).diff().fillna(0) / 2
    pctb, width = ta.bollinger(c)
    f["bb_pctb"] = pctb
    f["bb_width"] = width
    f["bb_width_rank"] = width.rolling(120, min_periods=60).rank(pct=True)
    adx, pdi, mdi = ta.adx(h, l, c)
    f["adx"] = adx
    f["di_diff"] = pdi - mdi
    k, d = ta.stochastic(h, l, c)
    f["stoch_k"] = k
    f["stoch_kd"] = k - d
    f["willr"] = ta.williams_r(h, l, c)
    f["cci"] = ta.cci(h, l, c)
    f["mfi"] = ta.mfi(h, l, c, df.volume)
    logc = np.log(c)
    r1 = logc.diff()
    for n in (1, 3, 6, 12, 24, 72):
        rn = logc - logc.shift(n)
        f[f"ret_{n}"] = rn
        f[f"zret_{n}"] = rn / (natr * np.sqrt(n))
    emas = {}
    for n in (20, 50, 200):
        e = ta.ema(c, n)
        emas[n] = e
        f[f"dist_ema{n}"] = (c / e - 1) / natr
        f[f"slope_ema{n}"] = (e / e.shift(5) - 1) / natr
    f["ema_stack"] = np.sign(emas[20] - emas[50]) + np.sign(emas[50] - emas[200])
    for n in (24, 168):
        hh = h.rolling(n, min_periods=n // 2).max()
        ll = l.rolling(n, min_periods=n // 2).min()
        f[f"range_pos_{n}"] = (c - ll) / (hh - ll).replace(0, np.nan)
        f[f"dd_{n}"] = (c / hh - 1) / natr
        f[f"ru_{n}"] = (c / ll - 1) / natr
    rv = r1.rolling(24, min_periods=12).std()
    f["rv_24"] = rv
    f["rv_ratio"] = rv / r1.rolling(168, min_periods=84).std()
    logv = np.log1p(qv)
    f["vol_z20"] = (logv - logv.rolling(20).mean()) / logv.rolling(20).std().replace(0, np.nan)
    f["vol_ratio_50"] = qv / qv.rolling(50).mean().replace(0, np.nan)
    taker = (df.taker_buy_quote / qv.replace(0, np.nan)).clip(0, 1)
    f["taker_ratio"] = taker
    f["taker_ratio_ma6"] = taker.rolling(6).mean()
    f["taker_ratio_z"] = (taker - taker.rolling(100, min_periods=50).mean()) / \
        taker.rolling(100, min_periods=50).std().replace(0, np.nan)
    tr = np.log1p(df.trades.astype(float))
    f["trades_z"] = (tr - tr.rolling(50).mean()) / tr.rolling(50).std().replace(0, np.nan)
    ob = ta.obv(c, df.volume)
    f["obv_slope"] = (ob - ob.shift(20)) / df.volume.rolling(20).sum().replace(0, np.nan)
    f["streak"] = ta.streak(c)
    rng = (h - l).replace(0, np.nan)
    f["body_n"] = (c - o) / a
    f["upper_wick"] = (h - np.maximum(o, c)) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    f["clv"] = ((c - l) - (h - c)) / rng
    f["div_rsi"] = ta.divergence(l, h, f["rsi14"])
    f = pd.DataFrame(f, index=df.index)
    if with_patterns:
        f = f.join(candle_patterns(df, emas[50], emas[200]))
    f = f.replace([np.inf, -np.inf], np.nan)
    return f


CHUNK = 400_000
OVERLAP = 3_000
WARMUP = {"1m": 300, "5m": 300, "15m": 300, "1h": 200, "4h": 200, "1d": 200, "1w": 30, "1M": 15}


def bar_features_chunked(bars: pd.DataFrame, with_patterns: bool = True) -> pd.DataFrame:
    """bar_features in overlapping chunks so multi-million-row 1m histories fit in memory."""
    n = len(bars)
    if n <= CHUNK + OVERLAP:
        return bar_features(bars, with_patterns)
    out = []
    for s in range(0, n, CHUNK):
        lo = max(0, s - OVERLAP)
        part = bar_features(bars.iloc[lo:s + CHUNK], with_patterns).iloc[s - lo:]
        out.append(part.astype({c: "float32" for c in part.columns if part[c].dtype == "float64"}))
    return pd.concat(out)


_BTC_CACHE: dict = {}


def btc_context(tf: str, market: str = "spot") -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    key = (tf, market)
    if key not in _BTC_CACHE:
        from coinbot.config import DERIVED
        from coinbot.data.store import SOURCE, raw_path
        path = DERIVED / "ctx" / f"btc_{market}_{tf}.parquet"
        src = raw_path(market, SOURCE[tf], "BTCUSDT")
        if path.exists() and path.stat().st_mtime >= src.stat().st_mtime:
            bf = pd.read_parquet(path)
        else:
            bb = load_bars("BTCUSDT", tf, market)
            bf = bar_features_chunked(bb, with_patterns=False)[BTC_COLS].astype("float32")
            path.parent.mkdir(parents=True, exist_ok=True)
            bf.to_parquet(path)
        _BTC_CACHE[key] = (bf, bar_close_times(bf.index, tf))
    return _BTC_CACHE[key]


def _asof_join(base_close: pd.DatetimeIndex, ctx: pd.DataFrame, ctx_close: pd.DatetimeIndex,
               prefix: str) -> pd.DataFrame:
    left = pd.DataFrame({"_t": base_close.as_unit("ns")})
    right = ctx.copy()
    right.columns = [prefix + c for c in right.columns]
    right["_t"] = ctx_close.as_unit("ns")
    right = right.sort_values("_t")
    merged = pd.merge_asof(left, right, on="_t", direction="backward")
    merged.index = base_close
    return merged.drop(columns="_t")


def gap_mask(index: pd.DatetimeIndex, tf: str, warmup: int = 200) -> np.ndarray:
    """False for the first `warmup` bars and for `warmup` bars after any data gap > 1 day."""
    n = len(index)
    ok = np.ones(n, dtype=bool)
    ok[:warmup] = False
    if n < 2:
        return ok
    step = TF_DELTA.get(tf, pd.Timedelta(days=30))
    gaps = np.where(np.diff(index.as_unit("ns").asi8) > max(2 * step, pd.Timedelta(days=1)).value)[0] + 1
    for g in gaps:
        ok[g:g + warmup] = False
    return ok


class DiskSource:
    """Feature inputs from the downloaded archive. The live bot passes its own source
    with the same four methods, so training and trading share one feature code path."""

    def __init__(self, market: str = "spot"):
        self.market = market

    def bars(self, symbol: str, tf: str) -> pd.DataFrame:
        return load_bars(symbol, tf, self.market)

    def btc(self, tf: str) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
        return btc_context(tf, self.market)

    def fng(self) -> pd.Series | None:
        try:
            return load_fng()
        except FileNotFoundError:
            return None

    def funding(self, symbol: str) -> pd.Series | None:
        return load_funding(symbol)


def btc_features(bars: pd.DataFrame, tf: str) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    bf = bar_features_chunked(bars, with_patterns=False)[BTC_COLS].astype("float32")
    return bf, bar_close_times(bf.index, tf)


def build_feature_table(symbol: str, tf: str, ctx_tfs: tuple[str, ...] = (), market: str = "spot",
                        btc: bool = True, sentiment: bool = True,
                        bars: pd.DataFrame | None = None, source=None) -> pd.DataFrame:
    src = source or DiskSource(market)
    bars = src.bars(symbol, tf) if bars is None else bars
    f = bar_features_chunked(bars)
    close_t = bar_close_times(bars.index, tf)
    parts = [f]
    for ctx in ctx_tfs:
        cb = src.bars(symbol, ctx)
        cf = bar_features(cb, with_patterns=False)[CONTEXT_COLS]
        j = _asof_join(close_t, cf, bar_close_times(cb.index, ctx), TF_PREFIX[ctx])
        j.index = bars.index
        parts.append(j)
    if btc and symbol != "BTCUSDT":
        try:
            bf, bclose = src.btc(tf)
            j = _asof_join(close_t, bf, bclose, "btc_")
            j.index = bars.index
            parts.append(j)
        except FileNotFoundError:
            pass
    elif btc:
        parts.append(f[BTC_COLS].add_prefix("btc_"))
    if sentiment:
        fng = src.fng()
        if fng is not None:
            fdf = pd.DataFrame({"fng": fng, "fng_chg7": fng.diff(7)})
            # The daily value stamped at 00:00 is treated as known only one day later.
            j = _asof_join(close_t, fdf, fng.index + pd.Timedelta(days=1), "")
            j.index = bars.index
            parts.append(j)
        fr = src.funding(symbol)
        if fr is not None and len(fr):
            fdf = pd.DataFrame({"funding": fr, "funding_ma3": fr.rolling(3).mean()})
            j = _asof_join(close_t, fdf, fr.index, "")
            j.index = bars.index
            parts.append(j)
    out = pd.concat(parts, axis=1)
    if tf in ("1m", "5m", "15m", "1h", "4h"):
        out["hour"] = bars.index.hour
        out["dow"] = bars.index.dayofweek
    elif tf == "1d":
        out["dow"] = bars.index.dayofweek
    out["valid"] = gap_mask(bars.index, tf, warmup=WARMUP[tf])
    out = out.astype({c: "float32" for c in out.columns if out[c].dtype == "float64"})
    for col in ("open", "high", "low", "close", "quote_volume"):
        out[col] = bars[col]
    return out

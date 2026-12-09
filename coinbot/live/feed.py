"""Closed k-minute bars for the rule bot, built the same way as in research.

A k-minute bar covers [g*k, (g+1)*k) minutes since 1970-01-01 UTC (see research/bars.py). The feed
downloads the coarsest Binance interval that tiles k exactly (1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h,
8h, 12h or 1d; Binance aligns these to 00:00 UTC, which is on the epoch grid) and resamples. 1m
bars of every symbol are always kept: the bot checks stops on them every minute.

Signals use Binance SPOT prices, like the research data; orders go to USDⓈ-M futures.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np
import pandas as pd

from coinbot.research import bars as B

log = logging.getLogger("feed")
MIN_MS = B.MIN_MS
BASES = (1440, 720, 480, 360, 240, 120, 60, 30, 15, 5, 3, 1)
INTERVAL = {1: "1m", 3: "3m", 5: "5m", 15: "15m", 30: "30m", 60: "1h", 120: "2h", 240: "4h", 360: "6h",
            480: "8h", 720: "12h", 1440: "1d"}
COLS = ("ts", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote", "trades")

# fetch(symbol, interval, start_ms, end_ms, limit) -> DataFrame with COLS, oldest first
Fetch = Callable[[str, str, int | None, int | None, int], pd.DataFrame]


def base_for(k: int) -> int:
    return next(b for b in BASES if k % b == 0)


def binance_fetch(client) -> Fetch:
    """Spot klines through coinbot.exchange.binance_futures.BinanceFutures (no key needed)."""
    def fetch(symbol, interval, start_ms, end_ms, limit):
        path = "/api/v3/klines"
        rows = client._request("GET", path, {"symbol": symbol, "interval": interval, "limit": limit,
                                             "startTime": start_ms, "endTime": end_ms},
                               base="https://api.binance.com")
        if not rows:
            return pd.DataFrame(columns=COLS)
        a = np.array(rows, dtype=object)
        return pd.DataFrame({"ts": a[:, 0].astype(np.int64), "open": a[:, 1].astype(float),
                             "high": a[:, 2].astype(float), "low": a[:, 3].astype(float),
                             "close": a[:, 4].astype(float), "volume": a[:, 5].astype(float),
                             "quote_volume": a[:, 7].astype(float), "trades": a[:, 8].astype(np.int64),
                             "taker_buy_quote": a[:, 10].astype(float)})
    return fetch


CO_INTERVALS = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "1d")   # UTC-aligned on Coinone
CO_MIN = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "6h": 360, "1d": 1440}


class CoinoneFetch:
    """Coinone KRW chart through the same fetch interface, for running without Binance (e.g. where
    Binance is blocked). 'BTCUSDT' means KRW-BTC and prices are KRW. Coinone serves 500 bars a call,
    newest first, ending at `timestamp`; bars already fetched are cached per interval, so the bot's
    minute updates cost one call. The bar still forming is returned too; the feed drops it.

    Coinone's 1m chart has a flat bar at the last price for a minute without trades, but its coarser
    charts leave such periods out. Gaps are filled the same way (flat at the previous close, no volume),
    so every interval equals the 1m bars resampled, as in the research."""

    def __init__(self, client=None, page: int = 500, keep: int = 400_000, pause: float = 0.05):
        if client is None:
            from coinbot.exchange.coinone import Coinone
            client = Coinone()
        self.c, self.page, self.keep, self.pause = client, page, keep, pause
        self.cache: dict[tuple[str, str], pd.DataFrame] = {}

    def _pages(self, target: str, interval: str, end_ms: int, stop_ms: int | None, max_rows: int) -> list:
        """Pages backwards from end_ms until a bar at or before stop_ms (or max_rows bars) is seen."""
        out, cur, n = [], end_ms, 0
        while True:
            if self.pause:
                time.sleep(self.pause)
            df = self.c.chart(target, interval, size=self.page, timestamp=cur)
            if len(df) == 0:
                break
            ts = df.index.as_unit("ns").asi8 // 1_000_000
            out.append(pd.DataFrame({"ts": ts, "open": df["open"].to_numpy(), "high": df["high"].to_numpy(),
                                     "low": df["low"].to_numpy(), "close": df["close"].to_numpy(),
                                     "volume": df["volume"].to_numpy(), "quote_volume": df["quote_volume"].to_numpy(),
                                     "taker_buy_quote": 0.0, "trades": 0}))
            n += len(df)
            oldest = int(ts.min())
            if (stop_ms is not None and oldest <= stop_ms) or (stop_ms is None and n >= max_rows) or oldest >= cur:
                break
            cur = oldest - 1
        return out

    @staticmethod
    def _fill(df: pd.DataFrame, step: int) -> pd.DataFrame:
        ts = df["ts"].to_numpy(np.int64)
        if len(ts) < 2 or (np.diff(ts) == step).all():
            return df
        grid = np.arange(ts[0], ts[-1] + 1, step, dtype=np.int64)
        out = df.set_index("ts").reindex(grid)
        gap = out["close"].isna().to_numpy()
        prev = out["close"].ffill()
        for c in ("open", "high", "low", "close"):
            out.loc[gap, c] = prev[gap]
        for c in ("volume", "quote_volume", "taker_buy_quote", "trades"):
            out.loc[gap, c] = 0
        out.index.name = "ts"
        return out.reset_index()

    def __call__(self, symbol, interval, start_ms, end_ms, limit):
        if interval not in CO_INTERVALS:
            raise ValueError(f"Coinone has no {interval} bars")
        target = symbol[:-4] if symbol.endswith("USDT") else symbol
        end = int(end_ms) if end_ms is not None else int(time.time() * 1000)
        key = (target, interval)
        have = self.cache.get(key)
        new = []
        if have is None or len(have) == 0:
            new += self._pages(target, interval, end, start_ms, limit)
        else:
            if end > int(have["ts"].iloc[-1]):                     # newer bars (and the forming one again)
                new += self._pages(target, interval, end, int(have["ts"].iloc[-1]), limit)
            if start_ms is not None and start_ms < int(have["ts"].iloc[0]):
                new += self._pages(target, interval, int(have["ts"].iloc[0]) - 1, start_ms, limit)
        if new:                                                    # newer pages last: they win duplicates
            df = pd.concat(([have] if have is not None else []) + new, ignore_index=True)
            df = df.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
            self.cache[key] = self._fill(df, CO_MIN[interval] * MIN_MS).iloc[-self.keep:].reset_index(drop=True)
        df = self.cache.get(key)
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=COLS)
        ts = df["ts"].to_numpy(np.int64)
        lo = int(np.searchsorted(ts, start_ms, "left")) if start_ms is not None else 0
        hi = int(np.searchsorted(ts, end, "right"))
        if start_ms is not None:
            hi = min(hi, lo + limit)
        else:
            lo = max(lo, hi - limit)
        return df.iloc[lo:hi].reset_index(drop=True)


RECENT_1M = B.RAW / "spot" / "1m_recent"      # short 1m files for coins without the full 1m archive


class ReplayFetch:
    """Serve history from the local archive (for replays and tests). keep[b] = earliest open
    time (ms) worth keeping for base interval b; older rows are dropped so many coins of 1m history
    do not have to sit in memory. Hourly and longer bars come from the 1h archive of every spot coin
    (identical to 1m resampled); 1m bars from the 1m archive, else from RECENT_1M, else none."""

    def __init__(self, market: str = "spot"):
        self.market = market
        self.keep: dict[int, int] = {}
        self.cache: dict = {}

    def _frame(self, symbol: str, b: int) -> pd.DataFrame:
        if b >= 60 and B._path(symbol, "spot1h").exists():
            r = B.kbars(symbol, b, "spot1h")
        elif B._path(symbol, self.market).exists():
            m1 = B.load_1m(symbol, self.market)
            r = m1.set_index(pd.to_datetime(m1["ts"], unit="ms", utc=True)) if b == 1 else B.resample_minutes(m1, b)
            B.load_1m.cache_clear()
        elif b == 1 and (RECENT_1M / f"{symbol}.parquet").exists():
            m1 = pd.read_parquet(RECENT_1M / f"{symbol}.parquet")
            r = m1.set_index(pd.to_datetime(m1["ts"], unit="ms", utc=True))
        else:
            return pd.DataFrame(columns=list(COLS))
        df = r.reset_index(drop=True)
        if "ts" not in df:
            df.insert(0, "ts", r.index.as_unit("ns").asi8 // 1_000_000)
        return df

    def __call__(self, symbol, interval, start_ms, end_ms, limit):
        b = next(k for k, v in INTERVAL.items() if v == interval)
        key = (symbol, b)
        if key not in self.cache:
            df = self._frame(symbol, b)
            df = df[df["ts"] >= self.keep.get(b, 0)]
            self.cache[key] = df[list(COLS)].reset_index(drop=True).copy()
        df = self.cache[key]
        ts = df["ts"].to_numpy()
        lo = 0 if start_ms is None else int(np.searchsorted(ts, start_ms, "left"))
        hi = len(ts) if end_ms is None else int(np.searchsorted(ts, end_ms, "right"))
        if start_ms is None:
            lo = max(0, hi - limit)
        return df.iloc[lo:min(hi, lo + limit)].reset_index(drop=True)


def replay_fetch(market: str = "spot") -> ReplayFetch:
    return ReplayFetch(market)


def download_recent_1m(symbols: list[str], start_ms: int, end_ms: int, workers: int = 8) -> list[str]:
    """Daily 1m files from data.binance.vision for coins without the full 1m archive (replays only)."""
    from concurrent.futures import ThreadPoolExecutor

    from coinbot.data import archive as A
    RECENT_1M.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(pd.Timestamp(start_ms, unit="ms").normalize(), pd.Timestamp(end_ms, unit="ms"), freq="D")
    got = []
    with ThreadPoolExecutor(workers) as pool:
        for sym in symbols:
            if B._path(sym, "spot").exists():
                continue
            keys = [f"data/spot/daily/klines/{sym}/1m/{sym}-1m-{d:%Y-%m-%d}.zip" for d in days]
            frames = [A.parse_klines(raw) for raw in pool.map(A.fetch_zip_csv, keys) if raw]
            if not frames:
                log.warning("%s: no 1m files for the replay window", sym)
                continue
            df = pd.concat(frames, ignore_index=True).drop_duplicates("ts").sort_values("ts")
            df.reset_index(drop=True).to_parquet(RECENT_1M / f"{sym}.parquet")
            got.append(sym)
    return got


class Feed:
    def __init__(self, fetch: Fetch, symbols: list[str], tfs: list[int], history: int = 1500,
                 pause: float = 0.0):
        self.fetch = fetch
        self.symbols = list(symbols)
        self.tfs = sorted(set(tfs))
        self.history = history
        self.pause = pause                       # seconds between requests (rate limit)
        self.bases = sorted({base_for(k) for k in self.tfs} | {1})
        self.need = {b: max([history * k // b for k in self.tfs if base_for(k) == b] + [10]) for b in self.bases}
        self.store: dict[tuple[str, int], pd.DataFrame] = {}

    def _get(self, symbol: str, b: int, start_ms: int | None, end_ms: int, limit: int = 1000) -> pd.DataFrame:
        if self.pause:
            time.sleep(self.pause)
        return self.fetch(symbol, INTERVAL[b], start_ms, end_ms, limit)

    def set_symbols(self, symbols: list[str], now_ms: int) -> None:
        """Follow a changing coin list: download history for new coins, forget dropped ones."""
        symbols = list(dict.fromkeys(symbols))
        if symbols == self.symbols:
            return
        new = [s for s in symbols if s not in self.symbols]
        for s in self.symbols:
            if s not in symbols:
                for b in self.bases:
                    self.store.pop((s, b), None)
        self.symbols = symbols
        if new:
            self.warmup(now_ms, new)

    def warmup(self, now_ms: int, symbols: list[str] | None = None) -> None:
        """Download history for every symbol and base interval (closed bars before now)."""
        for b in self.bases:
            for s in (symbols if symbols is not None else self.symbols):
                n = self.need[b]
                start = (now_ms // (b * MIN_MS)) * b * MIN_MS - n * b * MIN_MS
                parts, cur = [], start
                while True:
                    df = self._get(s, b, cur, now_ms - 1)
                    if len(df) == 0:
                        break
                    parts.append(df)
                    cur = int(df["ts"].iloc[-1]) + b * MIN_MS
                    if len(df) < 1000 or cur >= now_ms:
                        break
                df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
                self.store[(s, b)] = self._closed(df, b, now_ms)
            log.debug("warm-up %s bars: %d symbols", INTERVAL[b], len(symbols or self.symbols))

    @staticmethod
    def _closed(df: pd.DataFrame, b: int, now_ms: int) -> pd.DataFrame:
        if len(df) == 0:
            return df
        df = df.drop_duplicates("ts", keep="last").sort_values("ts")
        return df[df["ts"] + b * MIN_MS <= now_ms].reset_index(drop=True)

    def update(self, now_ms: int) -> None:
        """Append base bars that closed since the last call."""
        for b in self.bases:
            if now_ms % (b * MIN_MS) != 0 and b != 1:
                continue
            for s in self.symbols:
                old = self.store.get((s, b))
                last = int(old["ts"].iloc[-1]) if old is not None and len(old) else None
                start = last + b * MIN_MS if last is not None else now_ms - self.need[b] * b * MIN_MS
                if start + b * MIN_MS > now_ms:
                    continue
                new = self._get(s, b, start, now_ms - 1)
                new = self._closed(new, b, now_ms)
                if len(new) == 0:
                    continue
                df = new if old is None or len(old) == 0 else pd.concat([old, new], ignore_index=True)
                keep = self.need[b] + 50
                self.store[(s, b)] = df.iloc[-keep:].reset_index(drop=True)

    def bars(self, symbol: str, k: int) -> pd.DataFrame:
        """Closed k-minute bars (index = bar open time, UTC), same columns as research."""
        b = base_for(k)
        df = self.store.get((symbol, b))
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=list(COLS[1:]))
        if k == b:
            out = df.set_index(pd.to_datetime(df["ts"], unit="ms", utc=True)).drop(columns="ts")
            out.index.name = "time"
            return out.astype(float)
        out = B.resample_minutes(df, k, base=b)
        # the window may start inside a k-bar: drop that partial first bar
        if len(out) and int(df["ts"].iloc[0]) > out.index[0].value // 1_000_000:
            out = out.iloc[1:]
        return out

    def last_minute(self, symbol: str) -> tuple[int, float, float, float, float] | None:
        df = self.store.get((symbol, 1))
        if df is None or len(df) == 0:
            return None
        r = df.iloc[-1]
        return int(r["ts"]), float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])

    def minutes(self, symbol: str, since_ms: int) -> np.ndarray:
        """1m bars with open time >= since_ms as rows (ts, open, high, low, close)."""
        df = self.store.get((symbol, 1))
        if df is None or len(df) == 0:
            return np.zeros((0, 5))
        df = df[df["ts"] >= since_ms]
        return df[["ts", "open", "high", "low", "close"]].to_numpy(np.float64)

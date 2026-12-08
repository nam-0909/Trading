"""Feature inputs for live trading (exchange APIs) and for replay tests (archive).

Both drop bars that have not closed yet, so the model only ever sees finished
candles, exactly as in training.
"""
from __future__ import annotations

import logging

import pandas as pd
import requests

from coinbot.config import DATA
from coinbot.data.store import available, load_bars, load_fng, load_funding
from coinbot.data.universe import filter_usdt_symbols
from coinbot.features.build import bar_close_times, btc_features

log = logging.getLogger(__name__)


def closed_only(df: pd.DataFrame, tf: str, now: pd.Timestamp) -> pd.DataFrame:
    return df[bar_close_times(df.index, tf) <= now]


class LiveSource:
    """provider: 'binance_spot' (same market the model was trained on; needs api.binance.com),
    'binance_futures' (klines of the futures client's network), or 'coinone' (KRW spot)."""

    def __init__(self, provider: str = "binance_spot", futures=None, coinone=None, limit: int = 1000):
        self.provider = provider
        self.futures = futures
        self.coinone = coinone
        self.limit = limit
        self.now = pd.Timestamp.now(tz="UTC")
        self._cache: dict = {}

    def refresh(self, now: pd.Timestamp | None = None) -> None:
        self.now = now or pd.Timestamp.now(tz="UTC")
        self._cache.clear()

    def bars(self, symbol: str, tf: str) -> pd.DataFrame:
        key = ("bars", symbol, tf)
        if key not in self._cache:
            if self.provider == "coinone":
                if tf not in ("1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1mon"):
                    raise ValueError(f"coinone has no {tf} candles")
                df = self.coinone.chart(symbol.removesuffix("USDT"), interval=tf, size=500)
                df["trades"] = 0
                df["taker_buy_base"] = df["volume"] / 2
                df["taker_buy_quote"] = df["quote_volume"] / 2
            else:
                df = self.futures.klines(symbol, tf, limit=self.limit, spot=self.provider == "binance_spot")
            self._cache[key] = closed_only(df, tf, self.now)
        return self._cache[key]

    def prefetch(self, symbols: list[str], tfs: tuple[str, ...], workers: int = 8) -> None:
        """Download candles for many coins in parallel (the bot scores up to ~80 coins per bar)."""
        from concurrent.futures import ThreadPoolExecutor

        def get(job):
            try:
                self.bars(*job)
            except Exception as exc:
                log.warning("candles %s %s unavailable: %s", job[0], job[1], exc)

        jobs = [(s, tf) for s in dict.fromkeys(["BTCUSDT", *symbols]) for tf in tfs
                if ("bars", s, tf) not in self._cache]
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(get, jobs))

    def btc(self, tf: str):
        key = ("btc", tf)
        if key not in self._cache:
            self._cache[key] = btc_features(self.bars("BTCUSDT", tf), tf)
        return self._cache[key]

    def fng(self) -> pd.Series | None:
        if "fng" not in self._cache:
            try:
                r = requests.get("https://api.alternative.me/fng/", params={"limit": 60}, timeout=15)
                rows = r.json()["data"]
                s = pd.Series([int(x["value"]) for x in rows],
                              index=pd.to_datetime([int(x["timestamp"]) for x in rows], unit="s", utc=True))
                self._cache["fng"] = s.sort_index()
            except Exception as exc:
                log.warning("fear&greed unavailable: %s", exc)
                self._cache["fng"] = None
        return self._cache["fng"]

    def funding(self, symbol: str) -> pd.Series | None:
        key = ("funding", symbol)
        if key not in self._cache:
            try:
                s = self.futures.funding_history(symbol, 100) if self.futures else None
            except Exception as exc:
                log.warning("funding %s unavailable: %s", symbol, exc)
                s = None
            self._cache[key] = s[s.index <= self.now] if s is not None and len(s) else None
        return self._cache[key]

    def last_price(self, symbol: str, tf: str) -> float:
        return float(self.bars(symbol, tf).close.iloc[-1])

    def candidates(self, n: int) -> list[str]:
        """The n most traded USDT coins over the last 24h that also have a perpetual contract."""
        if self.provider == "coinone":
            raise ValueError("symbols='auto' is for Binance; list coins explicitly for Coinone")
        vol = self.futures.tickers_24h(spot=self.provider == "binance_spot")
        perps = self.futures.perpetuals()
        syms = [s for s in filter_usdt_symbols(list(vol)) if s in perps]
        return sorted(syms, key=lambda s: -vol[s])[:n]

    def ticker(self, symbol: str) -> float:
        """Current traded price (not the last closed candle)."""
        if self.provider == "coinone":
            return self.coinone.ticker(symbol.removesuffix("USDT"))["last"]
        if self.provider == "binance_futures":
            return self.futures.mark_price(symbol)
        r = self.futures._request("GET", "/api/v3/ticker/price", {"symbol": symbol},
                                  base="https://api.binance.com")
        return float(r["price"])


class ReplaySource:
    """Archive data cut at a moving 'now', with the same history length the live API returns."""

    def __init__(self, limit: int = 1000, market: str = "spot"):
        self.limit = limit
        self.market = market
        self.now = pd.Timestamp.now(tz="UTC")
        self._full: dict = {}
        self._cache: dict = {}

    def refresh(self, now: pd.Timestamp | None = None) -> None:
        self.now = now
        self._cache.clear()

    def _full_bars(self, symbol, tf):
        if (symbol, tf) not in self._full:
            self._full[(symbol, tf)] = load_bars(symbol, tf, self.market)
        return self._full[(symbol, tf)]

    def bars(self, symbol: str, tf: str) -> pd.DataFrame:
        key = ("bars", symbol, tf)
        if key not in self._cache:
            df = self._full_bars(symbol, tf)
            df = closed_only(df, tf, self.now)
            self._cache[key] = df.iloc[-self.limit:]
        return self._cache[key]

    def btc(self, tf: str):
        key = ("btc", tf)
        if key not in self._cache:
            self._cache[key] = btc_features(self.bars("BTCUSDT", tf), tf)
        return self._cache[key]

    def fng(self) -> pd.Series | None:
        s = load_fng()
        return s[s.index + pd.Timedelta(days=1) <= self.now].iloc[-60:]

    def candidates(self, n: int) -> list[str]:
        """Point-in-time: the n coins with the most traded value over the 30 days before 'now'."""
        if not hasattr(self, "_daily"):
            rank = DATA / "liquidity_rank.csv"
            if rank.exists():
                r = pd.read_csv(rank)
                syms = r[~r.stable.astype(bool)].symbol.tolist()
            else:
                syms = available("spot", "1h")
            self._daily = {}
            for s in filter_usdt_symbols(syms):
                try:
                    self._daily[s] = load_bars(s, "1d", self.market).quote_volume
                except FileNotFoundError:
                    continue
        lo = self.now - pd.Timedelta(days=31)
        adv = {s: q[(q.index >= lo) & (q.index < self.now - pd.Timedelta(days=1))].sum()
               for s, q in self._daily.items()}
        return [s for s, v in sorted(adv.items(), key=lambda kv: -kv[1]) if v > 0][:n]

    def funding(self, symbol: str) -> pd.Series | None:
        s = load_funding(symbol)
        return None if s is None else s[s.index <= self.now].iloc[-100:]

    def bar_range(self, symbol: str, tf: str) -> tuple[float, float, float]:
        """(high, low, close) of the latest closed bar: used to check stops in replays."""
        b = self.bars(symbol, tf).iloc[-1]
        return float(b.high), float(b.low), float(b.close)

"""Which coins the rule bot may open positions on today: the research universe, rebuilt live.

Research (coinbot/research/universe.py): each UTC day, the top N coins by average daily traded value
(spot, USDT) over the 30 days before that day, from every Binance spot coin, without stablecoins,
wrapped coins, leveraged tokens and stock tokens. Live, the coin must also trade as a USDⓈ-M
perpetual (the bot trades futures); that is the only difference.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from coinbot.research.universe import NOT_COINS, TOKENIZED_STOCKS_FROM

log = logging.getLogger("universe")
DAY_MS = 86_400_000
SPOT = "https://api.binance.com"


class BinanceUniverse:
    def __init__(self, client, top_n: int = 25, min_adv: float = 0.0, min_age_days: int = 0,
                 prefilter: int = 100, pause: float = 0.05):
        self.c = client
        self.top_n, self.min_adv, self.min_age_days = top_n, min_adv, min_age_days
        self.prefilter = prefilter          # rank 30-day value only for the coins busiest over the last 24h
        self.pause = pause

    def _daily(self, symbol: str, params: dict) -> list:
        if self.pause:
            time.sleep(self.pause)
        return self.c._request("GET", "/api/v3/klines", {"symbol": symbol, "interval": "1d", **params}, base=SPOT)

    def __call__(self, day_ms: int) -> list[str]:
        info = self.c.exchange_info()["symbols"]
        perps = {s["symbol"] for s in info if s.get("contractType") == "PERPETUAL"
                 and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"}
        vol = self.c.tickers_24h(spot=True)
        cands = sorted((s for s in vol if s.endswith("USDT") and s in perps and s not in NOT_COINS),
                       key=lambda s: vol[s], reverse=True)[:self.prefilter]
        adv = {}
        for s in cands:
            rows = self._daily(s, {"endTime": day_ms - 1, "limit": 30})     # the 30 days before today
            if len(rows) < 10:
                continue
            if s.endswith("BUSDT") or self.min_age_days:
                first = self._daily(s, {"startTime": 0, "limit": 1})
                listed = int(first[0][0]) if first else day_ms
                if s.endswith("BUSDT") and pd.Timestamp(listed, unit="ms", tz="UTC") >= TOKENIZED_STOCKS_FROM:
                    continue                                                # a stock token, not a coin
                if day_ms < listed + self.min_age_days * DAY_MS:
                    continue
            adv[s] = float(np.mean([float(r[7]) for r in rows]))
        ranked = sorted((s for s, v in adv.items() if v >= self.min_adv), key=lambda s: adv[s], reverse=True)
        out = ranked[:self.top_n] if self.top_n else ranked
        log.info("universe for %s: %s", pd.Timestamp(day_ms, unit="ms").date(), ", ".join(out))
        return out


class FrameUniverse:
    """Replays and tests: membership computed by coinbot.research.universe.membership."""

    def __init__(self, member: pd.DataFrame):
        self.member = member
        self.days = member.index.to_numpy(np.int64)

    def __call__(self, day_ms: int) -> list[str]:
        i = int(np.searchsorted(self.days, day_ms, "right")) - 1
        if i < 0:
            return []
        row = self.member.iloc[i]
        return sorted(row[row].index)

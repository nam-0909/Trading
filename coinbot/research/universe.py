"""Which coins could have been traded on each day, using only what was known before that day.

The 25 coins with 1-minute history were picked by today's trading volume, so they include coins that
are big now because they rose (PEPE, SUI, TAO, ENA ...). Testing on them flatters any long-biased rule.
This module rebuilds the universe day by day from all ~700 Binance spot coins, delisted ones included:
each day, the N coins with the largest traded value over the previous 30 days.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pandas as pd

from coinbot.research import bars as B

DAY_MS = 86_400_000

# not coins in the sense of the study: stablecoins, wrapped or staked copies of BTC/ETH/SOL, leveraged tokens
NOT_COINS = {"FRAXUSDT", "RWUSDUSDT", "USDEBUSDT", "WBTCUSDT", "WBETHUSDT", "BETHUSDT", "BNSOLUSDT",
             "BULLUSDT", "BEARUSDT"}


TOKENIZED_STOCKS_FROM = pd.Timestamp("2026-06-01", tz="UTC")


def not_a_coin(sym: str, first: pd.Timestamp) -> bool:
    """Stablecoins and the like, and the tokenized US stocks/ETFs Binance listed from June 2026 (NVDAB, SPYB ...)."""
    return sym in NOT_COINS or (sym.endswith("BUSDT") and first >= TOKENIZED_STOCKS_FROM)


def daily_adv(sym: str, market: str = "spot1h") -> pd.Series:
    """Average daily traded value (USDT) over the 30 days BEFORE each day (point in time)."""
    h = B.kbars(sym, 60, market)
    qv = h["quote_volume"].resample("1D").sum()
    return qv.rolling(30, min_periods=10).mean().shift(1)


def _adv(args):
    sym, market = args
    try:
        a = daily_adv(sym, market)
    except Exception:                                  # noqa: BLE001 - a coin without usable data is skipped
        return sym, None
    return sym, a


def membership(syms: list[str], market: str = "spot1h", top_n: int = 25, min_adv: float = 0.0,
               min_age_days: int = 0, workers: int = 4) -> pd.DataFrame:
    """Boolean frame, one row per UTC day (index in ms) and one column per coin: tradable that day."""
    syms = [s for s in syms if s not in NOT_COINS]
    with mp.get_context("fork").Pool(workers) as pool:
        got = dict(pool.imap_unordered(_adv, [(s, market) for s in syms], chunksize=8))
    cols = {s: a for s, a in got.items() if a is not None and len(a) and not not_a_coin(s, a.index[0])}
    A = pd.DataFrame(cols).sort_index()
    A.index = A.index.as_unit("ns").asi8 // 1_000_000
    first = np.array([cols[s].index[0].value // 1_000_000 for s in A.columns], np.int64)
    days = A.index.to_numpy(np.int64)
    ok = (A >= min_adv) & (days[:, None] >= first[None, :] + min_age_days * DAY_MS)
    if top_n:
        ok &= A.where(ok).rank(axis=1, ascending=False, method="first") <= top_n
    return ok


def ever_members(ok: pd.DataFrame) -> list[str]:
    return [s for s in ok.columns if ok[s].any()]

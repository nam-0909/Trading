"""Which symbols count as tradable coins (no stablecoins, fiat, leveraged tokens)."""
from __future__ import annotations

import pandas as pd

STABLE_OR_FIAT = {
    "USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "USDS", "USDSB", "UST",
    "EUR", "GBP", "AUD", "AEUR", "EURI", "BRL", "TRY", "RUB", "NGN", "UAH", "ZAR",
    "BKRW", "IDRT", "BIDR", "BVND", "PAXG", "XUSD", "USD1", "RLUSD", "USDE", "BFUSD",
    "SUSD", "USDJ", "U", "XAUT",
}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")


def base_asset(symbol: str, quote: str = "USDT") -> str:
    return symbol[: -len(quote)] if symbol.endswith(quote) else symbol


def filter_usdt_symbols(symbols: list[str]) -> list[str]:
    usdt = [s for s in symbols if s.endswith("USDT") and len(s) > 4]
    bases = {base_asset(s) for s in usdt}
    keep = []
    for s in usdt:
        b = base_asset(s)
        if b in STABLE_OR_FIAT:
            continue
        lev = False
        for suf in LEVERAGED_SUFFIXES:
            if b.endswith(suf) and b[: -len(suf)] in bases and len(b) > len(suf) + 1:
                lev = True
        if lev:
            continue
        keep.append(s)
    return keep


def looks_like_stablecoin(daily_close: pd.Series) -> bool:
    """Data-driven check: price pinned near 1.0 for almost all of its history."""
    c = daily_close.dropna()
    if len(c) < 30:
        return False
    return bool(((c > 0.97) & (c < 1.03)).mean() > 0.9)

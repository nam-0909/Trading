"""Price history from before Binance existed (it opened in July 2017).

    python -m coinbot.data.legacy            -> data/raw/legacy/1m/<SYMBOL>.parquet

* Bitstamp BTC/USD 1-minute bars from September 2011
* Bitfinex 1-minute bars: BTC (2013-04), LTC (2013-05), ETH (2016-03), ZEC (2016-10), DASH, XRP (2017-05)

Each series stops where the coin's Binance USDT history starts, so legacy + Binance never overlap.
These exchanges publish no taker-side volume: taker columns are filled with half the volume
(a neutral 0.5 ratio) and the trade count with 0, so those features carry no information here.
Prices are in USD rather than USDT; for pattern statistics that difference does not matter.
"""
from __future__ import annotations

import argparse
import logging
import time

import pandas as pd
import requests

from coinbot.config import RAW
from coinbot.data import archive

log = logging.getLogger("legacy")

BITFINEX = "https://api-pub.bitfinex.com/v2/candles/trade:1m:{pair}/hist"
BITSTAMP = "https://www.bitstamp.net/api/v2/ohlc/{pair}/"

# symbol name we store -> (source, pair on that exchange)
SOURCES = {
    "BTCUSDT": ("bitstamp", "btcusd"),
    "LTCUSDT": ("bitfinex", "tLTCUSD"),
    "ETHUSDT": ("bitfinex", "tETHUSD"),
    "ZECUSDT": ("bitfinex", "tZECUSD"),
    "DASHUSDT": ("bitfinex", "tDSHUSD"),
    "XRPUSDT": ("bitfinex", "tXRPUSD"),
}
COLS = ["ts", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote"]


def _get(url: str, params: dict, session: requests.Session, tries: int = 6):
    for i in range(tries):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(30 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            log.warning("%s %s: %s (retry %d)", url, params, exc, i + 1)
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"giving up on {url} {params}")


def binance_start(symbol: str) -> int:
    """First Binance 1m (or else 1h) bar of the symbol, in ms; 'now' if Binance never listed it."""
    for interval in ("1m", "1h"):
        p = RAW / "spot" / interval / f"{symbol}.parquet"
        if p.exists():
            return int(pd.read_parquet(p, columns=["ts"]).ts.iloc[0])
    return int(time.time() * 1000)


def fetch_bitfinex(pair: str, start_ms: int, end_ms: int, s: requests.Session) -> pd.DataFrame:
    rows, t = [], start_ms
    while t < end_ms:
        batch = _get(BITFINEX.format(pair=pair), {"start": t, "end": end_ms, "limit": 10000, "sort": 1}, s)
        if not batch:
            break
        rows.extend(batch)
        t = int(batch[-1][0]) + 60_000
        if len(rows) % 100_000 < 10_000:
            log.info("  %s %s rows, at %s", pair, len(rows), pd.to_datetime(t, unit="ms"))
        time.sleep(2.2)  # public candle endpoint allows about 30 requests a minute
    df = pd.DataFrame(rows, columns=["ts", "open", "close", "high", "low", "volume"])  # Bitfinex order
    return df


def fetch_bitstamp(pair: str, start_ms: int, end_ms: int, s: requests.Session) -> pd.DataFrame:
    rows, t = [], start_ms // 1000
    while t * 1000 < end_ms:
        js = _get(BITSTAMP.format(pair=pair), {"step": 60, "limit": 1000, "start": t}, s)
        batch = js.get("data", {}).get("ohlc", [])
        if not batch:
            t += 60_000
            continue
        rows.extend(batch)
        t = int(batch[-1]["timestamp"]) + 60
        if len(rows) % 200_000 < 1000:
            log.info("  %s %s rows, at %s", pair, len(rows), pd.to_datetime(t, unit="s"))
        time.sleep(0.12)
    df = pd.DataFrame(rows)
    df["ts"] = df.pop("timestamp").astype("int64") * 1000
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    # Bitstamp fills quiet minutes with zero-volume bars at the last price: drop them so a quiet
    # minute looks the same as on Binance (no bar) instead of a flat candle.
    return df[df.volume > 0][["ts", "open", "high", "low", "close", "volume"]]


def to_binance_layout(df: pd.DataFrame, end_ms: int) -> pd.DataFrame:
    df = df[df.ts < end_ms].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype("float64")
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)   # guard against bad prints
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["quote_volume"] = df.volume * df.close
    df["trades"] = 0
    df["taker_buy_base"] = df.volume / 2
    df["taker_buy_quote"] = df.quote_volume / 2
    return df[COLS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=list(SOURCES))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = requests.Session()
    out = RAW / "legacy" / "1m"
    for sym in args.symbols:
        src, pair = SOURCES[sym]
        end = binance_start(sym)
        start = int(pd.Timestamp("2011-01-01", tz="UTC").value // 1_000_000)
        log.info("%s from %s until Binance start %s", sym, src, pd.to_datetime(end, unit="ms"))
        raw = fetch_bitstamp(pair, start, end, s) if src == "bitstamp" else fetch_bitfinex(pair, start, end, s)
        df = to_binance_layout(raw, end)
        archive.save_parquet(df, out / f"{sym}.parquet")
        log.info("%s: %d bars %s .. %s", sym, len(df), pd.to_datetime(df.ts.iloc[0], unit="ms"),
                 pd.to_datetime(df.ts.iloc[-1], unit="ms"))


if __name__ == "__main__":
    main()

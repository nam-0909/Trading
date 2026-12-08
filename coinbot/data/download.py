"""Command-line downloader.

    python -m coinbot.data.download spot1h            # every USDT spot coin, 1h bars
    python -m coinbot.data.download spot1m --top 20   # 1m bars for the most liquid coins
    python -m coinbot.data.download funding --top 40  # perpetual funding rates
    python -m coinbot.data.download fng               # Fear & Greed index
    python -m coinbot.data.download all --top 20

Interrupted runs resume: symbols already saved are skipped unless --refresh.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from coinbot.config import DATA, RAW
from coinbot.data import archive
from coinbot.data.sentiment import fetch_fear_greed
from coinbot.data.store import raw_path
from coinbot.data.universe import filter_usdt_symbols, looks_like_stablecoin

log = logging.getLogger("download")


def download_interval(market: str, interval: str, symbols: list[str], refresh: bool = False,
                      symbol_workers: int = 6, file_workers: int = 24) -> dict:
    todo = [s for s in symbols if refresh or not raw_path(market, interval, s).exists()]
    log.info("%s %s: %d symbols (%d to download)", market, interval, len(symbols), len(todo))
    stats = {"ok": 0, "empty": 0, "failed": []}
    t0 = time.time()
    with ThreadPoolExecutor(file_workers) as fpool, ThreadPoolExecutor(symbol_workers) as spool:
        futs = {spool.submit(archive.fetch_klines, market, s, interval, fpool): s for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            s = futs[fut]
            try:
                df = fut.result()
            except Exception as exc:  # keep going; report at the end
                log.warning("%s failed: %s", s, exc)
                stats["failed"].append(s)
                continue
            if df is None or df.empty:
                stats["empty"] += 1
                continue
            archive.save_parquet(df, raw_path(market, interval, s))
            stats["ok"] += 1
            if i % 25 == 0 or i == len(todo):
                log.info("  %d/%d done (%.0fs) last=%s rows=%d", i, len(todo), time.time() - t0, s, len(df))
    return stats


def spot_universe() -> list[str]:
    return filter_usdt_symbols(archive.list_symbols("spot"))


def rank_by_liquidity(interval: str = "1h", min_days: int = 730, lookback_days: int = 365,
                      market: str = "spot") -> pd.DataFrame:
    """Rank downloaded symbols by average daily quote volume over the last year."""
    rows = []
    d = RAW / market / interval
    for p in sorted(d.glob("*.parquet")):
        df = pd.read_parquet(p, columns=["ts", "close", "quote_volume"])
        if df.empty:
            continue
        first, last = df.ts.iloc[0], df.ts.iloc[-1]
        days = (last - first) / 86_400_000
        recent = df[df.ts > last - lookback_days * 86_400_000]
        daily_close = df.set_index(pd.to_datetime(df.ts, unit="ms")).close.resample("1D").last()
        rows.append({
            "symbol": p.stem, "days": days,
            "first": pd.to_datetime(first, unit="ms"), "last": pd.to_datetime(last, unit="ms"),
            "avg_daily_quote_vol": recent.quote_volume.sum() / max(1, lookback_days),
            "stable": looks_like_stablecoin(daily_close),
        })
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    newest = r["last"].max()
    r["active"] = r["last"] >= newest - pd.Timedelta(days=3)
    r = r.sort_values("avg_daily_quote_vol", ascending=False).reset_index(drop=True)
    return r


def top_symbols(n: int, min_days: int = 730) -> list[str]:
    r = rank_by_liquidity(min_days=min_days)
    r = r[(r.days >= min_days) & r.active & ~r.stable]
    return r.symbol.head(n).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["spot1h", "spot1m", "funding", "fng", "all"])
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--symbols", nargs="*")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(DATA / "download.log")])
    summary = {}
    if args.what in ("fng", "all"):
        df = fetch_fear_greed()
        archive.save_parquet(df, RAW / "sentiment" / "fng.parquet")
        log.info("fear&greed: %d days", len(df))
    if args.what in ("spot1h", "all"):
        syms = args.symbols or spot_universe()
        summary["spot1h"] = download_interval("spot", "1h", syms, args.refresh)
        rank = rank_by_liquidity()
        rank.to_csv(DATA / "liquidity_rank.csv", index=False)
    if args.what in ("spot1m", "all"):
        syms = args.symbols or top_symbols(args.top)
        log.info("1m symbols: %s", syms)
        summary["spot1m"] = download_interval("spot", "1m", syms, args.refresh,
                                              symbol_workers=3, file_workers=24)
    if args.what in ("funding", "all"):
        syms = args.symbols or top_symbols(max(args.top, 40))
        futs_syms = set(archive.list_symbols("um", "fundingRate"))
        ok = 0
        with ThreadPoolExecutor(16) as pool:
            for s in syms:
                if s not in futs_syms:
                    continue
                path = RAW / "um" / "funding" / f"{s}.parquet"
                if path.exists() and not args.refresh:
                    continue
                df = archive.fetch_funding(s, pool)
                if df is not None:
                    archive.save_parquet(df, path)
                    ok += 1
        summary["funding"] = {"ok": ok}
        log.info("funding: %d symbols", ok)
    log.info("summary: %s", json.dumps(summary, default=str))


if __name__ == "__main__":
    main()

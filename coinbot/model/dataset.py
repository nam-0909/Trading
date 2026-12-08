"""Training/backtest datasets: features + outcome labels for every liquid coin-bar.

A coin-bar enters the dataset only if, at that moment, the coin's trailing
30-day average daily quote volume was above `min_usd_per_day`. Membership is
decided point-in-time, so coins that later collapsed or were delisted are
included while they were liquid (no survivorship bias).
"""
from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from coinbot.config import DATA, DERIVED
from coinbot.data.store import available
from coinbot.features.build import build_feature_table
from coinbot.analysis.labels import forward_z, triple_barrier

log = logging.getLogger("dataset")

BARS_PER_DAY = {"15m": 96, "1h": 24, "4h": 6, "1d": 1}
MODEL_CFG = {
    "1h": dict(ctx=("4h", "1d", "1w"), k=2.0, horizon=24, min_usd=10e6),
    "4h": dict(ctx=("1d", "1w"), k=2.0, horizon=18, min_usd=10e6),
    "1d": dict(ctx=("1w", "1M"), k=2.0, horizon=10, min_usd=10e6),
}


def dataset_dir(tf: str):
    return DERIVED / "dataset" / tf


def build_symbol(symbol: str, tf: str) -> tuple[str, int]:
    cfg = MODEL_CFG[tf]
    ft = build_feature_table(symbol, tf, ctx_tfs=cfg["ctx"])
    bpd = BARS_PER_DAY[tf]
    adv = ft["quote_volume"].rolling(30 * bpd, min_periods=10 * bpd).sum() / 30
    ft["adv_usd"] = adv.astype("float32")
    natr = ft["natr"].astype("float64")
    lab, nb = triple_barrier(ft, natr, cfg["k"], cfg["k"], cfg["horizon"])
    ft["y_tb"] = lab.astype("float32")
    ft["y_bars"] = nb.astype("float32")
    ft["y_z"] = forward_z(ft.close, natr, cfg["horizon"]).astype("float32")
    keep = ft["valid"].to_numpy(bool) & (ft["adv_usd"].to_numpy() >= cfg["min_usd"])
    ft = ft[keep].drop(columns=["valid"])
    if ft.empty:
        return symbol, 0
    ft.insert(0, "symbol", symbol)
    out = dataset_dir(tf) / f"{symbol}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    ft.to_parquet(out, compression="zstd")
    return symbol, len(ft)


def build(tf: str, workers: int = 4, symbols: list[str] | None = None) -> None:
    syms = symbols or available("spot", "1h")
    rank = DATA / "liquidity_rank.csv"
    if rank.exists():
        r = pd.read_csv(rank)
        stable = set(r.symbol[r.stable])
        syms = [s for s in syms if s not in stable]
    t0 = time.time()
    total = 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(build_symbol, s, tf): s for s in syms}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                _, n = fut.result()
                total += n
            except Exception as exc:
                log.warning("%s failed: %s", futs[fut], exc)
            if i % 100 == 0:
                log.info("[%s] %d/%d symbols, %d rows (%.0fs)", tf, i, len(syms), total, time.time() - t0)
    log.info("[%s] dataset: %d rows from %d symbols (%.0fs)", tf, total, len(syms), time.time() - t0)


def load(tf: str, columns: list[str] | None = None) -> pd.DataFrame:
    files = sorted(dataset_dir(tf).glob("*.parquet"))
    frames = [pd.read_parquet(p, columns=columns) for p in files]
    df = pd.concat(frames)
    df = df.reset_index().rename(columns={"index": "time"}) if "time" not in df.columns else df
    return df.sort_values(["time", "symbol"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1h", "4h", "1d"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(DATA / "dataset.log")])
    import warnings
    warnings.simplefilter("ignore")
    for tf in args.tf:
        build(tf, args.workers)


if __name__ == "__main__":
    main()

"""Run every rule on every coin on a ladder of timeframes, with trading costs.

    python -m coinbot.research.scan                      # 1..30 minutes, 40m, 45m, 1h ... 1w
    python -m coinbot.research.scan --tf 1 5 60 --workers 4

Output per timeframe (data/derived/research/):
    summary_<k>m.parquet  one row per rule x direction (long / short / both) with metrics per period
    daily_<k>m.npz        normalized daily returns of every rule (for building portfolios later)
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from coinbot.config import DERIVED
from coinbot.research import bars as B
from coinbot.research import evaluate as E
from coinbot.research.ind import Ctx
from coinbot.research.rules import Rule, all_rules, conditions, signals
from coinbot.research.sim import simulate, simulate_limit

log = logging.getLogger("scan")
# COINBOT_RESEARCH_OUT keeps a second study (e.g. the point-in-time universe) apart from the first
OUT = Path(os.environ.get("COINBOT_RESEARCH_OUT") or DERIVED / "research")
TFS = list(range(1, 31)) + [40, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440, 2880, 4320, 10080]


@dataclass(frozen=True)
class Costs:
    fee_taker: float = 0.0005      # Binance USDⓈ-M VIP0 taker, per side
    fee_maker: float = 0.0002      # maker (resting limit order), per side
    slippage: float = 0.0003       # market orders, per side, on top of the fee
    stop_extra: float = 0.0002     # stop-loss and gap exits slip more
    funding_8h: float = 0.0001     # longs pay this every 8h held; shorts are not credited (conservative)


def _costs_from_env() -> Costs:
    """COINBOT_COSTS="fee_taker=0,fee_maker=0,slippage=0.0002,funding_8h=0" prices a different venue
    (e.g. Coinone KRW spot); unset means the Binance defaults above."""
    spec = os.environ.get("COINBOT_COSTS", "").strip()
    if not spec:
        return Costs()
    kw = {}
    for part in spec.split(","):
        k, v = part.split("=")
        if k.strip() not in Costs.__dataclass_fields__:
            raise ValueError(f"COINBOT_COSTS: unknown field {k!r}")
        kw[k.strip()] = float(v)
    return Costs(**kw)


COSTS = _costs_from_env()


def gap_ms(k: int) -> int:
    step = k * B.MIN_MS
    return max(3 * step, 15 * B.MIN_MS)


def net_returns(rule: Rule, t, step, ei, xi, dr, gr, rs, c: Costs = COSTS) -> np.ndarray:
    taker = c.fee_taker + c.slippage
    if rule.mode == "limit":
        entry_cost = np.full(len(gr), c.fee_maker)
        exit_cost = np.where(rs == 6, c.fee_maker, taker)
    else:
        entry_cost = np.full(len(gr), taker)
        exit_cost = np.full(len(gr), taker)
    exit_cost = exit_cost + np.where((rs == -1) | (rs == 3) | (rs == 4), c.stop_extra, 0.0)
    hours = (t[xi] - t[ei]) / 3_600_000
    funding = np.where(dr > 0, c.funding_8h * hours / 8, 0.0)
    return gr - entry_cost - exit_cost - funding


MIN_BARS = 300      # a rule may open a trade only once the coin has this many bars (the bot needs them too)


def run_rule(rule: Rule, x: Ctx, cond, k: int, direction: int, costs: Costs = COSTS):
    """Trades of one rule, one direction, on one coin: (entry_idx, exit_idx, dir, net, reason).

    No entry before bar MIN_BARS - 1: whether a coin can be traded must not depend on how much
    history it has TODAY (a young coin would otherwise be traded from its first bars in the past)."""
    s = signals(rule, x, cond)
    if rule.mode == "limit":
        lvl = s["lvl_l"] if direction > 0 else s["lvl_s"]
        mid = s["mid_l"] if direction > 0 else s["mid_s"]
        ei, xi, dr, gr, rs = simulate_limit(x.t, x.o, x.h, x.l, x.c, x.natr(), lvl.astype(np.float64),
                                            mid.astype(np.float64), direction, float(s["sl"]), int(s["hold"]), gap_ms(k))
    else:
        z = np.zeros(x.n, bool)
        early = np.arange(x.n) < MIN_BARS - 1
        le = (np.asarray(s["le"], bool) & ~early) if direction > 0 else z
        se = (np.asarray(s["se"], bool) & ~early) if direction < 0 else z
        ei, xi, dr, gr, rs = simulate(x.t, x.o, x.h, x.l, x.c, x.natr(), le, se, np.asarray(s["lx"], bool),
                                      np.asarray(s["sx"], bool), float(s["sl"]), float(s["tp"]), int(s["hold"]), gap_ms(k))
    return ei, xi, dr, net_returns(rule, x.t, x.step, ei, xi, dr, gr, rs, costs), rs


_BTC: dict = {}


def coin_ctx(sym: str, k: int, market: str = "spot") -> Ctx | None:
    bars = B.kbars(sym, k, market)
    if len(bars) < 300:
        return None
    btc = None
    if sym != "BTCUSDT":
        key = (k, market)
        if key not in _BTC:
            _BTC.clear()
            _BTC[key] = B.kbars("BTCUSDT", k, market)[["open", "high", "low", "close"]]
        btc = _BTC[key]
    B.load_1m.cache_clear()        # the k-minute bars are built; the raw 1m frames are not needed any more
    return Ctx(bars, k * B.MIN_MS, btc)


def mem_gb(k: int) -> float:
    """Rough peak memory of one worker on k-minute bars (measured: 6.3 GB for ETH at 1m)."""
    return 6.5 / k + 0.4


def phases(tfs: list[int], workers: int, budget_gb: float) -> list[tuple[int, list[int]]]:
    """Group timeframes into runs that share a worker count that fits the memory budget."""
    out: list[tuple[int, list[int]]] = []
    for k in sorted(tfs):
        w = max(1, min(workers, int(budget_gb // mem_gb(k))))
        if out and out[-1][0] == w:
            out[-1][1].append(k)
        else:
            out.append((w, [k]))
    return out


def run_coin(args):
    """All rules x both directions on one coin and timeframe -> per-day arrays."""
    sym, k, rules, market, allowed = args               # allowed: day indices the coin may be traded, or None
    t0 = time.time()
    x = coin_ctx(sym, k, market)
    if x is None:
        return sym, k, None
    ok_day = None
    if allowed is not None:
        ok_day = np.zeros(E.ND + 1, np.bool_)
        ok_day[allowed[(allowed >= 0) & (allowed < E.ND)]] = True
    cond = conditions(x)
    R = len(rules)
    raw = np.zeros((R, 2, E.ND), np.float32)
    cnt = np.zeros((R, 2, E.ND), np.uint16)
    win = np.zeros((R, 2, E.ND), np.uint16)
    close_ms = x.t + x.step
    for r, rule in enumerate(rules):
        for di, d in enumerate((1, -1)):
            ei, xi, dr, net, _ = run_rule(rule, x, cond, k, d)
            if ok_day is not None and len(net):
                ed = E.day_index(close_ms[ei])          # trades only opened while the coin was in the universe
                keep = ok_day[np.clip(ed, 0, E.ND)] & (ed >= 0)
                xi, net = xi[keep], net[keep]
            if len(net) == 0:
                continue
            day = E.day_index(close_ms[xi])
            ok = (day >= 0) & (day < E.ND)
            day, net = day[ok], net[ok]
            raw[r, di] = np.bincount(day, weights=net, minlength=E.ND)
            cnt[r, di] = np.minimum(np.bincount(day, minlength=E.ND), 65535)
            win[r, di] = np.minimum(np.bincount(day, weights=(net > 0).astype(float), minlength=E.ND), 65535)
    days = np.unique(E.day_index(close_ms))
    days = days[(days >= 0) & (days < E.ND)]
    if ok_day is not None:
        days = days[ok_day[days]]
    active = np.zeros(E.ND, np.int8)
    active[days] = 1
    log.info("%s %dm: %d bars, %.0fs", sym, k, x.n, time.time() - t0)
    return sym, k, (raw, cnt, win, active)


def evaluate_tf(k: int, rules: list[Rule], acc: dict, syms: list[str]) -> pd.DataFrame:
    """Metrics for every rule: long-only, short-only and both directions together."""
    active = acc["active"]
    norm = np.maximum(active, 1).astype(np.float64)
    R = len(rules)
    raw = acc["raw"].reshape(R * 2, E.ND)
    cnt = acc["cnt"].reshape(R * 2, E.ND).astype(np.float64)
    win = acc["win"].reshape(R * 2, E.ND).astype(np.float64)
    # combined = long sleeve + short sleeve
    raw3 = np.concatenate([raw, acc["raw"].sum(1)])
    cnt3 = np.concatenate([cnt, acc["cnt"].astype(np.float64).sum(1)])
    win3 = np.concatenate([win, acc["win"].astype(np.float64).sum(1)])
    daily = raw3 / norm
    rows = {"rule": [r.key() for r in rules for _ in (1, -1)] + [r.key() for r in rules],
            "name": [r.name for r in rules for _ in (1, -1)] + [r.name for r in rules],
            "family": [r.family for r in rules for _ in (1, -1)] + [r.family for r in rules],
            "mode": [r.mode for r in rules for _ in (1, -1)] + [r.mode for r in rules],
            "side": ["long", "short"] * R + ["both"] * R}
    df = pd.DataFrame(rows)
    df["tf_min"] = k
    for p in E.PERIODS:
        m = E.summarize(daily, cnt3, win3, raw3, active, p)
        for key, v in m.items():
            df[f"{p}_{key}"] = v
    for y, v in E.yearly(daily, active).items():
        df[f"y{y}"] = v
    iy = [c for c in df.columns if c.startswith("y") and int(c[1:]) < 2024]
    df["IS_year_pos"] = (df[iy] > 0).mean(1) if iy else np.nan
    # breadth: share of coins with a positive in-sample net sum (coins with >= 20 in-sample trades)
    cn, cc = acc["coin_net_is"], acc["coin_cnt_is"]              # (R, 2, C)
    cn3 = np.concatenate([cn.reshape(R * 2, -1), cn.sum(1)])
    cc3 = np.concatenate([cc.reshape(R * 2, -1), cc.sum(1)])
    elig = cc3 >= 20
    with np.errstate(invalid="ignore", divide="ignore"):
        df["IS_breadth"] = np.where(elig.sum(1) > 0, ((cn3 > 0) & elig).sum(1) / elig.sum(1), np.nan)
    df["IS_coins"] = elig.sum(1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"daily_{k}m.npz", daily=daily.astype(np.float32), cnt=cnt3.astype(np.float32),
                        active=active)
    df.to_parquet(OUT / f"summary_{k}m.parquet")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", type=int, default=TFS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--market", default="spot")
    ap.add_argument("--mem-gb", type=float, default=10.0, help="memory budget for all workers together")
    ap.add_argument("--top-n", type=int, default=0,
                    help="point-in-time universe: each day only the N coins with the largest trailing traded value")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT.parent / "scan.log")])
    syms = args.symbols or B.available(args.market)
    allowed = {s: None for s in syms}
    if args.top_n:
        from coinbot.research.universe import ever_members, membership
        ok = membership(syms, args.market, top_n=args.top_n, workers=args.workers)
        syms = ever_members(ok)
        allowed = {s: E.day_index(ok.index.to_numpy(np.int64)[ok[s].to_numpy()]) for s in syms}
        log.info("point-in-time top %d universe: %d coins were members at some point", args.top_n, len(syms))
    # condition names are fixed; build the rule list once
    probe = Ctx(B.kbars("BTCUSDT", 1440, args.market), 1440 * B.MIN_MS)
    rules = all_rules(list(conditions(probe)))
    log.info("%d rules x 2 directions, %d coins, %d timeframes", len(rules), len(syms), len(args.tf))
    pd.DataFrame({"rule": [r.key() for r in rules], "family": [r.family for r in rules]}).to_csv(
        OUT.parent / "research_rules.csv", index=False) if OUT.parent.exists() else None
    ci = {s: i for i, s in enumerate(syms)}
    is_sl = E.period_slice("IS")
    accs: dict[int, dict] = {}
    done: dict[int, int] = {}
    ctx = mp.get_context("fork")
    for workers, tfs in phases(args.tf, args.workers, args.mem_gb):
        jobs = [(s, k, rules, args.market, allowed[s]) for k in tfs for s in syms]
        log.info("timeframes %s with %d workers", tfs, workers)
        with ctx.Pool(workers, maxtasksperchild=8) as pool:
            for sym, k, res in pool.imap_unordered(run_coin, jobs):
                a = accs.setdefault(k, {"raw": np.zeros((len(rules), 2, E.ND)), "cnt": np.zeros((len(rules), 2, E.ND), np.int64),
                                        "win": np.zeros((len(rules), 2, E.ND), np.int64), "active": np.zeros(E.ND, np.int64),
                                        "coin_net_is": np.zeros((len(rules), 2, len(syms))),
                                        "coin_cnt_is": np.zeros((len(rules), 2, len(syms)))})
                if res is not None:
                    raw, cnt, win, active = res
                    a["raw"] += raw
                    a["cnt"] += cnt
                    a["win"] += win
                    a["active"] += active
                    a["coin_net_is"][:, :, ci[sym]] = raw[:, :, is_sl].sum(-1)
                    a["coin_cnt_is"][:, :, ci[sym]] = cnt[:, :, is_sl].sum(-1)
                done[k] = done.get(k, 0) + 1
                if done[k] == len(syms):
                    df = evaluate_tf(k, rules, accs.pop(k), syms)
                    best = df[(df.IS_trades >= 200)].sort_values("IS_sharpe", ascending=False).head(3)
                    log.info("[%dm] done. best in-sample: %s", k, "; ".join(
                        f"{r.rule}/{r.side} IS {r.IS_sharpe:.2f} VAL {r.VAL_sharpe:.2f}" for r in best.itertuples()))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()

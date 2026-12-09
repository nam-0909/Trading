"""Trade-by-trade portfolio of the chosen timeframe sleeves, with the risk rules the bot uses.

    python -m coinbot.research.portfolio                         # spot data, normal costs
    python -m coinbot.research.portfolio --market um             # Binance futures prices
    python -m coinbot.research.portfolio --slip-mult 2           # costs stress
    python -m coinbot.research.portfolio --market legacy         # before 2017 (other exchanges)

Every chosen (timeframe, rule, side) runs on every coin with the scan's simulator and costs. The
trades are then replayed in time order:
  sizing     each sleeve gets the same share of risk, each rule its weight inside the sleeve, each
             coin an equal slice of the rule; notional = equity at the start of the UTC day x share
             x leverage, where leverage is set once so the in-sample daily volatility hits a target
  daily cap  after the day's realized loss reaches cap (default 1% of the day's starting equity),
             no new trade opens until 00:00 UTC; open trades keep their stops
  brake      below the equity peak by dd (default 5%) every new trade is half size; below by 2 x dd
             trading pauses for `pause` days, then restarts at half size from the new level
Profit and loss is booked when a trade closes (the bot marks to market; this is the closed-trade view).
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
from dataclasses import asdict, dataclass

import numba as nb
import numpy as np
import pandas as pd

from coinbot.config import ROOT
from coinbot.research import bars as B
from coinbot.research import scan as S
from coinbot.research.ind import Ctx
from coinbot.research.rules import all_rules, conditions

log = logging.getLogger("portfolio")
DAY_MS = 86_400_000


@dataclass
class Risk:
    target_daily_vol: float = 0.006     # ~11% a year
    max_leverage: float = 3.0           # gross notional / equity if every slice were in a trade at once
    daily_cap: float = 0.01             # stop opening trades after -1% realized in a UTC day
    dd: float = 0.05                    # half size below -5% from the peak
    pause_days: int = 3                 # pause after -10% from the peak


def rule_index() -> dict[str, object]:
    probe = Ctx(B.kbars("BTCUSDT", 1440), 1440 * B.MIN_MS)
    return {r.key(): r for r in all_rules(list(conditions(probe)))}


def coin_trades(args):
    """All trades of the given rules on one coin and timeframe."""
    sym, k, items, market, costs = args
    x = S.coin_ctx(sym, k, market)
    if x is None:
        return sym, k, None, None
    cond = conditions(x)
    out = []
    for slot, rule, side in items:
        dirs = (1, -1) if side == "both" else ((1,) if side == "long" else (-1,))
        for d in dirs:
            ei, xi, dr, net, rs = S.run_rule(rule, x, cond, k, d, costs or S.COSTS)
            if len(ei):
                out.append(np.column_stack([np.full(len(ei), slot), x.t[ei] + x.step, x.t[xi] + x.step,
                                            dr.astype(np.float64), net]))
    first = int(x.t[0])
    trades = np.concatenate(out) if out else np.zeros((0, 5))
    return sym, k, trades, first


@nb.njit(cache=True)
def _replay(slot, t_in, t_out, net, share, coin_first, day0, ndays, lev, cap, dd, pause_days):
    """Event replay in time order (exits up to an entry's time are booked before that entry).
    share[slot]: fraction of equity for one rule on all coins together (before leverage).
    Returns daily P&L as a fraction of each day's starting equity, and which trades were taken."""
    n = len(t_in)
    order_in = np.argsort(t_in, kind="mergesort")
    order_out = np.argsort(t_out, kind="mergesort")
    notional = np.zeros(n)
    taken = np.zeros(n, np.bool_)
    daily = np.zeros(ndays)
    ncoins_day = np.zeros(ndays)
    for c in range(len(coin_first)):
        d0 = max(0, (coin_first[c] - day0) // DAY_MS)
        if d0 < ndays:
            ncoins_day[d0:] += 1
    eq = 1.0; peak = 1.0; day_start = 1.0; cur = -1; day_real = 0.0
    paused_until = -1; recovering = False; reset_level = 1.0
    p = 0
    for q in range(n + 1):
        t_next = t_in[order_in[q]] if q < n else np.int64(2**62)
        # 1) book exits up to the next entry
        while p < n and t_out[order_out[p]] <= t_next:
            j = order_out[p]
            p += 1
            if not taken[j]:
                continue
            dj = (t_out[j] - day0) // DAY_MS
            if dj > cur:
                cur = dj; day_start = eq; day_real = 0.0
            pnl = notional[j] * net[j]
            eq += pnl
            day_real += pnl
            if dj < ndays:
                daily[dj] += pnl / day_start
            if eq > peak:
                peak = eq
            if eq < peak * (1 - 2 * dd) and paused_until < dj:
                paused_until = dj + pause_days        # pause, then restart at half size from here
                peak = eq; reset_level = eq; recovering = True
            if recovering and eq > reset_level * (1 + dd):
                recovering = False
        if q == n:
            break
        # 2) the entry
        i = order_in[q]
        di = (t_in[i] - day0) // DAY_MS
        if di > cur:
            cur = di; day_start = eq; day_real = 0.0
        if di <= paused_until or day_real <= -cap * day_start:
            continue
        nc = ncoins_day[di] if di < ndays else 1.0
        size = day_start * share[slot[i]] * lev / max(nc, 1.0)
        if recovering or eq < peak * (1 - dd):
            size *= 0.5
        notional[i] = size
        taken[i] = True
    return daily, taken


def stats(daily: pd.Series) -> dict:
    """Daily P&L (fraction of equity) -> the numbers a trader asks for."""
    if len(daily) == 0:
        return {}
    eq = (1 + daily).cumprod()
    dd = eq / eq.cummax() - 1
    traded = daily != 0
    m = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    w = (1 + daily).groupby(daily.index.to_period("W")).prod() - 1
    losing = (daily < 0).astype(int)
    run = losing.groupby((losing != losing.shift()).cumsum()).cumsum().max()
    yrs = len(daily) / 365
    sd = daily.std()
    return {
        "days": int(len(daily)), "years": round(yrs, 2),
        "total_return": float(eq.iloc[-1] - 1), "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else 0.0,
        "sharpe": float(daily.mean() / sd * np.sqrt(365)) if sd > 0 else 0.0,
        "vol_annual": float(sd * np.sqrt(365)),
        "pos_days_all": float((daily > 0).mean()), "neg_days_all": float((daily < 0).mean()),
        "pos_days_traded": float((daily[traded] > 0).mean()) if traded.any() else 0.0,
        "worst_day": float(daily.min()), "best_day": float(daily.max()),
        "worst_week": float(w.min()), "worst_month": float(m.min()),
        "pos_weeks": float((w > 0).mean()), "pos_months": float((m > 0).mean()),
        "max_drawdown": float(dd.min()), "max_losing_streak_days": int(run),
        "days_below_-1pct": int((daily < -0.01).sum()), "days_below_-2pct": int((daily < -0.02).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="spot")
    ap.add_argument("--slip-mult", type=float, default=1.0)
    ap.add_argument("--fee-taker", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mem-gb", type=float, default=10.0)
    ap.add_argument("--no-cap", action="store_true", help="turn off the daily cap and drawdown brake")
    ap.add_argument("--lev", type=float, default=None, help="fixed leverage instead of the volatility target")
    ap.add_argument("--selection", default=str(S.OUT / "selection.json"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--write-strategy", action="store_true", help="write config/rules_strategy.json for the bot")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sel = json.loads(open(args.selection).read())
    rules = rule_index()
    risk = Risk()
    if args.no_cap:
        risk = Risk(daily_cap=1e9, dd=1e9)
    costs = None
    if args.slip_mult != 1.0 or args.fee_taker is not None:
        c0 = S.COSTS
        costs = S.Costs(fee_taker=args.fee_taker if args.fee_taker is not None else c0.fee_taker,
                        fee_maker=c0.fee_maker, slippage=c0.slippage * args.slip_mult,
                        stop_extra=c0.stop_extra * args.slip_mult, funding_8h=c0.funding_8h)

    # slots: one per (timeframe, rule, side); share = sleeve weight (equal risk) x rule weight
    slots, items_by_tf = [], {}
    inv = np.array([1 / max(sl["metrics"]["IS"]["vol"], 1e-9) for sl in sel["chosen"]])
    sleeve_w = inv / inv.sum()                       # equal risk across sleeves (in-sample volatility)
    for sleeve, sw in zip(sel["chosen"], sleeve_w):
        tf = sleeve["tf_min"]
        for r in sleeve["rules"]:
            slot = len(slots)
            slots.append({"tf_min": tf, "rule": r["rule"], "side": r["side"], "share": float(sw * r["weight"])})
            items_by_tf.setdefault(tf, []).append((slot, rules[r["rule"]], r["side"]))
    # leverage then scales the whole book to the volatility target
    syms = B.available(args.market)
    if args.market == "um":
        syms = [s for s in syms if s in B.available("spot")]
    trades, firsts = [], {}
    ctxp = mp.get_context("fork")
    for workers, tfs in S.phases(list(items_by_tf), args.workers, args.mem_gb):
        jobs = [(s, tf, items_by_tf[tf], args.market, costs) for tf in tfs for s in syms]
        with ctxp.Pool(workers, maxtasksperchild=8) as pool:
            for sym, tf, tr, first in pool.imap_unordered(coin_trades, jobs):
                if tr is None:
                    continue
                firsts[sym] = min(firsts.get(sym, first), first)
                trades.append(np.column_stack([tr, np.full(len(tr), syms.index(sym))]))
                log.info("%s %dm: %d trades", sym, tf, len(tr))
    T = np.concatenate(trades)
    slot, t_in, t_out, net = T[:, 0].astype(np.int64), T[:, 1].astype(np.int64), T[:, 2].astype(np.int64), T[:, 4]
    share = np.array([s["share"] for s in slots])
    day0 = (int(t_in.min()) // DAY_MS) * DAY_MS
    ndays = int((int(t_out.max()) - day0) // DAY_MS) + 1
    coin_first = np.array([firsts.get(s, 2**62) for s in syms], np.int64)
    dates = pd.date_range(pd.Timestamp(day0, unit="ms", tz="UTC"), periods=ndays, freq="D")

    def run(lev, rk):
        daily, taken = _replay(slot, t_in, t_out, net, share, coin_first, day0, ndays, lev,
                               rk.daily_cap, rk.dd, rk.pause_days)
        return pd.Series(daily, index=dates), taken

    # leverage: hit the volatility target on the in-sample period (before 2024), without caps
    if args.lev is not None:
        lev = args.lev
    else:
        d1, _ = run(1.0, Risk(daily_cap=1e9, dd=1e9))
        is_part = d1[(d1.index >= "2017-01-01") & (d1.index < "2024-01-01")]
        if len(is_part) < 100:            # legacy: use everything
            is_part = d1
        lev = float(min(risk.max_leverage, risk.target_daily_vol / max(is_part.std(), 1e-9)))
    daily, taken = run(lev, risk)
    first_day = dates[np.flatnonzero(daily.to_numpy() != 0)[0]] if (daily != 0).any() else dates[0]
    daily = daily[daily.index >= first_day]
    periods = {"ALL": (None, None), "IS": ("2017-01-01", "2024-01-01"), "VAL": ("2024-01-01", "2025-07-01"),
               "TEST": ("2025-07-01", "2027-01-01"), "PRE2017": (None, "2017-01-01")}
    res = {"market": args.market, "slip_mult": args.slip_mult, "fee_taker": args.fee_taker, "leverage": lev,
           "risk": asdict(risk), "slots": slots, "trades_total": int(len(T)), "trades_taken": int(taken.sum()),
           "periods": {}, "years": {}, "months_recent": {}}
    for name, (a, b) in periods.items():
        part = daily
        if a:
            part = part[part.index >= a]
        if b:
            part = part[part.index < b]
        if len(part) >= 30:
            res["periods"][name] = stats(part)
    for y, part in daily.groupby(daily.index.year):
        res["years"][int(y)] = stats(part)
    m = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    res["months_recent"] = {str(k): float(v) for k, v in m.iloc[-24:].items()}
    tag = args.tag or f"{args.market}_x{args.slip_mult:g}" + ("_nocap" if args.no_cap else "")
    out = S.OUT / f"portfolio_{tag}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    daily.to_frame("ret").to_parquet(S.OUT / f"portfolio_daily_{tag}.parquet")
    log.info("leverage %.2f, trades %d (taken %d)", lev, len(T), taken.sum())
    if args.write_strategy:
        strat = {"note": "written by coinbot.research.portfolio; read by coinbot.live.rulebot",
                 "leverage": lev, "risk": asdict(risk), "symbols": syms,
                 "slots": [{"tf_min": sl["tf_min"], "side": sl["side"], "share": sl["share"],
                            "rule": asdict(rules[sl["rule"]]), "key": sl["rule"]} for sl in slots],
                 "backtest": res["periods"]}
        path = ROOT / "config" / "rules_strategy.json"
        path.write_text(json.dumps(strat, indent=1, ensure_ascii=False))
        log.info("strategy written to %s", path)
    for name, st in res["periods"].items():
        log.info("%-7s CAGR %6.1f%%  Sharpe %5.2f  pos-days %4.1f%%  worst day %5.2f%%  worst month %5.2f%%  "
                 "pos-months %4.0f%%  MDD %5.1f%%", name, 100 * st["cagr"], st["sharpe"], 100 * st["pos_days_traded"],
                 100 * st["worst_day"], 100 * st["worst_month"], 100 * st["pos_months"], 100 * st["max_drawdown"])


if __name__ == "__main__":
    main()

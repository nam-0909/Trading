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
  kill       open trades are marked to market at every hour's close; at -2% for the day (marked) all
             of them are closed at that close and nothing opens until 00:00 UTC (the bot checks
             every minute, so this is the slower, more pessimistic version)
  lock       the mirror image (off unless set): at +lock for the day (marked) everything is closed
             and the day's profit is kept; nothing opens until 00:00 UTC
Daily results are marked to market (the closed-trade view, P&L on the exit day, is saved too).
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
from dataclasses import asdict, dataclass
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

from coinbot.config import ROOT
from coinbot.research import bars as B
from coinbot.research import universe as U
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
    kill: float = 0.02                  # close everything at -2% for the day, marked to market
    lock: float = 1e9                   # close everything and keep the day's gain at +lock (off by default)
    dd: float = 0.05                    # half size below -5% from the peak
    pause_days: int = 3                 # pause after -10% from the peak


GRID = {"target_daily_vol": (0.003, 0.004, 0.006, 0.008), "kill": (0.02, 0.03, 1e9), "daily_cap": (0.01, 0.02, 1e9),
        "lock": (1e9,)}
GRID_LOCK = (0.005, 0.01, 0.02, 0.03, 1e9)      # --grid-lock: also try a daily profit lock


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
                cost = -S.net_returns(rule, x.t, x.step, ei, xi, dr, np.zeros(len(ei)), rs, costs or S.COSTS)
                gross = net + cost
                entry = x.c[ei]
                out.append(np.column_stack([np.full(len(ei), slot), x.t[ei] + x.step, x.t[xi] + x.step,
                                            dr.astype(np.float64), net, entry, entry * (1 + dr * gross)]))
    first = int(x.t[0])
    trades = np.concatenate(out) if out else np.zeros((0, 7))
    h1 = B.kbars(sym, 60, market)["close"]            # hourly closes, for marking open trades to market
    closes = np.column_stack([h1.index.as_unit("ns").asi8 // 1_000_000, h1.to_numpy()])
    return sym, k, trades, (first, closes)


HOUR_MS = 3_600_000


@nb.njit(cache=True)
def _replay(slot, coin, t_in, t_out, d, net, entry, exitp, share, ncoins_day, close_h, h0, nh,
            lev, cap, kill, dd, pause_days, lock, mult):
    """Event replay in time order, with every open trade marked to market at each hour's close.

    close_h[c, k]: close of coin c in the hour that opens at h0 + k hours (forward-filled); h0 is 00:00 UTC.
    Daily cap: no new trade after the day's closed-trade loss reaches cap x equity at 00:00.
    Kill switch: when equity marked at an hour's close is down `kill` for the day, every open trade
    is closed at that close (exit costs as the trade's own) and nothing opens until 00:00.
    Profit lock: the same when it is up `lock` for the day.
    mult[i]: size multiplier of trade i (1 = the slot's share).
    Returns daily returns marked to market, daily closed-trade returns, taken, killed (cut by either),
    notional, and per day -1 (kill switch fired), +1 (profit lock fired) or 0."""
    n = len(t_in)
    nd = nh // 24 + 1
    order_in = np.argsort(t_in, kind="mergesort")
    order_out = np.argsort(t_out, kind="mergesort")
    notional = np.zeros(n)
    taken = np.zeros(n, np.bool_)
    killed = np.zeros(n, np.bool_)
    daily_mtm = np.zeros(nd)
    daily_closed = np.zeros(nd)
    day_stop = np.zeros(nd, np.int8)
    open_list = np.empty(n, np.int64)
    where = np.full(n, -1, np.int64)
    n_open = 0
    eq = 1.0; peak = 1.0; paused_until = -1; recovering = False; reset_level = 1.0
    day = 0; day_start = 1.0; day_real = 0.0; day_killed = -1
    p_in = 0; p_out = 0
    BIG = np.int64(2**62)
    for H in range(1, nh + 2):
        t_mark = h0 + H * HOUR_MS
        # events strictly before this hour mark, exits before entries at the same time
        while True:
            ni = t_in[order_in[p_in]] if p_in < n else BIG
            no = t_out[order_out[p_out]] if p_out < n else BIG
            if min(ni, no) >= t_mark:
                break
            if no <= ni:
                j = order_out[p_out]
                p_out += 1
                if not taken[j] or killed[j]:
                    continue
                pnl = notional[j] * net[j]
                eq += pnl
                day_real += pnl
                daily_closed[day] += pnl / day_start
                k = where[j]
                last = open_list[n_open - 1]
                open_list[k] = last
                where[last] = k
                where[j] = -1
                n_open -= 1
                if eq > peak:
                    peak = eq
                if eq < peak * (1 - 2 * dd) and paused_until < day:
                    paused_until = day + pause_days
                    peak = eq; reset_level = eq; recovering = True
                if recovering and eq > reset_level * (1 + dd):
                    recovering = False
            else:
                i = order_in[p_in]
                p_in += 1
                if day <= paused_until or day_killed == day or day_real <= -cap * day_start:
                    continue
                size = day_start * share[slot[i]] * lev / max(ncoins_day[day], 1.0) * mult[i]
                if recovering or eq < peak * (1 - dd):
                    size *= 0.5
                notional[i] = size
                taken[i] = True
                open_list[n_open] = i
                where[i] = n_open
                n_open += 1
        # mark to market at this hour's close
        hk = min(H - 1, nh - 1)
        unreal = 0.0
        for k in range(n_open):
            i = open_list[k]
            px = close_h[coin[i], hk]
            if px == px and px > 0:
                unreal += notional[i] / entry[i] * d[i] * (px - entry[i])
        mtm = eq + unreal
        hit = 0
        if day_killed != day:
            if mtm < day_start * (1 - kill):
                hit = -1
            elif mtm > day_start * (1 + lock):
                hit = 1
        if hit != 0:
            for k in range(n_open):
                i = open_list[k]
                px = close_h[coin[i], hk]
                if not (px == px and px > 0):
                    px = entry[i]
                gross_ret = d[i] * (exitp[i] / entry[i] - 1)
                pnl = notional[i] / entry[i] * d[i] * (px - entry[i]) - notional[i] * (gross_ret - net[i])
                eq += pnl
                day_real += pnl
                daily_closed[day] += pnl / day_start
                killed[i] = True
                where[i] = -1
            n_open = 0
            day_killed = day
            day_stop[day] = hit
            mtm = eq
        if H % 24 == 0:                       # 00:00 UTC: close the day
            daily_mtm[day] = mtm / day_start - 1
            day += 1
            if day >= nd:
                break
            day_start = mtm; day_real = 0.0
    return daily_mtm, daily_closed, taken, killed, notional, day_stop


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
    ap.add_argument("--funding-8h", type=float, default=None, help="funding longs pay per 8 hours (default: costs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mem-gb", type=float, default=10.0)
    ap.add_argument("--no-cap", action="store_true", help="turn off daily cap, kill switch and drawdown brake")
    ap.add_argument("--lev", type=float, default=None, help="fixed leverage instead of the volatility target")
    ap.add_argument("--max-lev", type=float, default=None, help="cap on leverage (spot: 1)")
    ap.add_argument("--strategy-in", default=str(ROOT / "config" / "rules_strategy.json"),
                    help="the strategy --from-strategy reads")
    ap.add_argument("--selection", default=str(S.OUT / "selection.json"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--write-strategy", action="store_true", help="write config/rules_strategy.json for the bot")
    ap.add_argument("--grid", action="store_true", help="choose volatility target, daily cap and kill switch in-sample")
    ap.add_argument("--from-strategy", action="store_true",
                    help="use the leverage and risk settings saved in config/rules_strategy.json")
    ap.add_argument("--min-adv", type=float, default=0.0,
                    help="trade a coin only while its trailing 30-day traded value is at least this (USDT/day)")
    ap.add_argument("--kill", type=float, default=None, help="override the kill switch (after --grid)")
    ap.add_argument("--lock", type=float, default=None, help="override the daily profit lock (after --grid)")
    ap.add_argument("--grid-lock", action="store_true", help="--grid also tries a daily profit lock")
    ap.add_argument("--grid-vols", default="", help="comma-separated volatility targets for --grid")
    ap.add_argument("--select-by", choices=("sharpe", "cagr"), default="sharpe",
                    help="--grid: among settings within the loss limits pick the best Sharpe, or the most profit")
    ap.add_argument("--max-worst-day", type=float, default=0.03, help="--grid: in-sample worst day limit")
    ap.add_argument("--max-mdd", type=float, default=0.15, help="--grid: in-sample drawdown limit")
    ap.add_argument("--strategy-out", default="", help="where --write-strategy writes (default config/rules_strategy.json)")
    ap.add_argument("--top-n", type=int, default=0,
                    help="each day trade only the N coins with the largest trailing 30-day traded value")
    ap.add_argument("--min-age-days", type=int, default=0,
                    help="trade a coin only once it has been listed this many days (with --top-n: rank only those)")
    ap.add_argument("--symbols", default="", help="comma-separated coins to use instead of every available one")
    ap.add_argument("--since", default=None, help="ignore trades opened before this date (legacy data is thin early)")
    ap.add_argument("--until", default=None, help="ignore trades opened after this date")
    ap.add_argument("--filter", default="",
                    help="comma-separated day filters from coinbot.research.filters (e.g. sma200,noweekend)")
    ap.add_argument("--vol-size", action="store_true",
                    help="scale each trade by 1-year median ATR%% / yesterday's ATR%% (clipped to 0.5-2)")
    ap.add_argument("--retarget", action="store_true",
                    help="with --from-strategy: recompute leverage for the saved volatility target")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sel = json.loads(open(args.selection).read())
    rules = rule_index()
    risk = Risk()
    if args.from_strategy:
        saved = json.loads(Path(args.strategy_in).read_text())
        risk = Risk(**{k: v for k, v in saved["risk"].items() if k in Risk.__dataclass_fields__})
        if args.lev is None and not args.retarget:
            args.lev = saved["leverage"]
        if not args.filter and saved.get("filters"):
            args.filter = ",".join(saved["filters"])
        args.vol_size = args.vol_size or bool(saved.get("vol_size"))
    if args.no_cap:
        risk = Risk(daily_cap=1e9, kill=1e9, dd=1e9)
    costs = None
    if args.slip_mult != 1.0 or args.fee_taker is not None or args.funding_8h is not None:
        c0 = S.COSTS
        costs = S.Costs(fee_taker=args.fee_taker if args.fee_taker is not None else c0.fee_taker,
                        fee_maker=c0.fee_maker, slippage=c0.slippage * args.slip_mult,
                        stop_extra=c0.stop_extra * args.slip_mult,
                        funding_8h=args.funding_8h if args.funding_8h is not None else c0.funding_8h)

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
    if args.symbols:
        syms = [s for s in args.symbols.split(",") if s in syms]
    syms = [s for s in syms if s not in U.NOT_COINS]
    member = None
    if args.min_adv > 0 or args.top_n > 0 or args.min_age_days > 0:
        # which coins may be traded each day: trailing traded value >= --min-adv, listed --min-age-days,
        # and with --top-n among the N largest that day; all from data before the day (no look-ahead)
        member = U.membership(syms, args.market, args.top_n, args.min_adv, args.min_age_days, args.workers)
        syms = [s for s in syms if s in member.columns and member[s].any()]
        log.info("universe: %d coins were tradable at some point", len(syms))
    trades, firsts, daily_close = [], {}, {}
    ctxp = mp.get_context("fork")
    for workers, tfs in S.phases(list(items_by_tf), args.workers, args.mem_gb):
        jobs = [(s, tf, items_by_tf[tf], args.market, costs) for tf in tfs for s in syms]
        with ctxp.Pool(workers, maxtasksperchild=8) as pool:
            for sym, tf, tr, extra in pool.imap_unordered(coin_trades, jobs):
                if tr is None:
                    continue
                first, cl = extra
                firsts[sym] = min(firsts.get(sym, first), first)
                daily_close[sym] = cl
                trades.append(np.column_stack([tr, np.full(len(tr), syms.index(sym))]))
                log.info("%s %dm: %d trades", sym, tf, len(tr))
    T = np.concatenate(trades)
    liquid = {}
    if member is not None:
        days = member.index.to_numpy(np.int64)
        col = np.array([member.columns.get_loc(s) for s in syms])
        di = np.searchsorted(days, T[:, 1].astype(np.int64), "right") - 1
        okv = member.to_numpy()
        T = T[(di >= 0) & okv[np.clip(di, 0, None), col[T[:, 7].astype(np.int64)]]]
        liquid = {s: np.column_stack([days, member[s].to_numpy(np.float64)]) for s in syms}
    if args.since:
        T = T[T[:, 1] >= pd.Timestamp(args.since, tz="UTC").value // 1_000_000]
    if args.until:
        T = T[T[:, 1] < pd.Timestamp(args.until, tz="UTC").value // 1_000_000]
    ftab = None
    if args.filter or args.vol_size:
        from . import filters as F
        ftab = F.table()
    if args.filter:
        names = [x for x in args.filter.split(",") if x]
        keep = F.allowed(ftab, names, T[:, 1].astype(np.int64), T[:, 3])
        log.info("filter %s keeps %d of %d trades", names, keep.sum(), len(T))
        T = T[keep]
    mult = F.vol_mult(ftab, T[:, 1].astype(np.int64)) if args.vol_size else np.ones(len(T))
    slot, t_in, t_out, net = T[:, 0].astype(np.int64), T[:, 1].astype(np.int64), T[:, 2].astype(np.int64), T[:, 4]
    dr, entry_px, exit_px, coin = T[:, 3], T[:, 5], T[:, 6], T[:, 7].astype(np.int64)
    share = np.array([s["share"] for s in slots])
    h0 = (int(t_in.min()) // DAY_MS) * DAY_MS
    nh = int((int(t_out.max()) - h0) // HOUR_MS) + 1
    nh = (nh // 24 + 1) * 24
    ndays = nh // 24 + 1
    coin_first = np.array([firsts.get(s, 2**62) for s in syms], np.int64)
    dates = pd.date_range(pd.Timestamp(h0, unit="ms", tz="UTC"), periods=ndays, freq="D")
    close_h = np.full((len(syms), nh), np.nan)
    for sym, cl in daily_close.items():
        hi = (cl[:, 0].astype(np.int64) - h0) // HOUR_MS
        ok = (hi >= 0) & (hi < nh)
        close_h[syms.index(sym), hi[ok]] = cl[ok, 1]
    close_h = np.ascontiguousarray(pd.DataFrame(close_h.T).ffill().to_numpy().T)

    # coins that can be traded each day: listed (data started) and, with --min-adv, liquid enough then
    ncoins_day = np.zeros(ndays)
    for i, sym in enumerate(syms):
        if sym in liquid:
            lq = liquid[sym]
            di = (lq[:, 0].astype(np.int64) - h0) // DAY_MS
            ok = (di >= 0) & (di < ndays) & (lq[:, 1] > 0)
            ncoins_day[di[ok]] += 1
        elif coin_first[i] < 2**62:
            d0 = max(0, int((coin_first[i] - h0) // DAY_MS))
            ncoins_day[d0:] += 1

    def run(lev, rk):
        mtm, closed, taken, killed, _, stop = _replay(slot, coin, t_in, t_out, dr, net, entry_px, exit_px, share,
                                                      ncoins_day, close_h, h0, nh, lev, rk.daily_cap, rk.kill,
                                                      rk.dd, rk.pause_days, rk.lock, mult)
        return pd.Series(mtm, index=dates), pd.Series(closed, index=dates), taken, killed, pd.Series(stop, index=dates)

    def in_sample(series):
        part = series[(series.index >= "2017-01-01") & (series.index < "2024-01-01")]
        return part if len(part) >= 100 else series          # legacy: everything

    # leverage: hit the volatility target on the in-sample period (before 2024), without caps
    mx = args.max_lev or risk.max_leverage                       # spot: total exposure at most 1x
    risk = Risk(**{**asdict(risk), "max_leverage": mx})
    d1 = run(1.0, Risk(daily_cap=1e9, kill=1e9, dd=1e9))[0]
    is_std = max(float(in_sample(d1[d1 != 0]).std()), 1e-9)
    grid_rows = []
    if args.grid:
        # risk settings chosen on the in-sample period only: worst day >= -max_worst_day and drawdown
        # >= -max_mdd, then the best Sharpe (or the most profit with --select-by cagr); if nothing
        # qualifies, the smallest worst day
        vols = [float(v) for v in args.grid_vols.split(",") if v] or GRID["target_daily_vol"]
        locks = GRID_LOCK if args.grid_lock else GRID["lock"]
        for tv in vols:
            lv = float(min(mx, tv / is_std))
            for kill in GRID["kill"]:
                for cap in GRID["daily_cap"]:
                    if cap > kill:
                        continue
                    for lk in locks:
                        rk = Risk(target_daily_vol=tv, daily_cap=cap, kill=kill, lock=lk, max_leverage=mx)
                        d_, _, _, _, stop_ = run(lv, rk)
                        st = stats(in_sample(d_))
                        grid_rows.append({"target_daily_vol": tv, "leverage": lv, "kill": kill, "daily_cap": cap,
                                          "lock": lk, "lock_days": int((in_sample(stop_) > 0).sum()),
                                          **{k: st[k] for k in ("cagr", "sharpe", "worst_day", "max_drawdown",
                                                                "pos_days_traded", "pos_months", "worst_month")}})
        g = pd.DataFrame(grid_rows)
        ok = g[(g.worst_day >= -args.max_worst_day) & (g.max_drawdown >= -args.max_mdd)]
        keys = ["sharpe", "cagr"] if args.select_by == "sharpe" else ["cagr", "sharpe"]
        best = ok.sort_values(keys, ascending=False).iloc[0] if len(ok) else \
            g.sort_values("worst_day", ascending=False).iloc[0]
        risk = Risk(target_daily_vol=float(best.target_daily_vol), daily_cap=float(best.daily_cap),
                    kill=float(best.kill), lock=float(best.lock), max_leverage=mx)
        log.info("risk grid (in-sample):\n%s", g.round(4).to_string(index=False))
        log.info("chosen: %s", best.to_dict())
    if args.kill is not None:
        risk = Risk(**{**asdict(risk), "kill": args.kill})
    if args.lock is not None:
        risk = Risk(**{**asdict(risk), "lock": args.lock})
    lev = args.lev if args.lev is not None else float(min(risk.max_leverage, risk.target_daily_vol / is_std))
    daily, closed_daily, taken, killed, day_stop = run(lev, risk)     # headline: marked to market every hour
    first_day = dates[np.flatnonzero(daily.to_numpy() != 0)[0]] if (daily != 0).any() else dates[0]
    daily = daily[daily.index >= first_day]
    closed_daily = closed_daily[closed_daily.index >= first_day]
    periods = {"ALL": (None, None), "IS": ("2017-01-01", "2024-01-01"), "VAL": ("2024-01-01", "2025-07-01"),
               "TEST": ("2025-07-01", "2027-01-01"), "PRE2017": (None, "2017-01-01")}
    res = {"market": args.market, "slip_mult": args.slip_mult, "fee_taker": args.fee_taker,
           "funding_8h": args.funding_8h, "top_n": args.top_n, "min_adv": args.min_adv,
           "min_age_days": args.min_age_days, "n_symbols": len(syms), "leverage": lev,
           "filter": args.filter, "vol_size": bool(args.vol_size),
           "risk": asdict(risk), "slots": slots, "trades_total": int(len(T)), "trades_taken": int(taken.sum()),
           "trades_cut_by_kill_switch": int(killed.sum()),
           "days_kill_switch": int((day_stop < 0).sum()), "days_profit_lock": int((day_stop > 0).sum()),
           "grid": {"select_by": args.select_by, "max_worst_day": args.max_worst_day, "max_mdd": args.max_mdd,
                    "lock": bool(args.grid_lock)} if args.grid else None,
           "periods": {}, "years": {}, "months_recent": {}, "risk_grid_in_sample": grid_rows}
    for name, (a, b) in periods.items():
        part = daily
        if a:
            part = part[part.index >= a]
        if b:
            part = part[part.index < b]
        if len(part) >= 30:
            res["periods"][name] = stats(part)
    res["periods_closed_trade_view"] = {}
    for name, (a, b) in periods.items():
        part = closed_daily
        if a:
            part = part[part.index >= a]
        if b:
            part = part[part.index < b]
        if len(part) >= 30:
            res["periods_closed_trade_view"][name] = stats(part)
    for y, part in daily.groupby(daily.index.year):
        res["years"][int(y)] = stats(part)
    m = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    res["months_recent"] = {str(k): float(v) for k, v in m.iloc[-24:].items()}
    tag = args.tag or f"{args.market}_x{args.slip_mult:g}" + ("_nocap" if args.no_cap else "")
    out = S.OUT / f"portfolio_{tag}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    pd.DataFrame({"ret": daily, "ret_closed": closed_daily}).to_parquet(S.OUT / f"portfolio_daily_{tag}.parquet")
    log.info("leverage %.2f, trades %d (taken %d, cut by the kill switch %d)", lev, len(T), taken.sum(), killed.sum())
    if args.write_strategy:
        universe = None
        symbols = syms
        if member is not None:
            # the bot rebuilds this list every day the same way; today's members are only a starting point
            universe = {"top_n": args.top_n, "min_adv": args.min_adv, "min_age_days": args.min_age_days}
            last = member.iloc[-1]
            symbols = sorted(last[last].index)
        strat = {"note": "written by coinbot.research.portfolio; read by coinbot.live.rulebot",
                 "leverage": lev, "risk": asdict(risk), "symbols": symbols, "universe": universe,
                 "filters": [x for x in args.filter.split(",") if x], "vol_size": bool(args.vol_size),
                 "slots": [{"tf_min": sl["tf_min"], "side": sl["side"], "share": sl["share"],
                            "rule": asdict(rules[sl["rule"]]), "key": sl["rule"]} for sl in slots],
                 "backtest": res["periods"]}
        path = Path(args.strategy_out) if args.strategy_out else ROOT / "config" / "rules_strategy.json"
        path.write_text(json.dumps(strat, indent=1, ensure_ascii=False))
        log.info("strategy written to %s", path)
    for name, st in res["periods"].items():
        log.info("%-7s CAGR %6.1f%%  Sharpe %5.2f  pos-days %4.1f%%  worst day %5.2f%%  worst month %5.2f%%  "
                 "pos-months %4.0f%%  MDD %5.1f%%", name, 100 * st["cagr"], st["sharpe"], 100 * st["pos_days_traded"],
                 100 * st["worst_day"], 100 * st["worst_month"], 100 * st["pos_months"], 100 * st["max_drawdown"])


if __name__ == "__main__":
    main()

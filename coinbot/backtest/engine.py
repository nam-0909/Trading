"""Portfolio backtest of model signals on USDⓈ-M perpetual-style trading.

Costs and mechanics modelled:
  * entry at the signal bar's close plus slippage; taker fee on entry and exit
  * take-profit / stop-loss at k*ATR from entry, checked on every later bar's
    high/low; if both are touched inside one bar the stop is assumed first;
    if a bar opens beyond the stop, the fill is at that open (gap risk)
  * time exit after `horizon` bars
  * funding: actual 8-hourly funding rates where downloaded, otherwise 0.01%
    per 8h; longs pay positive funding, shorts receive it
  * risk-based sizing (lose `risk_per_trade` of equity at the stop), capped per
    position and by total gross leverage; one position per coin
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from numba import njit

from coinbot.data.store import load_bars, load_funding

HOURS = {"15m": 0.25, "1h": 1, "4h": 4, "1d": 24}


@dataclass
class BTConfig:
    tf: str = "1h"
    k_tp: float = 2.0
    k_sl: float = 2.0
    horizon: int = 24
    threshold: float = 0.15          # trade when p_up - p_dn > thr (long) or < -thr (short)
    allow_short: bool = True
    fee: float = 0.0005              # taker, per side (Binance USDⓈ-M default tier)
    slippage: float = 0.0003         # per side
    default_funding_8h: float = 0.0001
    risk_per_trade: float = 0.01
    max_pos_leverage: float = 1.0    # notional of one position / equity
    max_gross_leverage: float = 3.0
    max_positions: int = 6
    min_adv: float = 20e6            # USD/day traded, trailing 30 days
    symbols: tuple[str, ...] | None = None
    start: str | None = None
    end: str | None = None
    initial_equity: float = 10_000.0

    def to_dict(self):
        return asdict(self)


@njit(cache=True)
def _simulate_exit(open_, high, low, close, i, direction, tp_px, sl_px, horizon, gap_after=None):
    """Returns (exit_index, exit_price, reason) reason: 1 tp, -1 sl, 0 time, 2 trading halt.

    gap_after[k] marks a hole in the data after bar k (delisting, halt, relaunch): the
    position is closed at that bar's close instead of jumping across the hole."""
    n = close.shape[0]
    last = min(n - 1, i + horizon)
    for j in range(i + 1, last + 1):
        if gap_after is not None and gap_after[j - 1]:
            return j - 1, close[j - 1], 2
        if direction > 0:
            if open_[j] <= sl_px:
                return j, open_[j], -1
            if low[j] <= sl_px:
                return j, sl_px, -1
            if open_[j] >= tp_px:
                return j, open_[j], 1
            if high[j] >= tp_px:
                return j, tp_px, 1
        else:
            if open_[j] >= sl_px:
                return j, open_[j], -1
            if high[j] >= sl_px:
                return j, sl_px, -1
            if open_[j] <= tp_px:
                return j, open_[j], 1
            if low[j] <= tp_px:
                return j, tp_px, 1
    return last, close[last], 0


@njit(cache=True)
def _simulate_batch(open_, high, low, close, idx, direction, natr, k_tp, k_sl, slip, horizon, gap_after):
    m = idx.shape[0]
    exit_i = np.empty(m, dtype=np.int64)
    entry_px = np.empty(m)
    exit_px = np.empty(m)
    reason = np.empty(m, dtype=np.int64)
    for q in range(m):
        i = idx[q]
        d = direction[q]
        e = close[i] * (1 + d * slip)
        tp = e * np.exp(d * k_tp * natr[q])
        sl = e * np.exp(-d * k_sl * natr[q])
        j, px, r = _simulate_exit(open_, high, low, close, i, d, tp, sl, horizon, gap_after)
        exit_i[q] = j
        entry_px[q] = e
        exit_px[q] = px * (1 - d * slip)
        reason[q] = r
    return exit_i, entry_px, exit_px, reason


def trade_outcomes(signals: pd.DataFrame, cfg: BTConfig) -> pd.DataFrame:
    """Per-signal trade result (as a return on notional, after costs)."""
    out = []
    step = pd.Timedelta(hours=HOURS[cfg.tf])
    for sym, g in signals.groupby("symbol", sort=False):
        bars = load_bars(sym, cfg.tf)
        idx = bars.index
        pos = idx.get_indexer(pd.DatetimeIndex(g.time))
        keep = pos >= 0
        g, pos = g[keep], pos[keep]
        if len(g) == 0:
            continue
        o, h, l, c = (bars[x].to_numpy(np.float64) for x in ("open", "high", "low", "close"))
        d = g["dir"].to_numpy(np.int64)
        dt = np.diff(idx.as_unit("ns").asi8)
        gap_after = np.r_[dt > 2 * step.value if cfg.tf != "1d" else dt > 3 * step.value, False]
        ex_i, en_px, ex_px, reason = _simulate_batch(o, h, l, c, pos.astype(np.int64), d,
                                                     g["natr"].to_numpy(np.float64), cfg.k_tp, cfg.k_sl,
                                                     cfg.slippage, cfg.horizon, gap_after)
        t_entry = idx[pos] + step
        t_exit = idx[ex_i] + step
        gross = d * (ex_px / en_px - 1)
        fr = load_funding(sym)
        hours = (t_exit - t_entry).total_seconds().to_numpy() / 3600
        funding = cfg.default_funding_8h * hours / 8
        if fr is not None and len(fr):
            cum = np.r_[0.0, np.cumsum(fr.to_numpy())]
            ft = fr.index.as_unit("ns").asi8
            a = np.searchsorted(ft, t_entry.as_unit("ns").asi8, side="right")
            b = np.searchsorted(ft, t_exit.as_unit("ns").asi8, side="right")
            have = t_entry >= fr.index[0]
            funding = np.where(have, cum[b] - cum[a], funding)
        net = gross - 2 * cfg.fee - d * funding
        res = pd.DataFrame({"symbol": sym, "entry_time": t_entry, "exit_time": t_exit, "dir": d,
                            "edge": g["edge"].to_numpy(), "natr": g["natr"].to_numpy(), "gross": gross,
                            "ret": net, "reason": reason})
        out.append(res[ex_i > pos])
    if not out:
        return pd.DataFrame(columns=["symbol", "entry_time", "exit_time", "dir", "edge", "natr",
                                     "gross", "ret", "reason"])
    return pd.concat(out, ignore_index=True)


def make_signals(pred: pd.DataFrame, cfg: BTConfig) -> pd.DataFrame:
    p = pred
    if cfg.start:
        p = p[p.time >= pd.Timestamp(cfg.start, tz="UTC")]
    if cfg.end:
        p = p[p.time < pd.Timestamp(cfg.end, tz="UTC")]
    if cfg.symbols:
        p = p[p.symbol.isin(cfg.symbols)]
    p = p[p.adv_usd >= cfg.min_adv]
    edge = (p.p_up - p.p_dn).to_numpy()
    d = np.where(edge > cfg.threshold, 1, np.where(edge < -cfg.threshold, -1, 0))
    if not cfg.allow_short:
        d[d < 0] = 0
    s = p.loc[d != 0, ["time", "symbol", "natr"]].copy()
    s["dir"] = d[d != 0]
    s["edge"] = np.abs(edge[d != 0])
    return s.sort_values(["time", "edge"], ascending=[True, False])


def run_portfolio(trades: pd.DataFrame, cfg: BTConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Walk through candidate trades in time order and apply sizing/limits."""
    equity = cfg.initial_equity
    open_heap: list = []          # (exit_time, seq, symbol, notional, ret)
    open_syms: set = set()
    gross = 0.0
    taken = []
    curve_t = [pd.Timestamp(trades.entry_time.min()) if len(trades) else pd.Timestamp.now(tz="UTC")]
    curve_v = [equity]
    seq = 0
    for row in trades.sort_values(["entry_time", "edge"], ascending=[True, False]).itertuples(index=False):
        while open_heap and open_heap[0][0] <= row.entry_time:
            t_exit, _, sym, notional, ret = heapq.heappop(open_heap)
            equity += notional * ret
            gross -= notional
            open_syms.discard(sym)
            curve_t.append(t_exit)
            curve_v.append(equity)
        if equity <= 0:
            break
        if row.symbol in open_syms or len(open_syms) >= cfg.max_positions:
            continue
        sl_dist = cfg.k_sl * row.natr
        notional = min(equity * cfg.risk_per_trade / max(sl_dist, 1e-4), equity * cfg.max_pos_leverage)
        notional = min(notional, equity * cfg.max_gross_leverage - gross)
        if notional <= equity * 0.01:
            continue
        seq += 1
        heapq.heappush(open_heap, (row.exit_time, seq, row.symbol, notional, row.ret))
        open_syms.add(row.symbol)
        gross += notional
        taken.append((row.symbol, row.entry_time, row.exit_time, row.dir, notional, row.ret,
                       notional * row.ret, row.reason))
    while open_heap:
        t_exit, _, sym, notional, ret = heapq.heappop(open_heap)
        equity += notional * ret
        curve_t.append(t_exit)
        curve_v.append(equity)
    tk = pd.DataFrame(taken, columns=["symbol", "entry_time", "exit_time", "dir", "notional", "ret",
                                      "pnl", "reason"])
    curve = pd.Series(curve_v, index=pd.DatetimeIndex(curve_t)).sort_index()
    curve = curve.groupby(level=0).last()
    return tk, curve


def metrics(tk: pd.DataFrame, curve: pd.Series, initial: float) -> dict:
    if tk.empty or len(curve) < 2:
        return {"trades": 0}
    daily = curve.resample("1D").last().ffill()
    rets = daily.pct_change().dropna()
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-9)
    final = curve.iloc[-1]
    peak = curve.cummax()
    dd = (curve / peak - 1).min()
    wins = tk.pnl > 0
    gp, gl = tk.pnl[wins].sum(), -tk.pnl[~wins].sum()
    return {
        "trades": int(len(tk)),
        "trades_per_day": len(tk) / max(1, (curve.index[-1] - curve.index[0]).days),
        "final_equity": float(final),
        "total_return": float(final / initial - 1),
        "cagr": float((final / initial) ** (1 / years) - 1) if final > 0 and years > 0.1 else float("nan"),
        "max_drawdown": float(dd),
        "sharpe": float(rets.mean() / rets.std() * np.sqrt(365)) if rets.std() > 0 else 0.0,
        "win_rate": float(wins.mean()),
        "profit_factor": float(gp / gl) if gl > 0 else float("inf"),
        "avg_ret_per_trade": float(tk.ret.mean()),
        "long_share": float((tk.dir > 0).mean()),
        "tp_share": float((tk.reason == 1).mean()),
        "sl_share": float((tk.reason == -1).mean()),
    }


def yearly(curve: pd.Series) -> pd.Series:
    y = curve.resample("YE").last().ffill()   # a year without trades keeps the equity flat
    first = curve.iloc[0]
    prev = pd.concat([pd.Series([first]), y.iloc[:-1]]).to_numpy()
    return pd.Series(y.to_numpy() / prev - 1, index=y.index.year)


def backtest(pred: pd.DataFrame, cfg: BTConfig, outcomes: pd.DataFrame | None = None) -> dict:
    sig = make_signals(pred, cfg)
    tr = outcomes if outcomes is not None else trade_outcomes(sig, cfg)
    if outcomes is not None:
        tr = tr.merge(sig[["time", "symbol"]].assign(
            entry_time=lambda x: x.time + pd.Timedelta(hours=HOURS[cfg.tf]))[["entry_time", "symbol"]],
            on=["entry_time", "symbol"])
    tk, curve = run_portfolio(tr, cfg)
    m = metrics(tk, curve, cfg.initial_equity)
    return {"metrics": m, "trades": tk, "curve": curve, "config": cfg.to_dict()}

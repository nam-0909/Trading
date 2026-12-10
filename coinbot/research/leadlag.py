"""Does Coinone follow Binance a few seconds late, by enough to scalp it? (plan: data/derived/research_scalp/PLAN.md)

    python -m coinbot.research.leadlag

Leader: Binance BTCUSDT 1-second closes. Follower: Coinone KRW-BTC 1-minute bars. Long only, one position
at a time, whole account. Writes data/derived/research_scalp/leadlag.json.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from coinbot.config import ROOT
from coinbot.data import binance_1s

OUT = ROOT / "data" / "derived" / "research_scalp"
SLIP = 0.0002
SEL = ("2024-01-01", "2025-07-01")
TEST = ("2025-07-01", "2026-12-09")
WINDOWS = [5, 10, 20, 30, 60]
THETAS = [3, 5, 8, 12, 20, 30]
HOLDS = [1, 2, 3, 5]


def frame() -> pd.DataFrame:
    c = pd.read_parquet(ROOT / "data/raw/coinone/1m/BTCUSDT.parquet", columns=["ts", "open", "close", "volume"])
    c = c.sort_values("ts").reset_index(drop=True)
    b = binance_1s.load("2024-01", "2026-12")
    grid = np.arange(b.index[0], b.index[-1] + 1, 1000, dtype=np.int64)
    pb = np.log(b.reindex(grid).ffill().to_numpy())
    t_end = c.ts.to_numpy(np.int64) + 60_000

    def at(ms):                                         # Binance log price at these times (nan outside)
        k = (ms - grid[0]) // 1000
        ok = (k >= 0) & (k < len(pb))
        out = np.full(len(ms), np.nan)
        out[ok] = pb[k[ok]]
        return out

    now = at(t_end - 1000)
    for w in WINDOWS:
        c[f"mom{w}"] = now - at(t_end - 1000 - 1000 * w)
    lc = np.log(c.close.to_numpy())
    c["gap"] = (now - at(t_end - 61_000)) - np.r_[np.nan, np.diff(lc)]
    return c


def trades(c: pd.DataFrame, sig: np.ndarray, h: int, fee: float = 0.0, entry: str = "next_open") -> pd.DataFrame:
    ts = c.ts.to_numpy(np.int64)
    o, cl, v = c.open.to_numpy(), c.close.to_numpy(), c.volume.to_numpy()
    n = len(c)
    rows, nxt = [], 0
    for i in np.flatnonzero(sig):
        if i < nxt or i + h >= n:
            continue
        if ts[i + h] != ts[i] + h * 60_000:            # a hole in the data: no trade
            continue
        if entry == "next_open":
            if v[i + 1] <= 0:                          # no real trade to buy at
                continue
            px_in = o[i + 1]
        else:
            px_in = cl[i]
        px_in *= 1 + SLIP
        px_out = cl[i + h] * (1 - SLIP)
        rows.append((ts[i] + 60_000, ts[i + h] + 60_000, px_out * (1 - fee) / (px_in * (1 + fee)) - 1))
        nxt = i + h
    return pd.DataFrame(rows, columns=["t_in", "t_out", "ret"])


def stats(tr: pd.DataFrame, a: str, b: str) -> dict:
    lo, hi = pd.Timestamp(a).value // 10**6, pd.Timestamp(b).value // 10**6
    t = tr[(tr.t_in >= lo) & (tr.t_in < hi)]
    days = (hi - lo) / 86_400_000
    if not len(t):
        return {"trades": 0}
    d = t.groupby(pd.to_datetime(t.t_out, unit="ms").dt.floor("D")).ret.apply(lambda r: np.prod(1 + r) - 1)
    d = d.reindex(pd.date_range(pd.Timestamp(a), pd.Timestamp(b) - pd.Timedelta("1D"), freq="D"), fill_value=0.0)
    return {"trades": int(len(t)), "per_day": round(len(t) / days, 1), "mean_bp": round(1e4 * t.ret.mean(), 2),
            "win": round(float((t.ret > 0).mean()), 3), "total_pct": round(100 * (np.prod(1 + t.ret) - 1), 1),
            "pos_days": round(float((d > 0).mean()), 3), "worst_day_pct": round(100 * float(d.min()), 2),
            "best_day_pct": round(100 * float(d.max()), 2)}


def main() -> None:
    c = frame()
    grid = []
    for fam, th, h in itertools.product([f"mom{w}" for w in WINDOWS] + ["gap"], THETAS, HOLDS):
        sig = (c[fam].to_numpy() > th / 1e4)
        tr = trades(c, sig, h)
        s = stats(tr, *SEL)
        grid.append({"signal": fam, "theta_bp": th, "hold_min": h, **{f"sel_{k}": v for k, v in s.items()}})
        print(json.dumps(grid[-1]), flush=True)
    g = pd.DataFrame(grid)
    ok = g[g.sel_per_day >= 10]
    best = ok.sort_values("sel_total_pct", ascending=False).iloc[0] if len(ok) else None
    out = {"plan": "data/derived/research_scalp/PLAN.md", "grid_selection_period": grid}
    if best is not None:
        sig = c[best.signal].to_numpy() > best.theta_bp / 1e4
        h = int(best.hold_min)
        out["chosen"] = {"signal": best.signal, "theta_bp": int(best.theta_bp), "hold_min": h}
        out["chosen_results"] = {
            "selection": stats(trades(c, sig, h), *SEL),
            "test": stats(trades(c, sig, h), *TEST),
            "test_fee_0.02pct": stats(trades(c, sig, h, fee=0.0002), *TEST),
            "test_fee_0.05pct": stats(trades(c, sig, h, fee=0.0005), *TEST),
            "test_optimistic_entry_at_stale_close": stats(trades(c, sig, h, entry="close"), *TEST),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leadlag.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out.get(k) for k in ("chosen", "chosen_results")}, indent=1, default=float))


if __name__ == "__main__":
    main()

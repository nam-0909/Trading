"""Stress the chosen strategy on 2024+ with worse fills and stricter liquidity.

    python -m coinbot.backtest.stress --tf 1d 4h 1h     -> data/bt_stress_<tf>.json
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from coinbot.backtest.engine import BTConfig, make_signals, metrics, run_portfolio, trade_outcomes, yearly
from coinbot.backtest.run import HOLD, MAJORS, period
from coinbot.config import DATA, DERIVED, MODELS

CASES = [
    ("as chosen", {}, None),
    ("slippage 0.10%/side", {"slippage": 0.001}, None),
    ("slippage 0.20%/side", {"slippage": 0.002}, None),
    ("ADV >= $100M", {"min_adv": 100e6}, None),
    ("ADV >= $300M", {"min_adv": 300e6}, None),
    ("majors only", {}, "majors"),
]


def stress(tf: str) -> dict:
    strat = json.loads((MODELS / f"strategy_{tf}.json").read_text())
    pred = pd.read_parquet(DERIVED / "preds" / f"{tf}.parquet")
    pred["time"] = pd.to_datetime(pred.time, utc=True)
    pred = pred[pred.time >= pd.Timestamp(HOLD[0], tz="UTC") - pd.Timedelta(days=40)]
    base = {k: strat[k] for k in ("k_tp", "k_sl", "threshold", "allow_short", "max_positions", "horizon")}
    out = {}
    for name, extra, filt in CASES:
        cfg = BTConfig(tf=tf, **base, **extra)
        sig = make_signals(pred, cfg)
        if filt == "majors" or (filt is None and isinstance(strat.get("symbols"), list)):
            sig = sig[sig.symbol.isin(MAJORS)]
        oc = period(trade_outcomes(sig, cfg), "entry_time", *HOLD)
        tk, curve = run_portfolio(oc, cfg)
        m = metrics(tk, curve, cfg.initial_equity)
        if not m.get("trades"):
            out[name] = {"total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "win_rate": 0.0, "trades": 0}
            continue
        out[name] = {k: float(m[k]) for k in ("total_return", "sharpe", "max_drawdown", "win_rate")}
        out[name]["trades"] = int(m["trades"])
        out[name]["yearly"] = {int(k): float(v) for k, v in yearly(curve).items()}
        print(tf, name, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[name].items()}, flush=True)
    (DATA / f"bt_stress_{tf}.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1d", "4h", "1h"])
    for tf in ap.parse_args().tf:
        stress(tf)


if __name__ == "__main__":
    main()

"""Backtest the walk-forward predictions and pick the bot's settings.

Settings (signal threshold, long/short, number of positions, coin universe,
take-profit / stop-loss) are chosen on 2021-2023 only; 2024-2026 is then run
once with the chosen settings as the final, untouched test.

    python -m coinbot.backtest.run --tf 1h 4h 1d
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from coinbot.analysis.report import _setup_font
from coinbot.backtest.engine import BTConfig, make_signals, metrics, run_portfolio, trade_outcomes, yearly
from coinbot.config import DATA, DERIVED, MODELS, REPORTS
from coinbot.data.store import load_bars
from coinbot.model.dataset import MODEL_CFG

log = logging.getLogger("bt")

SEL = ("2021-01-01", "2024-01-01")
HOLD = ("2024-01-01", None)
MAJORS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT",
          "AVAXUSDT", "LTCUSDT", "TRXUSDT", "BCHUSDT", "DOTUSDT", "NEARUSDT", "UNIUSDT")
TPSL = [(2.0, 2.0), (3.0, 1.5), (1.5, 1.5), (3.0, 2.0)]
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]


def period(df: pd.DataFrame, col: str, a: str | None, b: str | None) -> pd.DataFrame:
    m = np.ones(len(df), bool)
    if a:
        m &= (df[col] >= pd.Timestamp(a, tz="UTC")).to_numpy()
    if b:
        m &= (df[col] < pd.Timestamp(b, tz="UTC")).to_numpy()
    return df[m]


def calibration(pred: pd.DataFrame) -> str:
    p = pred.copy()
    p["edge"] = p.p_up - p.p_dn
    p["bin"] = pd.qcut(p.edge, 10, labels=False, duplicates="drop")
    g = p.groupby("bin").agg(edge=("edge", "mean"), n=("edge", "size"), up=("y_tb", lambda x: (x == 1).mean()),
                             dn=("y_tb", lambda x: (x == -1).mean()))
    lines = ["| 예측 구간(하락 확신 → 상승 확신) | 평균 예측 우위(P상승−P하락) | 실제 상승 비율 | 실제 하락 비율 | 표본 |",
             "|---|---|---|---|---|"]
    for i, r in g.iterrows():
        lines.append(f"| {int(i) + 1} | {r.edge:+.3f} | {100 * r.up:.1f}% | {100 * r.dn:.1f}% | {int(r.n):,} |")
    return "\n".join(lines)


def btc_buy_hold(a: str, b: str | None) -> float:
    c = load_bars("BTCUSDT", "1d").close
    c = c[c.index >= pd.Timestamp(a, tz="UTC")]
    if b:
        c = c[c.index < pd.Timestamp(b, tz="UTC")]
    return float(c.iloc[-1] / c.iloc[0] - 1), c


def run(tf: str) -> dict:
    pred = pd.read_parquet(DERIVED / "preds" / f"{tf}.parquet")
    pred["time"] = pd.to_datetime(pred.time, utc=True)
    horizon = MODEL_CFG[tf]["horizon"]
    log.info("[%s] %d predictions %s .. %s", tf, len(pred), pred.time.min(), pred.time.max())
    base = BTConfig(tf=tf, horizon=horizon, threshold=min(THRESHOLDS))
    sig_all = make_signals(pred, base)
    log.info("[%s] %d candidate signals with |edge| >= %.2f", tf, len(sig_all), base.threshold)
    outcomes = {}
    for k_tp, k_sl in TPSL:
        cfg = BTConfig(tf=tf, horizon=horizon, k_tp=k_tp, k_sl=k_sl)
        outcomes[(k_tp, k_sl)] = trade_outcomes(sig_all, cfg)
        log.info("[%s] outcomes tp=%.1f sl=%.1f: %d trades, mean ret %.4f", tf, k_tp, k_sl,
                 len(outcomes[(k_tp, k_sl)]), outcomes[(k_tp, k_sl)].ret.mean())

    rows = []
    grid = itertools.product(TPSL, THRESHOLDS, (True, False), (3, 6, 10), ("all", "majors"))
    for (k_tp, k_sl), thr, short, maxpos, uni in grid:
        oc = outcomes[(k_tp, k_sl)]
        oc = oc[oc.edge >= thr]
        if not short:
            oc = oc[oc.dir > 0]
        if uni == "majors":
            oc = oc[oc.symbol.isin(MAJORS)]
        cfg = BTConfig(tf=tf, horizon=horizon, k_tp=k_tp, k_sl=k_sl, threshold=thr, allow_short=short,
                       max_positions=maxpos)
        sel = period(oc, "entry_time", *SEL)
        tk, curve = run_portfolio(sel, cfg)
        m = metrics(tk, curve, cfg.initial_equity)
        rows.append({"k_tp": k_tp, "k_sl": k_sl, "threshold": thr, "allow_short": short,
                     "max_positions": maxpos, "universe": uni, **{f"sel_{k}": v for k, v in m.items()}})
    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(DATA / f"bt_grid_{tf}.csv", index=False)
    ok = grid_df[(grid_df.sel_trades >= 150)]
    best = ok.sort_values("sel_sharpe", ascending=False).iloc[0] if len(ok) else grid_df.iloc[0]
    chosen = dict(k_tp=float(best.k_tp), k_sl=float(best.k_sl), threshold=float(best.threshold),
                  allow_short=bool(best.allow_short), max_positions=int(best.max_positions))
    uni = best.universe
    log.info("[%s] chosen on 2021-23: %s universe=%s sharpe=%.2f", tf, chosen, uni, best.sel_sharpe)

    # Final test on 2024+ with the chosen settings, plus the full 2021+ run for context
    oc = outcomes[(chosen["k_tp"], chosen["k_sl"])]
    oc = oc[oc.edge >= chosen["threshold"]]
    if not chosen["allow_short"]:
        oc = oc[oc.dir > 0]
    if uni == "majors":
        oc = oc[oc.symbol.isin(MAJORS)]
    cfg = BTConfig(tf=tf, horizon=horizon, **chosen)
    res = {}
    for name, (a, b) in (("selection_2021_2023", SEL), ("holdout_2024_2026", HOLD),
                         ("all_2021_2026", (SEL[0], None))):
        tk, curve = run_portfolio(period(oc, "entry_time", a, b), cfg)
        m = metrics(tk, curve, cfg.initial_equity)
        bh, _ = btc_buy_hold(a, b)
        res[name] = {"metrics": m, "btc_buy_hold": bh,
                     "yearly": {int(k): float(v) for k, v in yearly(curve).items()} if len(curve) > 1 else {}}
        if name == "holdout_2024_2026":
            tk.to_csv(DATA / f"bt_trades_holdout_{tf}.csv", index=False)
        if name == "all_2021_2026":
            curve.to_csv(DATA / f"bt_curve_{tf}.csv")
            plot_curve(curve, tf, a)
    ladder = []
    hold = period(oc, "entry_time", *HOLD)
    for risk, gross in ((0.005, 2.0), (0.01, 3.0), (0.02, 3.0), (0.03, 4.0), (0.05, 5.0)):
        c2 = BTConfig(tf=tf, horizon=horizon, **chosen, risk_per_trade=risk, max_gross_leverage=gross,
                      max_pos_leverage=gross / 2)
        tk, curve = run_portfolio(hold, c2)
        m = metrics(tk, curve, c2.initial_equity)
        ladder.append({"risk_per_trade": risk, "max_gross_leverage": gross, **m})
    res["risk_ladder_holdout"] = ladder
    strategy = {"tf": tf, "horizon": horizon, **chosen, "universe": uni,
                "symbols": list(MAJORS) if uni == "majors" else None}
    out = {"tf": tf, "strategy": strategy, "results": res, "calibration": calibration(period(pred, "time", *HOLD)),
           "top_grid": grid_df.sort_values("sel_sharpe", ascending=False).head(8).to_dict("records")}
    (DATA / f"bt_result_{tf}.json").write_text(json.dumps(out, indent=1, default=str))
    write_strategy(tf, horizon, chosen, uni, res["holdout_2024_2026"]["metrics"])
    return out


def write_strategy(tf: str, horizon: int, chosen: dict, uni: str, holdout: dict) -> None:
    """The settings the bot loads for this timeframe (coinbot/live/run.py: load_config)."""
    base = BTConfig()
    strat = {"tf": tf, "horizon": horizon, **chosen,
             "symbols": list(MAJORS) if uni == "majors" else "auto",
             "min_adv": base.min_adv, "risk_per_trade": base.risk_per_trade,
             "max_pos_leverage": base.max_pos_leverage, "max_gross_leverage": base.max_gross_leverage,
             "_holdout_2024_2026": {k: holdout.get(k) for k in ("total_return", "cagr", "sharpe",
                                                                 "max_drawdown", "trades", "win_rate")}}
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / f"strategy_{tf}.json").write_text(json.dumps(strat, indent=1, default=float))
    log.info("[%s] bot settings -> %s", tf, MODELS / f"strategy_{tf}.json")


def plot_curve(curve: pd.Series, tf: str, start: str) -> None:
    has_ko = _setup_font()
    _, btc = btc_buy_hold(start, None)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    eq = curve.resample("1D").last().ffill()
    ax.plot(eq.index, eq / eq.iloc[0], color="#257de0", lw=2, label="전략" if has_ko else "strategy")
    ax.plot(btc.index, btc / btc.iloc[0], color="#f47230", lw=2, label="BTC 보유" if has_ko else "BTC buy&hold")
    ax.axvline(pd.Timestamp(HOLD[0], tz="UTC"), color="#999999", lw=1, ls="--")
    ax.text(pd.Timestamp(HOLD[0], tz="UTC"), ax.get_ylim()[1], " 최종 검증 구간 →" if has_ko else " holdout →",
            va="top", fontsize=8, color="#666666")
    ax.set_yscale("log")
    ax.set_ylabel("자산 배수 (로그)" if has_ko else "growth (log)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (REPORTS / "img").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "img" / f"equity_{tf}.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1d", "4h", "1h"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(DATA / "backtest.log")])
    for tf in args.tf:
        run(tf)


if __name__ == "__main__":
    main()

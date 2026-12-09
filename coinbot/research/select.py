"""Pick the five best timeframes from the scan and the rules each of them trades.

    python -m coinbot.research.select            # after coinbot.research.scan

Discipline against overfitting (about 65,000 rule x side x timeframe candidates were tried):
  1. inside each timeframe, rules are chosen on the in-sample period only (2017-2023):
     enough trades, positive in most years, on most coins, with a cost cushion per trade;
  2. a timeframe's "sleeve" is an equal-risk mix of up to 3 such rules from different families;
  3. sleeves are ranked on the validation period (2024-01 .. 2025-06), which they never saw;
     the five picked are spread out (ratio >= 1.5 between timeframes, low correlation);
  4. the test period (2025-07 .. today) is not used here at all: portfolio.py reports it once.

Output: data/derived/research/selection.json and candidates.parquet
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from coinbot.research import evaluate as E
from coinbot.research.scan import OUT

log = logging.getLogger("select")

FILTER = dict(
    min_trades=250,          # in-sample trades over all coins
    min_sharpe=0.8,          # in-sample Sharpe of the daily P&L
    min_year_pos=5 / 7,      # positive in at least 5 of the 7 in-sample years
    min_breadth=0.6,         # positive on at least 60% of the coins with >= 20 trades
    min_mean_bp=6.0,         # average net profit per trade, after costs, in basis points: room for 2x slippage
    min_pos_months=0.55,
)
PER_TF = 3                   # rules per timeframe sleeve
MAX_RULE_CORR = 0.6          # in-sample daily correlation between rules of one sleeve
TF_RATIO = 1.5               # chosen timeframes differ by at least this factor
MAX_TF_CORR = 0.7            # daily correlation between chosen sleeves (IS + VAL)
N_TF = 5


def load(tf: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray] | None:
    s, d = OUT / f"summary_{tf}m.parquet", OUT / f"daily_{tf}m.npz"
    if not (s.exists() and d.exists()):
        return None
    z = np.load(d)
    return pd.read_parquet(s), z["daily"], z["active"]


ALLOW_LIMIT = False           # the bot trades market-order rules only


SIDES: tuple[str, ...] = ("long", "short", "both")      # --sides long: spot accounts (no shorts)


def eligible(df: pd.DataFrame, f: dict = FILTER) -> pd.Series:
    ok = (df.side.isin(SIDES) & (df.IS_trades >= f["min_trades"]) & (df.IS_sharpe >= f["min_sharpe"])
          & (df.IS_year_pos >= f["min_year_pos"]) & (df.IS_breadth >= f["min_breadth"])
          & (df.IS_mean_bp >= f["min_mean_bp"]) & (df.IS_pos_months >= f["min_pos_months"]))
    return ok if ALLOW_LIMIT else ok & (df["mode"] == "market")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def build_sleeve(df: pd.DataFrame, daily: np.ndarray, active: np.ndarray) -> dict | None:
    """Greedy: best in-sample Sharpe first, then the next best from another family that is not
    too correlated with the ones already in. Weights: equal risk on in-sample volatility."""
    is_sl = E.period_slice("IS")
    cand = df[eligible(df)].sort_values("IS_sharpe", ascending=False)
    picked: list[int] = []
    for i, r in cand.iterrows():
        if len(picked) == PER_TF:
            break
        if any(df.family[j] == r.family for j in picked):
            continue
        if any(abs(corr(daily[i, is_sl], daily[j, is_sl])) > MAX_RULE_CORR for j in picked):
            continue
        picked.append(i)
    if not picked:
        return None
    vol = np.array([daily[i, is_sl].std() for i in picked])
    w = (1 / vol) / (1 / vol).sum()
    series = (w[:, None] * daily[picked]).sum(0)
    return {"rows": picked, "weights": w, "series": series}


def sleeve_metrics(series: np.ndarray, active: np.ndarray, cnt: np.ndarray) -> dict:
    out = {}
    s2 = series[None, :]
    c2 = cnt[None, :]
    for p in E.PERIODS:
        m = E.summarize(s2, c2, c2, s2, active, p)
        out[p] = {k: float(v[0]) for k, v in m.items()}
        sl = E.period_slice(p)
        out[p]["vol"] = float(series[sl][active[sl] > 0].std()) if (active[sl] > 0).any() else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_TF)
    for k, v in FILTER.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v,
                        help=f"rule filter (default {v:g}); one coin: lower --min-trades, breadth is 0 or 1")
    ap.add_argument("--sides", default="long,short,both", help="allowed rule sides, e.g. long (spot)")
    args = ap.parse_args()
    FILTER.update({k: getattr(args, k) for k in FILTER})
    global SIDES
    SIDES = tuple(x for x in args.sides.split(",") if x)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tfs = sorted(int(p.stem.split("_")[1][:-1]) for p in OUT.glob("summary_*m.parquet"))
    rows, sleeves = [], {}
    for tf in tfs:
        got = load(tf)
        if got is None:
            continue
        df, daily, active = got
        cnt = np.load(OUT / f"daily_{tf}m.npz")["cnt"]
        n_ok = int(eligible(df).sum())
        sl = build_sleeve(df, daily, active)
        rows.append({"tf_min": tf, "candidates": len(df), "eligible": n_ok})
        if sl is None:
            continue
        sleeve_cnt = cnt[sl["rows"]].sum(0)
        met = sleeve_metrics(sl["series"], active, sleeve_cnt)
        sleeves[tf] = {"rules": [{"rule": df.rule[i], "name": df.name[i], "family": df.family[i], "side": df.side[i],
                                  "mode": df["mode"][i], "weight": float(w), "IS_sharpe": float(df.IS_sharpe[i]),
                                  "IS_mean_bp": float(df.IS_mean_bp[i]), "VAL_sharpe": float(df.VAL_sharpe[i])}
                                 for i, w in zip(sl["rows"], sl["weights"])],
                       "metrics": met, "series": sl["series"], "active": active}
        rows[-1].update({f"{p}_{k}": met[p][k] for p in ("IS", "VAL") for k in ("sharpe", "pos_days", "pos_months",
                                                                                  "mean_bp", "per_day", "worst_day")})
    table = pd.DataFrame(rows)
    table.to_parquet(OUT / "timeframes.parquet")
    log.info("eligible rules per timeframe:\n%s", table[["tf_min", "eligible"]].to_string(index=False))

    # rank timeframes on validation, keep them spread out and not too correlated
    ok = table.dropna(subset=["VAL_sharpe"])
    ok = ok[(ok.VAL_sharpe > 0) & (ok.IS_sharpe > 0)].sort_values("VAL_sharpe", ascending=False)
    lo, hi = E.period_slice("IS").start, E.period_slice("VAL").stop
    chosen: list[int] = []
    for r in ok.itertuples():
        tf = int(r.tf_min)
        if any(max(tf, c) / min(tf, c) < TF_RATIO for c in chosen):
            continue
        if any(abs(corr(sleeves[tf]["series"][lo:hi], sleeves[c]["series"][lo:hi])) > MAX_TF_CORR for c in chosen):
            continue
        chosen.append(tf)
        if len(chosen) == args.n:
            break
    log.info("chosen timeframes: %s", chosen)
    out = {"filter": FILTER, "per_tf": PER_TF, "tf_ratio": TF_RATIO, "max_tf_corr": MAX_TF_CORR,
           "chosen": [{"tf_min": tf, "rules": sleeves[tf]["rules"],
                       "metrics": {p: sleeves[tf]["metrics"][p] for p in ("IS", "VAL")}} for tf in chosen],
           "table": table.replace({np.nan: None}).to_dict("records")}
    (OUT / "selection.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    for tf in chosen:
        m = sleeves[tf]["metrics"]
        log.info("%5dm  IS sharpe %.2f pos-days %.0f%%  |  VAL sharpe %.2f pos-days %.0f%% worst day %.2f%%  | %s", tf,
                 m["IS"]["sharpe"], 100 * m["IS"]["pos_days"], m["VAL"]["sharpe"], 100 * m["VAL"]["pos_days"],
                 100 * m["VAL"]["worst_day"], ", ".join(f"{r['rule']}/{r['side']}" for r in sleeves[tf]["rules"]))


if __name__ == "__main__":
    main()

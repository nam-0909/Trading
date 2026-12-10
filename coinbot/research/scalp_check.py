"""Scalping check: limit-order mean-reversion rules on 1-5 minute bars, long only, at Coinone costs.

    python -m coinbot.research.scalp_check FEE MARKET TFS   e.g. 0 coinone 1,2,3  (one JSON line per rule)
"""
import sys, json
import numpy as np, pandas as pd
from coinbot.research import scan as S
from coinbot.research.rules import LIMIT_TEMPLATES, Rule, conditions
fee = float(sys.argv[1]); market = sys.argv[2]; tfs = [int(x) for x in sys.argv[3].split(",")]
costs = S.Costs(fee_taker=fee, fee_maker=fee, slippage=0.0002, stop_extra=0.0002, funding_8h=0.0)
P = {"IS": ("2017-01-01", "2024-01-01"), "VAL": ("2024-01-01", "2025-07-01"), "TEST": ("2025-07-01", "2027-01-01")}
rules = [Rule(n, fam, p, mode="limit") for n, (_, fam, grid) in LIMIT_TEMPLATES.items() for p in grid]
out = []
for k in tfs:
    x = S.coin_ctx("BTCUSDT", k, market)
    cond = conditions(x)
    for r in rules:
        ei, xi, dr, net, rs = S.run_rule(r, x, cond, k, +1, costs)
        tx = pd.to_datetime(x.t[xi], unit="ms")
        row = {"tf": k, "rule": r.key()}
        for p, (a, b) in P.items():
            m = (tx >= a) & (tx < b)
            if m.sum() < 50: continue
            days = (min(pd.Timestamp(b), tx.max()) - max(pd.Timestamp(a), tx.min())).days or 1
            n = net[m]
            daily = pd.Series(n, index=tx[m]).groupby(tx[m].floor("D")).sum()
            row |= {f"{p}_per_day": round(m.sum() / days, 1), f"{p}_bp": round(1e4 * n.mean(), 2),
                    f"{p}_win": round((n > 0).mean(), 2), f"{p}_sum%": round(100 * n.sum(), 1),
                    f"{p}_pos_days": round((daily > 0).mean(), 2), f"{p}_worst_day%": round(100 * daily.min(), 2)}
        out.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

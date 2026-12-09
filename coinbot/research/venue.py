"""Same trades, Coinone prices: does the edge found on Binance BTCUSDT survive at Coinone KRW-BTC?
Both venues are priced the same way (1m close at the entry and exit times), so only the venue differs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from coinbot.live.rulebot import rule_from_dict
from coinbot.research import bars as B
from coinbot.research.portfolio import coin_trades

ROOT = Path(__file__).resolve().parents[2]
# run: python -m coinbot.research.venue (needs data/raw/coinone/KRW-BTC_1m.parquet)
s = json.load(open(ROOT / "config" / "rules_strategy_coinone.json"))
items = {}
for i, sl in enumerate(s["slots"]):
    items.setdefault(sl["tf_min"], []).append((i, rule_from_dict(sl["rule"]), sl["side"]))
T = np.concatenate([coin_trades(("BTCUSDT", tf, it, "spot", None))[2] for tf, it in items.items()])
days = (T[:, 1].max() - T[:, 1].min()) / 86_400_000
out = {"trades_per_day_all": len(T) / days}
for nm, a, b in (("IS", "2017-01-01", "2024-01-01"), ("VAL", "2024-01-01", "2025-07-01"), ("TEST", "2025-07-01", "2027-01-01")):
    lo, hi = pd.Timestamp(a, tz="UTC").value // 10**6, pd.Timestamp(b, tz="UTC").value // 10**6
    m = (T[:, 1] >= lo) & (T[:, 1] < hi)
    out[f"trades_per_day_{nm}"] = m.sum() / ((min(hi, T[:, 1].max()) - max(lo, T[:, 1].min())) / 86_400_000)
bn = B.kbars("BTCUSDT", 1, "spot")["close"]
bn = pd.Series(bn.to_numpy(), index=bn.index.as_unit("ns").asi8 // 10**6 + 60_000)      # close time
co = pd.read_parquet(ROOT / "data" / "raw" / "coinone" / "KRW-BTC_1m.parquet")
co = pd.Series(co.close.to_numpy(), index=co.ts.to_numpy() + 60_000)
t0 = max(co.index.min(), pd.Timestamp("2024-01-01", tz="UTC").value // 10**6)
m = (T[:, 1] >= t0) & (T[:, 2] <= co.index.max())
X = T[m]
def px(ser, t):
    i = np.searchsorted(ser.index.to_numpy(), t, "right") - 1        # last close at or before t
    return ser.to_numpy()[np.clip(i, 0, None)]
rb = X[:, 3] * (px(bn, X[:, 2]) / px(bn, X[:, 1]) - 1)
rc = X[:, 3] * (px(co, X[:, 2]) / px(co, X[:, 1]) - 1)
cost = 2 * 0.0002
for nm, sel in (("2024.01-2025.06", X[:, 1] < pd.Timestamp("2025-07-01", tz="UTC").value // 10**6),
                ("2025.07-", X[:, 1] >= pd.Timestamp("2025-07-01", tz="UTC").value // 10**6)):
    out[nm] = {"trades": int(sel.sum()), "binance_gross_bp": 1e4 * rb[sel].mean(), "coinone_gross_bp": 1e4 * rc[sel].mean(),
               "diff_bp": 1e4 * (rc[sel] - rb[sel]).mean(), "corr": float(np.corrcoef(rb[sel], rc[sel])[0, 1]),
               "binance_net_bp_after_4bp": 1e4 * (rb[sel].mean() - cost), "coinone_net_bp_after_4bp": 1e4 * (rc[sel].mean() - cost),
               "research_net_bp": 1e4 * X[sel, 4].mean()}
json.dump(out, open(ROOT / "data" / "derived" / "research_coinone" / "venue_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))

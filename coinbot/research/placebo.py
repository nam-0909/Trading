"""Placebo controls for the day filters that passed (reports/traders.md).

Ten filters were tried; by luck alone a useless one improves both 2017-2023 and 2024-mid 2025 about
a quarter of the time. So each filter that passed is compared with filters of the same shape that
carry no idea:
  weekday   every pair of weekdays left out (21 pairs); where does Saturday+Sunday rank?
  cycle     the halving dates moved by 0, 30, 60, ... days around the 4-year cycle; where does the
            real phase rank?
  volsize   the same daily size multipliers shuffled across days (40 draws); does the real order beat them?
Each variant re-targets leverage to the same 2017-2023 volatility, with the strategy's caps.

Run: COINBOT_RESEARCH_OUT=data/derived/research_btc python -m coinbot.research.placebo"""
from __future__ import annotations

import itertools
import json
import logging

import numpy as np
import pandas as pd

from . import bars as B
from . import filters as F
from . import scan as S
from .portfolio import DAY_MS, HOUR_MS, ROOT, Risk, _replay, coin_trades, rule_index, stats

log = logging.getLogger(__name__)


def load():
    sel = json.loads((S.OUT / "selection.json").read_text())
    saved = json.loads((ROOT / "config" / "rules_strategy.json").read_text())
    risk = Risk(**{k: v for k, v in saved["risk"].items() if k in Risk.__dataclass_fields__})
    rules = rule_index()
    inv = np.array([1 / max(sl["metrics"]["IS"]["vol"], 1e-9) for sl in sel["chosen"]])
    sw = inv / inv.sum()
    shares, items = [], {}
    for sleeve, w in zip(sel["chosen"], sw):
        for r in sleeve["rules"]:
            items.setdefault(sleeve["tf_min"], []).append((len(shares), rules[r["rule"]], r["side"]))
            shares.append(float(w * r["weight"]))
    T, first, cl = [], None, None
    for tf, it in items.items():
        _, _, tr, (f0, closes) = coin_trades(("BTCUSDT", tf, it, "spot", None))
        T.append(tr)
        first = f0 if first is None else min(first, f0)
        cl = closes
    T = np.concatenate(T)
    return T, np.array(shares), first, cl, risk


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    T, share, first, cl, risk = load()
    t_in_all = T[:, 1].astype(np.int64)
    h0 = (int(t_in_all.min()) // DAY_MS) * DAY_MS
    nh = ((int((int(T[:, 2].max()) - h0) // HOUR_MS) + 1) // 24 + 1) * 24
    ndays = nh // 24 + 1
    dates = pd.date_range(pd.Timestamp(h0, unit="ms", tz="UTC"), periods=ndays, freq="D")
    close_h = np.full((1, nh), np.nan)
    hi = (cl[:, 0].astype(np.int64) - h0) // HOUR_MS
    ok = (hi >= 0) & (hi < nh)
    close_h[0, hi[ok]] = cl[ok, 1]
    close_h = np.ascontiguousarray(pd.DataFrame(close_h.T).ffill().to_numpy().T)
    ncoins = np.zeros(ndays)
    ncoins[max(0, (first - h0) // DAY_MS):] = 1

    def evaluate(keep, mult=None):
        X = T[keep]
        args = (X[:, 0].astype(np.int64), np.zeros(len(X), np.int64), X[:, 1].astype(np.int64),
                X[:, 2].astype(np.int64), X[:, 3], X[:, 4], X[:, 5], X[:, 6], share, ncoins, close_h, h0, nh)
        one = np.ones(len(X)) if mult is None else mult[keep]
        d1 = pd.Series(_replay(*args, 1.0, 1e9, 1e9, 1e9, risk.pause_days, 1e9, one)[0], index=dates)
        isd = d1[(d1.index >= "2017-01-01") & (d1.index < "2024-01-01")]
        lev = min(risk.max_leverage, risk.target_daily_vol / max(float(isd[isd != 0].std()), 1e-9))
        d = pd.Series(_replay(*args, lev, risk.daily_cap, risk.kill, risk.dd, risk.pause_days, risk.lock, one)[0],
                      index=dates)
        d = d[d.index >= dates[np.flatnonzero(d.to_numpy() != 0)[0]]]
        out = {}
        for name, (a, b) in {"IS": ("2017-01-01", "2024-01-01"), "VAL": ("2024-01-01", "2025-07-01"),
                             "TEST": ("2025-07-01", "2027-01-01")}.items():
            st = stats(d[(d.index >= a) & (d.index < b)])
            out[name] = round(st["sharpe"], 3)
        return out

    base = evaluate(np.ones(len(T), bool))
    log.info("base %s", base)
    res = {"base": base, "weekday": [], "cycle": [], "volsize": []}
    tab0 = F.table()
    allk = np.ones(len(T), bool)
    res["volsize_real"] = evaluate(allk, F.vol_mult(tab0, t_in_all))
    log.info("volsize real %s", res["volsize_real"])
    rng = np.random.default_rng(7)
    vm = tab0["vol_mult"].to_numpy()
    for draw in range(40):
        t2 = tab0.copy()
        t2["vol_mult"] = rng.permutation(vm)
        r = evaluate(allk, F.vol_mult(t2, t_in_all))
        res["volsize"].append({"draw": draw, **r})
        log.info("volsize shuffled %d %s", draw, r)
    wd = pd.to_datetime((t_in_all // DAY_MS) * DAY_MS, unit="ms", utc=True).weekday.to_numpy()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for a, b in itertools.combinations(range(7), 2):
        r = evaluate((wd != a) & (wd != b))
        res["weekday"].append({"drop": f"{names[a]}+{names[b]}", **r})
        log.info("drop %s+%s %s", names[a], names[b], r)
    halv0 = F.HALVINGS
    for shift in range(0, 1460, 30):
        F.HALVINGS = tuple(str((pd.Timestamp(h) + pd.Timedelta(days=shift)).date()) for h in halv0) + \
            tuple(str((pd.Timestamp(h) + pd.Timedelta(days=shift - 1460)).date()) for h in halv0[:1])
        F.HALVINGS = tuple(sorted(F.HALVINGS))
        tab = F.table()
        r = evaluate(F.allowed(tab, ["cycle"], t_in_all, T[:, 3]))
        res["cycle"].append({"shift_days": shift, **r})
        log.info("cycle shift %4d %s", shift, r)
    F.HALVINGS = halv0
    for fam in ("weekday", "cycle", "volsize"):
        df = pd.DataFrame(res[fam])
        both = df[(df.IS > base["IS"]) & (df.VAL > base["VAL"])]
        res[f"{fam}_share_beating_base_in_IS_and_VAL"] = round(len(both) / len(df), 3)
        log.info("%s: %d of %d variants beat the base in both IS and VAL\n%s", fam, len(both), len(df),
                 df.sort_values("VAL", ascending=False).to_string(index=False))
    (S.OUT / "placebo.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

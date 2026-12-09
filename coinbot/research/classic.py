"""Published BTC systems that many traders say they use, tested with the same costs and periods as
the rule search (reports/traders.md):

  vb   Larry Williams volatility breakout (변동성 돌파), very popular among Korean retail bots:
       buy when the price rises k x (yesterday's high - low) above today's open, sell at the day's
       close; k fixed or the 20-day average "noise" (1 - |close-open| / (high-low)). Optional filter:
       yesterday's close above its N-day average. Long only, or long and short (first level touched).
       Entries are found on 1-minute bars; a minute that touches both levels is skipped.
  ichi Ichimoku on daily and 4-hour bars, classic 9/26/52/26 and the crypto 20/60/120/30
       (Josh Olszewicz): long above the cloud with tenkan > kijun and price above its value
       `disp` bars ago, out below the kijun; short the mirror image.

Every result is 1x notional, after taker fee + slippage per side (+ stop slippage on breakout entries)
and funding on longs. Parameters are chosen on 2017-2023 only; 2024-mid 2025 and later are reported.

Run: python -m coinbot.research.classic  (writes <research out>/classic.json and vb_blend.json)"""
from __future__ import annotations

import itertools
import json
import logging

import numba as nb
import numpy as np
import pandas as pd

from . import bars as B
from . import filters as F
from .portfolio import stats
from .scan import COSTS, OUT

log = logging.getLogger(__name__)
DAY_MS = 86_400_000
PERIODS = {"IS": ("2017-01-01", "2024-01-01"), "VAL": ("2024-01-01", "2025-07-01"),
           "TEST": ("2025-07-01", "2027-01-01"), "PRE2017": ("2011-01-01", "2017-01-01")}


def btc_1m() -> pd.DataFrame:
    spot = B.load_1m("BTCUSDT", "spot")
    old = B.load_1m("BTCUSDT", "legacy")
    old = old[old["ts"] < spot["ts"].iloc[0]]
    return pd.concat([old[["ts", "open", "high", "low", "close"]], spot[["ts", "open", "high", "low", "close"]]],
                     ignore_index=True)


@nb.njit(cache=True)
def _first_touch(day, h, l, o, ndays, d0, up, dn):
    """Per day: (minute index, +1/-1) of the first minute that reaches up[d] or dn[d]; 0 if none,
    2 if one minute reaches both (order unknown)."""
    idx = np.full(ndays, -1, np.int64)
    side = np.zeros(ndays, np.int8)
    for i in range(len(day)):
        d = day[i] - d0
        if d < 0 or d >= ndays or side[d] != 0:
            continue
        hu = h[i] >= up[d]
        ld = l[i] <= dn[d]
        if hu and ld:
            side[d] = 2
            idx[d] = i
        elif hu:
            side[d] = 1
            idx[d] = i
        elif ld:
            side[d] = -1
            idx[d] = i
    return idx, side


def vb_returns(m1: pd.DataFrame, daily: pd.DataFrame, k, ma: int, sides: str) -> pd.Series:
    """Daily returns (1x notional) of the volatility breakout."""
    daily = daily.asfreq("D")             # one row per calendar day: the minute scan maps day -> row by offset
    o, h, l, c = (daily[x].to_numpy(np.float64) for x in ("open", "high", "low", "close"))
    rng_prev = np.r_[np.nan, (h - l)[:-1]]
    if k == "noise":
        with np.errstate(divide="ignore", invalid="ignore"):
            noise = 1 - np.abs(c - o) / (h - l)
        kk = np.r_[np.nan, pd.Series(noise).rolling(20).mean().to_numpy()[:-1]]
    else:
        kk = np.full(len(o), float(k))
    up = o + kk * rng_prev
    dn = o - kk * rng_prev
    ok_long = np.ones(len(o), bool)
    ok_short = np.ones(len(o), bool)
    if ma:
        sma = pd.Series(c).rolling(ma).mean().to_numpy()
        prev_c, prev_sma = np.r_[np.nan, c[:-1]], np.r_[np.nan, sma[:-1]]
        ok_long = prev_c > prev_sma
        ok_short = prev_c < prev_sma
    up = np.where(np.isfinite(up) & ok_long, up, np.inf)
    dn = np.where(np.isfinite(dn) & ok_short & (sides == "both"), dn, -np.inf)
    dday = daily.index.as_unit("ns").asi8 // 1_000_000 // DAY_MS
    ts = m1["ts"].to_numpy(np.int64)
    mday = ts // DAY_MS
    idx, side = _first_touch(mday, m1["high"].to_numpy(), m1["low"].to_numpy(), m1["open"].to_numpy(),
                             len(dday), int(dday[0]), up, dn)
    mo = m1["open"].to_numpy()
    ret = np.zeros(len(o))
    entry_cost = COSTS.fee_taker + COSTS.slippage + COSTS.stop_extra
    exit_cost = COSTS.fee_taker + COSTS.slippage
    for d in np.flatnonzero(((side == 1) | (side == -1)) & np.isfinite(c)):
        i = idx[d]
        if side[d] == 1:
            px = max(up[d], mo[i])
            hours = (dday[d] * DAY_MS + DAY_MS - ts[i]) / 3_600_000
            ret[d] = c[d] / px - 1 - entry_cost - exit_cost - COSTS.funding_8h * hours / 8
        else:
            px = min(dn[d], mo[i])
            ret[d] = 1 - c[d] / px - entry_cost - exit_cost
    return pd.Series(ret, index=daily.index)


def ichimoku_returns(bars: pd.DataFrame, tk: int, kj: int, sb: int, disp: int) -> pd.Series:
    """Daily returns (1x notional) of an Ichimoku system on `bars`; a signal at a bar's close trades there."""
    h, l, c = (bars[x].to_numpy(np.float64) for x in ("high", "low", "close"))
    mid = lambda n: (pd.Series(h).rolling(n).max() + pd.Series(l).rolling(n).min()).to_numpy() / 2
    tenkan, kijun, spanb = mid(tk), mid(kj), mid(sb)
    spana = (tenkan + kijun) / 2
    sh = lambda x: np.r_[np.full(disp, np.nan), x[:-disp]]
    a, b = sh(spana), sh(spanb)                    # cloud over bar t, drawn `disp` bars earlier
    top, bot = np.fmax(a, b), np.fmin(a, b)
    past = np.r_[np.full(disp, np.nan), c[:-disp]]
    long_in = (c > top) & (tenkan > kijun) & (c > past)
    short_in = (c < bot) & (tenkan < kijun) & (c < past)
    pos = np.zeros(len(c))
    p = 0
    for t in range(len(c)):
        if p == 1 and c[t] < kijun[t]:
            p = 0
        elif p == -1 and c[t] > kijun[t]:
            p = 0
        if p == 0:
            p = 1 if long_in[t] else (-1 if short_in[t] else 0)
        pos[t] = p
    held = np.r_[0.0, pos[:-1]]                    # position over bar t was set at bar t-1's close
    r = held * (np.r_[np.nan, c[1:] / c[:-1] - 1])
    r[0] = 0.0
    trade = np.abs(pos - np.r_[0.0, pos[:-1]])
    bar_h = (bars.index[1] - bars.index[0]).total_seconds() / 3600
    r = r - trade * (COSTS.fee_taker + COSTS.slippage) - np.where(held > 0, COSTS.funding_8h * bar_h / 8, 0.0)
    s = pd.Series(r, index=bars.index)
    return s.groupby(s.index.floor("D")).apply(lambda x: float(np.prod(1 + x) - 1))


def period_stats(daily: pd.Series) -> dict:
    out = {}
    for name, (a, b) in PERIODS.items():
        part = daily[(daily.index >= a) & (daily.index < b)]
        if len(part) >= 30:
            st = stats(part)
            out[name] = {k: st[k] for k in ("cagr", "sharpe", "worst_day", "max_drawdown", "pos_days_traded",
                                            "pos_months", "worst_month")}
            out[name]["trade_days"] = int((part != 0).sum())
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    daily = F.btc_daily()
    m1 = btc_1m()
    res = {"costs": COSTS.__dict__, "vb": [], "ichimoku": []}
    for k, ma, sides in itertools.product((0.3, 0.4, 0.5, 0.6, 0.7, "noise"), (0, 5, 20), ("long", "both")):
        st = period_stats(vb_returns(m1, daily, k, ma, sides))
        res["vb"].append({"k": k, "ma": ma, "sides": sides, "periods": st})
        log.info("vb k=%s ma=%d %s: %s", k, ma, sides,
                 {p: round(v["sharpe"], 2) for p, v in st.items()})
    del m1
    h4 = pd.concat([B.kbars("BTCUSDT", 240, "legacy").loc[lambda x: x.index < daily.index[daily.index >= "2017-08-17"][0]],
                    B.kbars("BTCUSDT", 240, "spot")])
    for (name, bars), prm in itertools.product((("1d", daily), ("4h", h4)), ((9, 26, 52, 26), (20, 60, 120, 30))):
        st = period_stats(ichimoku_returns(bars, *prm))
        res["ichimoku"].append({"tf": name, "params": prm, "periods": st})
        log.info("ichimoku %s %s: %s", name, prm, {p: round(v["sharpe"], 2) for p, v in st.items()})
    # chosen in-sample: the best 2017-2023 Sharpe of each family
    for fam in ("vb", "ichimoku"):
        best = max(res[fam], key=lambda r: r["periods"].get("IS", {}).get("sharpe", -9))
        res[f"{fam}_chosen_in_sample"] = best
        log.info("%s chosen on 2017-2023: %s", fam, json.dumps(best))
    (OUT / "classic.json").write_text(json.dumps(res, indent=1, default=str))
    blend(daily)


def blend(daily: pd.DataFrame) -> None:
    """The breakout added to the rule strategy at equal in-sample risk (needs the portfolio run
    tagged tr_base). Daily returns are mixed, so the strategy's intraday caps are not re-applied."""
    p = OUT / "portfolio_daily_tr_base.parquet"
    if not p.exists():
        log.info("no %s: blend skipped", p)
        return
    base = pd.read_parquet(p)["ret"]
    base.index = pd.to_datetime(base.index, utc=True)
    m1 = btc_1m()
    P = {k: v for k, v in PERIODS.items() if k != "PRE2017"}
    cut = lambda s, k: s[(s.index >= P[k][0]) & (s.index < P[k][1])]
    out = {}
    for k, ma in ((0.7, 0), (0.5, 5), ("noise", 0)):
        vb = vb_returns(m1, daily, k, ma, "long").reindex(base.index).fillna(0.0)
        s_is, v_is = cut(base, "IS").std(), cut(vb, "IS").std()
        for w in (0.25, 0.5):
            mix = (1 - w) * base / s_is + w * vb / v_is              # risk weights, in-sample
            mix = mix * s_is / cut(mix, "IS").std()                    # same in-sample daily volatility
            out[f"k={k} ma={ma} w={w}"] = {
                q: {"base": round(stats(cut(base, q))["sharpe"], 2), "blend": round(stats(cut(mix, q))["sharpe"], 2),
                    "blend_worst_day": round(stats(cut(mix, q))["worst_day"], 4),
                    "blend_mdd": round(stats(cut(mix, q))["max_drawdown"], 4),
                    "corr": round(float(np.corrcoef(cut(base, q), cut(vb, q))[0, 1]), 3)} for q in P}
            log.info("blend k=%s ma=%s w=%s: %s", k, ma, w, out[f"k={k} ma={ma} w={w}"])
    (OUT / "vb_blend.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

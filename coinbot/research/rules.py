"""Trading-rule templates built from classic indicators, plus mined two-condition rules.

Every rule is symmetric: the short side mirrors the long side. Signals at bar t use only bars <= t.
A rule returns a dict:
    market mode: le, se (entry), lx, sx (exit at close), sl (stop, x ATR), tp (x ATR, 0 = none),
                 hold (max bars, 0 = none)
    limit mode:  lvl_l, lvl_s (resting entry price for the bar, from bars before it),
                 mid_l, mid_s (resting exit price), sl, hold
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from coinbot.research.ind import Ctx


def prev(x):
    return np.r_[np.nan, x[:-1]] if x.dtype.kind == "f" else np.r_[False, x[:-1]]


def cross_up(a, b):
    return (a > b) & (prev(a) <= prev(b))


def cross_dn(a, b):
    return (a < b) & (prev(a) >= prev(b))


def F(n):
    return np.zeros(n, bool)


@dataclass
class Rule:
    name: str
    family: str
    params: dict = field(default_factory=dict)
    mode: str = "market"

    def key(self) -> str:
        p = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({p})"


# ---------------------------------------------------------------- classic templates
def bb_rev(x: Ctx, n, k, sl):
    lo, m, up = x.bb(n, k)
    return dict(le=x.c < lo, se=x.c > up, lx=x.c >= m, sx=x.c <= m, sl=sl, tp=0, hold=3 * n)


def bb_brk(x: Ctx, n, k):
    lo, m, up = x.bb(n, k)
    return dict(le=cross_up(x.c, up), se=cross_dn(x.c, lo), lx=x.c < m, sx=x.c > m, sl=3, tp=0, hold=5 * n)


def ema_x(x: Ctx, f, s, sl):
    a, b = x.ema(f), x.ema(s)
    return dict(le=cross_up(a, b), se=cross_dn(a, b), lx=a < b, sx=a > b, sl=sl, tp=0, hold=0)


def donchian(x: Ctx, n, sl):
    hh, ll = x.hh_prev(n), x.ll_prev(n)
    hx, lxx = x.hh_prev(max(n // 2, 2)), x.ll_prev(max(n // 2, 2))
    return dict(le=x.c > hh, se=x.c < ll, lx=x.c < lxx, sx=x.c > hx, sl=sl, tp=0, hold=0)


def rsi_rev(x: Ctx, n, lo, sl):
    r = x.rsi(n)
    return dict(le=r < lo, se=r > 100 - lo, lx=r > 50, sx=r < 50, sl=sl, tp=0, hold={2: 10, 7: 20, 14: 40}[n])


def rsi2_trend(x: Ctx, lo, sl):
    r, e, s5 = x.rsi(2), x.ema(200), x.sma(5)
    return dict(le=(x.c > e) & (r < lo), se=(x.c < e) & (r > 100 - lo), lx=x.c > s5, sx=x.c < s5,
                sl=sl, tp=0, hold=20)


def macd_x(x: Ctx, trend, sl):
    _, _, hist = x.macd()
    z = np.zeros(x.n)
    le, se = cross_up(hist, z), cross_dn(hist, z)
    if trend:
        e = x.ema(200)
        le, se = le & (x.c > e), se & (x.c < e)
    return dict(le=le, se=se, lx=hist < 0, sx=hist > 0, sl=sl, tp=0, hold=0)


def stoch_rev(x: Ctx, lo):
    k, d = x.stoch()
    return dict(le=(k < lo) & cross_up(k, d), se=(k > 100 - lo) & cross_dn(k, d), lx=k > 80, sx=k < 20,
                sl=3, tp=0, hold=30)


def kelt_brk(x: Ctx, m):
    e, a = x.ema(20), x.atr()
    return dict(le=x.c > e + m * a, se=x.c < e - m * a, lx=x.c < e, sx=x.c > e, sl=3, tp=0, hold=0)


def kelt_rev(x: Ctx, m):
    e, a = x.ema(20), x.atr()
    return dict(le=x.c < e - m * a, se=x.c > e + m * a, lx=x.c > e, sx=x.c < e, sl=3, tp=0, hold=60)


def z_rev(x: Ctx, n, z):
    zz = x.zscore(n)
    return dict(le=zz < -z, se=zz > z, lx=zz > 0, sx=zz < 0, sl=3, tp=0, hold=2 * n)


def tsmom(x: Ctx, n):
    r = x.ret(n)
    return dict(le=(r > 0) & ~(prev(r) > 0), se=(r < 0) & ~(prev(r) < 0), lx=r < 0, sx=r > 0, sl=0, tp=0, hold=0)


def tsmom_thr(x: Ctx, n, z):
    r = x.zret(n)
    return dict(le=r > z, se=r < -z, lx=r < 0, sx=r > 0, sl=3, tp=0, hold=n)


def spike(x: Ctx, m, follow, hold):
    zr, vz = x.zret(1), x.vol_z()
    up, dn = (zr > m) & (vz > 1.5), (zr < -m) & (vz > 1.5)
    le, se = (up, dn) if follow else (dn, up)
    return dict(le=le, se=se, lx=F(x.n), sx=F(x.n), sl=3, tp=0, hold=hold)


def streak_rev(x: Ctx, n):
    s = x.streak()
    return dict(le=s <= -n, se=s >= n, lx=s > 0, sx=s < 0, sl=3, tp=0, hold=10)


def btc_lead(x: Ctx, z, hold):
    b, a = x.btc_zret(1), x.zret(1)
    return dict(le=(b > z) & (a < 0.5 * z), se=(b < -z) & (a > -0.5 * z), lx=F(x.n), sx=F(x.n),
                sl=2, tp=0, hold=hold)


def squeeze(x: Ctx, q):
    lo, m, up = x.bb(20, 2.0)
    w = prev(x.bbw_rank())
    return dict(le=(w < q) & cross_up(x.c, up), se=(w < q) & cross_dn(x.c, lo), lx=x.c < m, sx=x.c > m,
                sl=3, tp=0, hold=100)


def pullback(x: Ctx, lo):
    e50, e200, r = x.ema(50), x.ema(200), x.rsi(14)
    up, dn = (e50 > e200) & (x.c > e200), (e50 < e200) & (x.c < e200)
    return dict(le=up & (r < lo), se=dn & (r > 100 - lo), lx=r > 60, sx=r < 40, sl=3, tp=0, hold=30)


def range_rev(x: Ctx, n):
    p, (adx, _, _) = x.range_pos(n), x.adx()
    calm = adx < 20
    return dict(le=calm & (p < 0.05), se=calm & (p > 0.95), lx=p > 0.5, sx=p < 0.5, sl=3, tp=0, hold=n)


def flow(x: Ctx, th):
    tr, zr = x.taker_ratio(6), x.zret(6)
    return dict(le=(tr > th) & (zr > 1), se=(tr < 1 - th) & (zr < -1), lx=F(x.n), sx=F(x.n), sl=3, tp=0, hold=6)


# ---------------------------------------------------------------- resting-limit (maker) variants
def bb_rev_limit(x: Ctx, n, k):
    lo, m, up = x.bb(n, k)
    return dict(lvl_l=prev(lo), lvl_s=prev(up), mid_l=prev(m), mid_s=prev(m), sl=3, hold=3 * n)


def z_rev_limit(x: Ctx, n, z):
    m, s = x.sma(n), x.std(n)
    return dict(lvl_l=prev(m - z * s), lvl_s=prev(m + z * s), mid_l=prev(m), mid_s=prev(m), sl=3, hold=2 * n)


def kelt_rev_limit(x: Ctx, m):
    e, a = x.ema(20), x.atr()
    return dict(lvl_l=prev(e - m * a), lvl_s=prev(e + m * a), mid_l=prev(e), mid_s=prev(e), sl=3, hold=60)


TEMPLATES = {
    "bb_rev": (bb_rev, "볼린저 되돌림", [dict(n=n, k=k, sl=sl) for n in (20, 50) for k in (2.0, 2.5, 3.0) for sl in (2.5, 5)]),
    "bb_brk": (bb_brk, "볼린저 돌파", [dict(n=n, k=k) for n in (20, 50) for k in (1.5, 2.0, 2.5)]),
    "ema_x": (ema_x, "이평선 교차", [dict(f=f, s=s, sl=sl) for f, s in ((5, 20), (9, 21), (10, 50), (20, 100), (50, 200)) for sl in (0, 3)]),
    "donchian": (donchian, "돈치안 채널 돌파", [dict(n=n, sl=sl) for n in (20, 55, 100, 200) for sl in (0, 3)]),
    "rsi_rev": (rsi_rev, "RSI 과매도/과매수 되돌림", [dict(n=n, lo=lo, sl=3) for n, lo in ((2, 5), (2, 10), (7, 15), (7, 25), (14, 20), (14, 30))]),
    "rsi2_trend": (rsi2_trend, "추세 속 RSI(2) 눌림", [dict(lo=lo, sl=sl) for lo in (5, 10, 20) for sl in (3, 6)]),
    "macd_x": (macd_x, "MACD 교차", [dict(trend=t, sl=sl) for t in (0, 1) for sl in (0, 3)]),
    "stoch_rev": (stoch_rev, "스토캐스틱 반전", [dict(lo=lo) for lo in (10, 20)]),
    "kelt_brk": (kelt_brk, "켈트너 채널 돌파", [dict(m=m) for m in (1.5, 2.0, 3.0)]),
    "kelt_rev": (kelt_rev, "켈트너 채널 되돌림", [dict(m=m) for m in (2.0, 3.0)]),
    "z_rev": (z_rev, "z점수 되돌림", [dict(n=n, z=z) for n in (20, 50, 100) for z in (2.0, 2.5, 3.0)]),
    "tsmom": (tsmom, "시계열 모멘텀(수익률 부호)", [dict(n=n) for n in (12, 24, 48, 96, 192)]),
    "tsmom_thr": (tsmom_thr, "강한 모멘텀 추종", [dict(n=n, z=z) for n in (6, 24, 96) for z in (1.5, 2.5)]),
    "spike": (spike, "거래량 동반 급등락", [dict(m=m, follow=f, hold=hd) for m in (3, 4) for f in (0, 1) for hd in (3, 12)]),
    "streak_rev": (streak_rev, "연속 봉 되돌림", [dict(n=n) for n in (4, 5, 6, 7)]),
    "btc_lead": (btc_lead, "BTC 선행 따라가기", [dict(z=z, hold=hd) for z in (2, 3) for hd in (1, 3, 6)]),
    "squeeze": (squeeze, "볼린저 수축 후 돌파", [dict(q=q) for q in (0.05, 0.1, 0.2)]),
    "pullback": (pullback, "추세 속 눌림목", [dict(lo=lo) for lo in (35, 40)]),
    "range_rev": (range_rev, "횡보장 박스권 되돌림", [dict(n=n) for n in (24, 96)]),
    "flow": (flow, "시장가 매수 우위 추종", [dict(th=th) for th in (0.55, 0.6)]),
}
LIMIT_TEMPLATES = {
    "bb_rev_limit": (bb_rev_limit, "볼린저 되돌림(지정가)", [dict(n=n, k=k) for n in (20, 50) for k in (2.0, 2.5, 3.0)]),
    "z_rev_limit": (z_rev_limit, "z점수 되돌림(지정가)", [dict(n=n, z=z) for n in (20, 50) for z in (2.0, 3.0)]),
    "kelt_rev_limit": (kelt_rev_limit, "켈트너 되돌림(지정가)", [dict(m=m) for m in (2.0, 3.0)]),
}


# ---------------------------------------------------------------- mined two-condition rules
def conditions(x: Ctx) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (long-side condition, mirrored short-side condition)."""
    r14, r2, pb, z50 = x.rsi(14), x.rsi(2), x.pctb(), x.zscore(50)
    e200 = x.ema(200)
    k, _ = x.stoch()
    adx, _, _ = x.adx()
    rp, st = x.range_pos(96), x.streak()
    b1, bt = x.btc_zret(1), x.btc_trend()
    tr6 = x.taker_ratio(6)
    _, _, hist = x.macd()
    hp = prev(hist)
    vz, w = x.vol_z(), x.bbw_rank()
    z1, z6, z24 = x.zret(1), x.zret(6), x.zret(24)
    both = lambda a: (a, a)
    return {
        "RSI14<30": (r14 < 30, r14 > 70),
        "RSI2<10": (r2 < 10, r2 > 90),
        "%B<0": (pb < 0, pb > 1),
        "z50<-2": (z50 < -2, z50 > 2),
        "EMA200아래": (x.c < e200, x.c > e200),
        "EMA200위": (x.c > e200, x.c < e200),
        "1봉급락": (z1 < -2, z1 > 2),
        "24봉급락": (z24 < -2, z24 > 2),
        "6봉급등": (z6 > 2, z6 < -2),
        "거래량급증": both(vz > 2),
        "스토캐스틱<10": (k < 10, k > 90),
        "ADX<20": both(adx < 20),
        "ADX>30": both(adx > 30),
        "96봉바닥": (rp < 0.05, rp > 0.95),
        "4연속하락": (st <= -4, st >= 4),
        "BTC상승봉": (b1 > 1, b1 < -1),
        "BTC추세위": (bt > 0, bt < 0),
        "매수우위": (tr6 > 0.55, tr6 < 0.45),
        "MACD반등": ((hist < 0) & (hist > hp), (hist > 0) & (hist < hp)),
        "밴드수축": both(w < 0.2),
    }


PAIR_HOLDS = (4, 16)


def pair_rules(names: list[str]) -> list[Rule]:
    out = []
    for a, b in itertools.combinations(names, 2):
        if {a, b} == {"EMA200아래", "EMA200위"} or {a, b} == {"ADX<20", "ADX>30"}:
            continue
        for hd in PAIR_HOLDS:
            out.append(Rule("pair", "조합 규칙(발굴)", dict(a=a, b=b, hold=hd)))
    return out


def pair_signals(cond: dict, a: str, b: str, hold: int, n: int):
    la, sa = cond[a]
    lb, sb = cond[b]
    return dict(le=la & lb, se=sa & sb, lx=F(n), sx=F(n), sl=3, tp=0, hold=hold)


def all_rules(cond_names: list[str]) -> list[Rule]:
    rules = [Rule(name, fam, p) for name, (_, fam, grid) in TEMPLATES.items() for p in grid]
    rules += [Rule(name, fam, p, mode="limit") for name, (_, fam, grid) in LIMIT_TEMPLATES.items() for p in grid]
    rules += pair_rules(cond_names)
    return rules


def signals(rule: Rule, x: Ctx, cond: dict | None = None) -> dict:
    if rule.name == "pair":
        return pair_signals(cond, rule.params["a"], rule.params["b"], rule.params["hold"], x.n)
    fn = (LIMIT_TEMPLATES if rule.mode == "limit" else TEMPLATES)[rule.name][0]
    return fn(x, **rule.params)

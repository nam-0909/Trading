"""Candlestick and chart-event patterns as 0/1 (or -1/+1) columns."""
from __future__ import annotations

import numpy as np
import pandas as pd


def candle_patterns(df: pd.DataFrame, ema_fast: pd.Series, ema_slow: pd.Series) -> pd.DataFrame:
    o, h, l, c = df.open, df.high, df.low, df.close
    body = c - o
    absb = body.abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    prior_ret = c.shift(1) / c.shift(6) - 1  # move into the candle
    down_before = prior_ret < 0
    up_before = prior_ret > 0
    o1, c1, h1, l1 = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    o2, c2 = o.shift(2), c.shift(2)
    b1 = c1 - o1
    b2 = c2 - o2

    p = pd.DataFrame(index=df.index)
    p["pat_doji"] = absb <= 0.1 * rng
    p["pat_hammer"] = (lower >= 2 * absb) & (upper <= 0.25 * rng) & down_before
    p["pat_shooting_star"] = (upper >= 2 * absb) & (lower <= 0.25 * rng) & up_before
    p["pat_bull_engulf"] = (b1 < 0) & (body > 0) & (o <= c1) & (c >= o1) & (absb > b1.abs())
    p["pat_bear_engulf"] = (b1 > 0) & (body < 0) & (o >= c1) & (c <= o1) & (absb > b1.abs())
    p["pat_morning_star"] = ((b2 < 0) & (b2.abs() > 0.5 * (h.shift(2) - l.shift(2)))
                             & (b1.abs() < 0.3 * b2.abs()) & (body > 0) & (c > o2 + b2 / 2))
    p["pat_evening_star"] = ((b2 > 0) & (b2.abs() > 0.5 * (h.shift(2) - l.shift(2)))
                             & (b1.abs() < 0.3 * b2.abs()) & (body < 0) & (c < o2 + b2 / 2))
    bull = body > 0
    bear = body < 0
    p["pat_three_soldiers"] = (bull & bull.shift(1, fill_value=False) & bull.shift(2, fill_value=False)
                               & (c > c1) & (c1 > c2) & (upper < 0.3 * rng))
    p["pat_three_crows"] = (bear & bear.shift(1, fill_value=False) & bear.shift(2, fill_value=False)
                            & (c < c1) & (c1 < c2) & (lower < 0.3 * rng))
    p["pat_inside_bar"] = (h < h1) & (l > l1)
    p["pat_outside_bar"] = (h > h1) & (l < l1)
    p["pat_breakout_20"] = c > h.shift(1).rolling(20).max()
    p["pat_breakdown_20"] = c < l.shift(1).rolling(20).min()
    p["pat_golden_cross"] = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
    p["pat_death_cross"] = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))
    p["pat_big_up"] = body > 3 * absb.rolling(50).median()
    p["pat_big_down"] = body < -3 * absb.rolling(50).median()
    return p.fillna(False).astype("int8")

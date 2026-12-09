"""Trade-by-trade simulation of one rule on one coin (numba).

Market mode: a signal seen at the close of bar i is filled at that close. Exits, in this order
on every later bar j:
  1. data gap (exchange halt): out at the first price after the gap (reason 3); a gap longer than
     7 days (delisting / relisting) closes at the last price before it (reason 4)
  2. stop-loss / take-profit inside the bar using its high and low; when both are touched in the
     same bar the stop is assumed first; an open beyond the level fills at the open (reasons -1 / 1)
  3. exit signal at the close (reason 0)
  4. maximum holding time reached, at the close (reason 5)
After any exit the same bar's close may open a new trade.

Limit mode (maker): the entry is a resting limit order at a level computed from bars before j;
it fills only if the price trades THROUGH the level (low < level for a buy), at the level or at
the open if the bar opened beyond it. A same-bar stop after the fill is assumed to hit. The exit
can also be a resting limit at a second level (reason 6, maker fee).
"""
from __future__ import annotations

import numba as nb
import numpy as np

DAY_MS = 86_400_000
LONG_GAP_MS = 7 * DAY_MS


@nb.njit(cache=True)
def simulate(t, o, h, l, c, natr, le, se, lx, sx, sl_k, tp_k, max_hold, gap_ms):
    n = len(c)
    # at most one trade closes per bar; arrays are never reassigned inside the loop (reassigning
    # them makes numba update reference counts on every bar, ~50x slower)
    cap = n + 1
    ei = np.empty(cap, np.int64); xi = np.empty(cap, np.int64)
    dr = np.empty(cap, np.int8); gr = np.empty(cap, np.float64); rs = np.empty(cap, np.int8)
    k = 0
    pos = 0; entry = 0.0; i0 = 0; stop = 0.0; tp = 0.0
    for j in range(n):
        if pos != 0:
            px = -1.0; why = 0
            dt = t[j] - t[j - 1]
            if dt > LONG_GAP_MS:
                px = c[j - 1]; why = 4
            elif dt > gap_ms:
                px = o[j]; why = 3
            if px < 0 and sl_k > 0:
                if pos > 0 and l[j] <= stop:
                    px = min(o[j], stop); why = -1
                elif pos < 0 and h[j] >= stop:
                    px = max(o[j], stop); why = -1
            if px < 0 and tp_k > 0:
                if pos > 0 and h[j] >= tp:
                    px = max(o[j], tp); why = 1
                elif pos < 0 and l[j] <= tp:
                    px = min(o[j], tp); why = 1
            if px < 0:
                if (pos > 0 and lx[j]) or (pos < 0 and sx[j]):
                    px = c[j]; why = 0
                elif max_hold > 0 and j - i0 >= max_hold:
                    px = c[j]; why = 5
            if px > 0:
                ei[k] = i0; xi[k] = j; dr[k] = pos; gr[k] = pos * (px / entry - 1.0); rs[k] = why
                k += 1
                pos = 0
        if pos == 0:
            nt = natr[j]
            if nt > 0 and nt < 1:
                d = 0
                if le[j] and not se[j]:
                    d = 1
                elif se[j] and not le[j]:
                    d = -1
                if d != 0:
                    pos = d; entry = c[j]; i0 = j
                    stop = entry * (1.0 - d * sl_k * nt)
                    tp = entry * (1.0 + d * tp_k * nt)
    return ei[:k].copy(), xi[:k].copy(), dr[:k].copy(), gr[:k].copy(), rs[:k].copy()


@nb.njit(cache=True)
def simulate_limit(t, o, h, l, c, natr, lvl, mid, d, sl_k, max_hold, gap_ms):
    """One direction d (+1 buy the dip at lvl, -1 sell the rip at lvl); exit by limit at mid,
    stop, or max hold. lvl/mid at bar j must be computed from bars <= j-1."""
    n = len(c)
    # at most one trade closes per bar; arrays are never reassigned inside the loop (reassigning
    # them makes numba update reference counts on every bar, ~50x slower)
    cap = n + 1
    ei = np.empty(cap, np.int64); xi = np.empty(cap, np.int64)
    dr = np.empty(cap, np.int8); gr = np.empty(cap, np.float64); rs = np.empty(cap, np.int8)
    k = 0
    pos = 0; entry = 0.0; i0 = 0; stop = 0.0
    for j in range(1, n):
        if pos != 0:
            px = -1.0; why = 0
            dt = t[j] - t[j - 1]
            if dt > LONG_GAP_MS:
                px = c[j - 1]; why = 4
            elif dt > gap_ms:
                px = o[j]; why = 3
            if px < 0 and sl_k > 0:
                if pos > 0 and l[j] <= stop:
                    px = min(o[j], stop); why = -1
                elif pos < 0 and h[j] >= stop:
                    px = max(o[j], stop); why = -1
            if px < 0 and mid[j] == mid[j]:
                if pos > 0 and h[j] > mid[j]:
                    px = max(o[j], mid[j]); why = 6
                elif pos < 0 and l[j] < mid[j]:
                    px = min(o[j], mid[j]); why = 6
            if px < 0 and max_hold > 0 and j - i0 >= max_hold:
                px = c[j]; why = 5
            if px > 0:
                ei[k] = i0; xi[k] = j; dr[k] = pos; gr[k] = pos * (px / entry - 1.0); rs[k] = why
                k += 1
                pos = 0
                continue   # the order for a new entry rests from the next bar
        if pos == 0 and t[j] - t[j - 1] <= gap_ms:
            lv = lvl[j]; nt = natr[j - 1]
            if lv == lv and lv > 0 and nt > 0 and nt < 1:
                filled = (d > 0 and l[j] < lv) or (d < 0 and h[j] > lv)
                if filled:
                    entry = min(o[j], lv) if d > 0 else max(o[j], lv)
                    pos = d; i0 = j
                    stop = entry * (1.0 - d * sl_k * nt)
                    # worst case inside the fill bar: if the bar also reached the stop, it hit
                    if sl_k > 0 and ((d > 0 and l[j] <= stop) or (d < 0 and h[j] >= stop)):
                        ei[k] = j; xi[k] = j; dr[k] = d; gr[k] = d * (stop / entry - 1.0); rs[k] = -1
                        k += 1
                        pos = 0
    return ei[:k].copy(), xi[:k].copy(), dr[:k].copy(), gr[:k].copy(), rs[:k].copy()

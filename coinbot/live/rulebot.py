"""Rule bot: trades the chosen timeframe sleeves on Binance USDⓈ-M futures, or on paper.

    python -m coinbot.live.rulebot run --network paper                   # real prices, simulated fills
    python -m coinbot.live.rulebot run --network testnet                 # Binance futures testnet
    python -m coinbot.live.rulebot run --network live --live             # real money (both flags needed)
    python -m coinbot.live.rulebot replay --start 2026-11-20 --days 2    # history through the same code

Manual control: create state/STOP to stop opening positions, state/FLATTEN to close everything and exit.
State and trade log: state/rulebot_state_<network>.json, state/rulebot_trades_<network>.csv.

How it trades (the same as research/sim.py and research/portfolio.py):
  * coins: with "universe" in the strategy file, every day at 00:00 UTC the top N coins by average
    daily traded value over the previous 30 days (live/universe.py, the same rule as research/universe.py);
    new positions open only on those, positions already open on a coin that dropped out run to their exit
  * when a k-minute bar closes (epoch-aligned), every rule of the k-minute sleeve is evaluated on every
    coin with the research code: same bars, same indicators, same signal functions
  * each (rule, coin, direction) holds at most one virtual position: entry at the bar close; stop and
    take-profit at sl x ATR and tp x ATR; exit on the rule's exit signal or after its maximum holding time
  * stops are checked every minute on the last 1-minute bar's high and low
  * the exchange holds only the net of all virtual positions of a coin: one market order per coin brings
    it to the target, and a wide exchange-side stop (disaster stop) covers the time the bot is down
Risk (the same rules as the portfolio replay):
  * size from the equity at 00:00 UTC, leverage from the strategy file (set for a volatility target)
  * daily cap: after the day's realized loss reaches daily_cap no new position opens until 00:00 UTC
  * kill switch: at `kill` down for the day including open positions, everything is closed
  * profit lock (if set): at `lock` up for the day the same happens, and the day's gain is kept
  * drawdown brake: half size below the peak by dd; pause for pause_days below it by 2 x dd
Day filters and sizing (if the strategy file sets them; research/filters.py, the same code):
  * "filters": once a day, from daily BTC bars up to yesterday and the calendar, whether longs and
    shorts may open today (e.g. "cycle": no shorts 0-540 days after a halving, no longs 540-900 days)
  * "vol_size": each new position is scaled by (1-year median ATR%) / (yesterday's ATR%), 0.5-2
  * until the day's values are known (daily bars could not be fetched) no new position opens
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from coinbot.config import DATA, ROOT, STATE
from coinbot.live.feed import INTERVAL, Feed, binance_fetch, download_recent_1m, replay_fetch
from coinbot.live.universe import BinanceUniverse, FrameUniverse
from coinbot.research import filters as FL
from coinbot.research.ind import Ctx
from coinbot.research.rules import Rule, conditions, signals
from coinbot.research.scan import MIN_BARS

log = logging.getLogger("rulebot")
MIN_MS = 60_000
DAY_MS = 86_400_000
STRATEGY = ROOT / "config" / "rules_strategy.json"


# ---------------------------------------------------------------- strategy
@dataclass
class Slot:
    idx: int
    tf: int
    rule: Rule
    side: str          # long / short / both
    share: float       # fraction of equity for this rule over all coins, before leverage


@dataclass
class Risk:
    daily_cap: float = 0.01
    dd: float = 0.05
    pause_days: int = 3
    kill: float = 0.02              # kill switch: day down this much including open positions
    lock: float = 1e9               # profit lock: day up this much including open positions -> close all and
                                    # keep it, nothing new until 00:00 UTC (off unless the strategy sets it)
    disaster: float = 0.30          # exchange-side stop this far from the price when the net position opens:
                                    # only for when the bot is down; not in the backtest, so wide enough not to
                                    # cut ordinary swings (at 15% it fired on a normal ZEC week in the replay)


@dataclass
class Strategy:
    slots: list[Slot]
    leverage: float
    risk: Risk
    symbols: list[str]                 # fixed coins, or with `universe` only a starting point
    universe: dict | None = None       # {"top_n": 25, ...}: coins picked every day like the research
    filters: list[str] = field(default_factory=list)    # day filters (research/filters.py)
    vol_size: bool = False             # scale new positions by yesterday's volatility

    @property
    def tfs(self) -> list[int]:
        return sorted({s.tf for s in self.slots})


def rule_from_dict(d: dict) -> Rule:
    return Rule(d["name"], d.get("family", ""), dict(d["params"]), d.get("mode", "market"))


def load_strategy(path: Path = STRATEGY) -> Strategy:
    js = json.loads(Path(path).read_text(encoding="utf-8"))
    slots = [Slot(i, int(s["tf_min"]), rule_from_dict(s["rule"]), s["side"], float(s["share"]))
             for i, s in enumerate(js["slots"])]
    for s in slots:
        if s.rule.mode != "market":
            raise ValueError(f"slot {s.idx}: only market-order rules can be traded by the bot")
    risk = Risk(**{k: v for k, v in js.get("risk", {}).items() if k in Risk.__dataclass_fields__})
    filters = list(js.get("filters") or [])
    bad = [f for f in filters if f not in BOT_FILTERS]
    if bad:
        raise ValueError(f"filters the bot cannot compute: {bad} (it can: {', '.join(BOT_FILTERS)})")
    return Strategy(slots, float(js["leverage"]), risk, list(js["symbols"]), js.get("universe"),
                    filters, bool(js.get("vol_size", False)))


# filters that need only daily BTC bars and the calendar (fng and funding need other data: research only)
BOT_FILTERS = tuple(f for f in FL.NAMES if f not in ("fng", "funding"))
DAILY_HISTORY = 1000           # daily bars for the filters (1-year median ATR; SMA200; ADX)


def daily_btc_from(fetch):
    """Daily BTC bars (Binance spot) closed before `day_ms`, through the feed's fetch function."""
    def get(day_ms: int) -> pd.DataFrame:
        df = fetch("BTCUSDT", "1d", day_ms - DAILY_HISTORY * DAY_MS, day_ms - 1, DAILY_HISTORY)
        df = df[df["ts"] < day_ms]
        return pd.DataFrame({c: df[c].to_numpy(np.float64) for c in ("open", "high", "low", "close")},
                            index=pd.to_datetime(df["ts"].to_numpy(np.int64), unit="ms", utc=True))
    return get


# ---------------------------------------------------------------- brokers (net position per coin)
class PaperNet:
    """Fills at the given price plus slippage and taker fee; checks disaster stops on 1m bars."""

    name = "paper"

    def __init__(self, cash: float, fee: float = 0.0005, slip: float = 0.0003):
        self.cash, self.fee, self.slip = cash, fee, slip
        self.qty: dict[str, float] = {}
        self.px: dict[str, float] = {}
        self.stops: dict[str, float] = {}

    def mark(self, symbol: str, o: float, h: float, low: float, c: float) -> None:
        q = self.qty.get(symbol, 0.0)
        lvl = self.stops.get(symbol)
        if q and lvl and ((q > 0 and low <= lvl) or (q < 0 and h >= lvl)):
            px = min(o, lvl) if q > 0 else max(o, lvl)
            log.warning("paper: disaster stop %s at %.6g", symbol, px)
            self._fill(symbol, -q, px)
            self.stops.pop(symbol, None)
        self.px[symbol] = c

    def equity(self) -> float:
        return self.cash + sum(q * self.px.get(s, 0.0) for s, q in self.qty.items())

    def net(self) -> dict[str, float]:
        return {s: q for s, q in self.qty.items() if q}

    def _fill(self, symbol: str, dq: float, px: float) -> float:
        fill = px * (1 + self.slip * np.sign(dq))
        self.cash -= dq * fill + abs(dq) * fill * self.fee
        self.qty[symbol] = self.qty.get(symbol, 0.0) + dq
        if abs(self.qty[symbol]) < 1e-12:
            self.qty[symbol] = 0.0
        return fill

    def trade(self, symbol: str, dq: float, px: float) -> float:
        """Returns the signed quantity actually traded."""
        self._fill(symbol, dq, px)
        return dq

    def protect(self, symbol: str, net_qty: float, level: float | None) -> None:
        if net_qty == 0 or level is None:
            self.stops.pop(symbol, None)
        else:
            self.stops[symbol] = level

    def book(self) -> dict:
        return {"cash": self.cash, "qty": self.qty, "px": self.px, "stops": self.stops}

    def restore(self, b: dict) -> None:
        self.cash, self.qty, self.px, self.stops = b["cash"], b["qty"], b["px"], b.get("stops", {})


class BinanceNet:
    """USDⓈ-M perpetuals, one-way mode, isolated margin; the exchange position is the truth."""

    def __init__(self, client, leverage: int = 5):
        self.c = client
        self.leverage = leverage
        self.name = f"binance-{client.mode}"
        self._prepared: set = set()
        self._pos: dict | None = None

    def mark(self, symbol, o, h, low, c) -> None:
        pass

    def equity(self) -> float:
        b = self.c.balance_usdt()
        return b["balance"] + b["unrealized"]

    def net(self) -> dict[str, float]:
        return {s: p["qty"] for s, p in self.c.positions().items()}

    def _prepare(self, symbol: str) -> None:
        if symbol not in self._prepared:
            self.c.set_margin_type(symbol, "ISOLATED")
            self.c.set_leverage(symbol, self.leverage)
            self._prepared.add(symbol)

    def trade(self, symbol: str, dq: float, px: float) -> float:
        """Returns the signed quantity actually traded (0 when the exchange minimum skipped it)."""
        from coinbot.exchange.binance_futures import qty_for_notional
        self._prepare(symbol)
        rules = self.c.rules(symbol)
        cur = self.net().get(symbol, 0.0)
        target = cur + dq
        done = 0.0
        # never flip in one order: first reduce (reduce-only), then open the rest
        if cur and (target == 0 or np.sign(target) != np.sign(cur) or abs(target) < abs(cur)):
            red = min(abs(dq), abs(cur))
            q = rules.round_qty(red)
            if q > 0:
                self.c.market_order(symbol, "SELL" if cur > 0 else "BUY", q, reduce_only=True)
                done += float(q) * (-1 if cur > 0 else 1)
            dq = target if np.sign(target) != np.sign(cur) else 0.0
        if dq:
            q = qty_for_notional(rules, abs(dq) * px, px)
            if q > 0:
                self.c.market_order(symbol, "BUY" if dq > 0 else "SELL", q)
                done += float(q) * (1 if dq > 0 else -1)
            else:
                log.debug("%s: order %.6g below the exchange minimum, skipped", symbol, dq)
        return done

    def protect(self, symbol: str, net_qty: float, level: float | None) -> None:
        self.c.cancel_all(symbol)
        if net_qty and level:
            rules = self.c.rules(symbol)
            side = "SELL" if net_qty > 0 else "BUY"
            try:
                self.c.stop_order(symbol, side, "STOP_MARKET", rules.round_price(level))
            except Exception as e:      # the bot's own stops still work; log loudly
                log.error("%s: disaster stop not placed: %s", symbol, e)

    def book(self) -> dict:
        return {}

    def restore(self, b: dict) -> None:
        pass


class CoinoneNet:
    """Coinone KRW spot, one coin (BTC): long or flat, never short, never borrowed; the account is the truth.

    Signals, sizes and equity stay in BTCUSDT terms like the research: equity is the account's KRW value
    converted at the ratio of the two BTC prices (Coinone KRW / Binance USDT), quantities are BTC.
    Spot has no liquidation and the strategy stays at or below 1x, so there is no exchange-side stop:
    if the bot is down, the position simply stays open. Use an account that holds nothing else."""

    MIN_KRW = 5000.0                       # Coinone KRW market minimum order amount

    def __init__(self, client, symbol: str = "BTCUSDT", target: str = "BTC", pause: float = 0.5):
        self.c, self.symbol, self.target, self.pause = client, symbol, target, pause
        self.name = "coinone"
        self.px_usdt: float | None = None
        self._bal: dict | None = None          # last balances read (for the second-by-second checks)
        self._ratio_last = 1.0

    def _balances(self) -> dict:
        self._bal = self.c.balances()
        return self._bal

    def mark(self, symbol, o, h, low, c) -> None:
        if symbol == self.symbol:
            self.px_usdt = c

    def _ratio(self) -> float:
        if not self.px_usdt:
            raise RuntimeError("no BTCUSDT price yet")
        return self.px_usdt / self.c.ticker(self.target)["last"]       # USDT per KRW

    def equity(self) -> float:
        b = self._balances()
        last = self.c.ticker(self.target)["last"]
        self._ratio_last = self._ratio()
        return (b.get("KRW", 0.0) + b.get(self.target, 0.0) * last) * self._ratio_last

    def equity_at(self, px: dict) -> float:
        """No API call: balances from the last read, valued at px[symbol] (same units as the signals)."""
        b = self._bal if self._bal is not None else self._balances()
        p = px.get(self.symbol)
        if not p:
            return self.equity()
        return b.get("KRW", 0.0) * self._ratio_last + b.get(self.target, 0.0) * p

    def net(self) -> dict[str, float]:
        q = self._balances().get(self.target, 0.0)
        last = self.c.ticker(self.target)["last"]
        return {self.symbol: q} if q * last >= self.MIN_KRW else {}       # dust cannot be sold

    def trade(self, symbol: str, dq: float, px: float) -> float:
        """Returns the BTC actually bought (+) or sold (-); 0 when below the minimum or nothing to sell."""
        if symbol != self.symbol:
            log.error("coinone: %s is not traded here", symbol)
            return 0.0
        b, t = self.c.balances(), self.c.ticker(self.target)
        have = b.get(self.target, 0.0)
        if dq > 0:
            krw = min(dq * t["ask"], b.get("KRW", 0.0) * 0.998)
            if krw < self.MIN_KRW:
                log.info("coinone: buy %.0f KRW below the minimum or no cash, skipped", krw)
                return 0.0
            self.c.market_buy(self.target, krw)
        else:
            q = np.floor(min(-dq, have) * 1e8) / 1e8                     # never sell more than held: no shorts
            if q * t["bid"] < self.MIN_KRW:
                return 0.0
            self.c.market_sell(self.target, q)
        time.sleep(self.pause)
        return self._balances().get(self.target, 0.0) - have

    def protect(self, symbol: str, net_qty: float, level: float | None) -> None:
        pass

    def book(self) -> dict:
        return {}

    def restore(self, b: dict) -> None:
        pass


# ---------------------------------------------------------------- the bot
@dataclass
class VPos:
    slot: int
    symbol: str
    d: int
    qty: float
    entry: float
    stop: float          # 0 = none
    tp: float            # 0 = none
    hold: int            # max bars, 0 = none
    held: int = 0
    opened: int = 0      # ms

    @property
    def key(self) -> str:
        return f"{self.slot}|{self.symbol}|{self.d}"


@dataclass
class BotState:
    day: int = -1
    day_start: float = 0.0
    day_real: float = 0.0
    real_eq: float = 0.0          # equity counted from closed virtual trades (drives the brake)
    peak: float = 0.0
    paused_until: int = -1        # day index
    recovering: bool = False
    reset_level: float = 0.0
    killed_day: int = -1
    last_ms: int = 0              # the last minute processed (stops are caught up after downtime)
    vpos: dict = field(default_factory=dict)
    sent: dict = field(default_factory=dict)     # net qty per symbol after the bot's last order
    stop_side: dict = field(default_factory=dict)
    members: list = field(default_factory=list)  # coins new positions may open on today (daily universe)
    members_day: int = -1
    gate: dict = field(default_factory=dict)     # today's day filters: {"day", "long", "short", "mult"}
    start_equity: float = 0.0                    # equity when the bot first ran (status report)
    start_ms: int = 0


class RuleBot:
    def __init__(self, strat: Strategy, broker, feed: Feed, state_path: Path | None = None,
                 trades_path: Path | None = None, fee: float = 0.0005, slip: float = 0.0003,
                 min_order: float = 6.0, control_dir: Path | None = None, universe=None, daily=None,
                 days_path: Path | None = None):
        self.s = strat
        self.days_path = days_path            # one row per UTC day: equity at 00:00 UTC (= 09:00 Korean time)
        self.daily = daily                    # callable(day_ms) -> daily BTC bars before that day (day filters)
        self._gate_retry = 0
        self.universe = universe              # callable(day_start_ms) -> coins, or None for strat.symbols
        self._universe_retry = 0
        self.broker = broker
        self.feed = feed
        self.state_path = state_path
        self.trades_path = trades_path
        self.cost = fee + slip
        self.min_order = min_order
        self.control_dir = control_dir        # STOP: no new positions; FLATTEN: close everything and exit
        self.by_tf: dict[int, list[Slot]] = {}
        for sl in strat.slots:
            self.by_tf.setdefault(sl.tf, []).append(sl)
        self.st = BotState()
        self.px: dict[str, float] = {}
        self.closed: list[dict] = []
        if state_path and Path(state_path).exists():
            js = json.loads(Path(state_path).read_text(encoding="utf-8"))
            vp = {k: VPos(**v) for k, v in js.pop("vpos").items()}
            book = js.pop("broker", None)
            self.st = BotState(**js, vpos=vp)
            if book:
                broker.restore(book)

    # ---- persistence and logging
    def save(self) -> None:
        if not self.state_path:
            return
        js = asdict(self.st)
        js["vpos"] = {k: asdict(v) for k, v in self.st.vpos.items()}
        js["broker"] = self.broker.book()
        tmp = Path(self.state_path).with_suffix(".tmp")
        tmp.write_text(json.dumps(js), encoding="utf-8")
        tmp.replace(self.state_path)

    def _log(self, row: dict) -> None:
        self.closed.append(row)
        if not self.trades_path:
            return
        new = not Path(self.trades_path).exists()
        with open(self.trades_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    # ---- day roll and risk
    def _roll_day(self, now_ms: int) -> None:
        day = now_ms // DAY_MS
        if day == self.st.day:
            return
        eq = self.broker.equity()
        if self.st.day < 0:
            self.st.real_eq = self.st.peak = self.st.reset_level = eq
        if not self.st.start_equity:
            self.st.start_equity, self.st.start_ms = eq, now_ms
        self.st.day, self.st.day_start, self.st.day_real = day, eq, 0.0
        if self.days_path:
            last = self.feed.last_minute("BTCUSDT") if "BTCUSDT" in self.feed.symbols else None
            row = {"day": str(pd.Timestamp(day * DAY_MS, unit="ms").date()), "ms": now_ms, "equity": eq,
                   "btc": last[4] if last else self.px.get("BTCUSDT", float("nan")),
                   "open_positions": len(self.st.vpos)}
            new = not Path(self.days_path).exists()
            with open(self.days_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
        log.info("new day %s: equity %.2f, open virtual positions %d", pd.Timestamp(now_ms, unit="ms").date(),
                 eq, len(self.st.vpos))

    def _book_exit(self, v: VPos, px: float, now_ms: int, why: str) -> None:
        gross = v.d * v.qty * (px - v.entry)
        costs = v.qty * (px + v.entry) * self.cost
        pnl = gross - costs
        st = self.st
        st.day_real += pnl
        st.real_eq += pnl
        st.peak = max(st.peak, st.real_eq)
        day = now_ms // DAY_MS
        if st.real_eq < st.peak * (1 - 2 * self.s.risk.dd) and st.paused_until < day:
            st.paused_until = day + self.s.risk.pause_days
            st.peak = st.reset_level = st.real_eq
            st.recovering = True
            log.warning("drawdown brake: trading paused until day %d", st.paused_until)
        if st.recovering and st.real_eq > st.reset_level * (1 + self.s.risk.dd):
            st.recovering = False
        del st.vpos[v.key]
        sl = self.s.slots[v.slot]
        self._log({"time": pd.Timestamp(now_ms, unit="ms", tz="UTC").isoformat(), "symbol": v.symbol,
                   "tf_min": sl.tf, "rule": sl.rule.key(), "dir": v.d, "qty": v.qty, "entry": v.entry,
                   "exit": px, "pnl": pnl, "ret": v.d * (px / v.entry - 1) - 2 * self.cost, "why": why,
                   "opened": pd.Timestamp(v.opened, unit="ms", tz="UTC").isoformat(),
                   "opened_ms": v.opened, "exit_ms": now_ms})

    def _flag(self, name: str) -> bool:
        return bool(self.control_dir) and (Path(self.control_dir) / name).exists()

    def _refresh_gate(self, now_ms: int) -> None:
        """Today's day filters and size multiplier, once per day (retried every 10 minutes on failure)."""
        if not (self.s.filters or self.s.vol_size):
            return
        day = now_ms // DAY_MS
        if self.st.gate.get("day") == day or now_ms < self._gate_retry:
            return
        try:
            if self.daily is None:
                raise RuntimeError("no daily bar source")
            bars = self.daily(day * DAY_MS)
            if len(bars) == 0 or bars.index[-1].value // 1_000_000 != (day - 1) * DAY_MS:
                raise RuntimeError("yesterday's daily bar is not available yet")
            empty = pd.DataFrame({"ts": [], "fng": [], "funding_rate": []})
            tab = FL.table(bars, fng=empty, funding=empty)
            t = np.array([day * DAY_MS])
            g = {"day": day, "long": bool(FL.allowed(tab, self.s.filters, t, np.array([1]))[0]),
                 "short": bool(FL.allowed(tab, self.s.filters, t, np.array([-1]))[0]),
                 "mult": float(FL.vol_mult(tab, t)[0]) if self.s.vol_size else 1.0}
            self.st.gate = g
            if "cycle" in self.s.filters and FL.days_since_last_halving(day * DAY_MS) > 1400:
                log.warning("cycle filter: the last halving listed in research/filters.py is over 1,400 days "
                            "old; add the new halving date there")
            log.info("day filters %s: longs %s, shorts %s, size x%.2f", self.s.filters, g["long"], g["short"],
                     g["mult"])
        except Exception:                           # noqa: BLE001 - no new positions until it works
            log.exception("day filters could not be computed; no new positions, retrying in 10 minutes")
            self._gate_retry = now_ms + 10 * MIN_MS

    def _gate(self, now_ms: int, d: int) -> float:
        """Size multiplier for a new position in direction d today; 0 = not allowed."""
        if not (self.s.filters or self.s.vol_size):
            return 1.0
        g = self.st.gate
        if g.get("day") != now_ms // DAY_MS:
            return 0.0
        if not (g["long"] if d > 0 else g["short"]):
            return 0.0
        return g["mult"]

    def _may_open(self, now_ms: int) -> bool:
        if self._flag("STOP"):
            return False
        st = self.st
        day = now_ms // DAY_MS
        if day <= st.paused_until or st.killed_day == day:
            return False
        return st.day_real > -self.s.risk.daily_cap * st.day_start

    def _size(self) -> float:
        st = self.st
        half = st.recovering or st.real_eq < st.peak * (1 - self.s.risk.dd)
        return st.day_start * self.s.leverage / max(len(self._members()), 1) * (0.5 if half else 1.0)

    # ---- which coins
    def _members(self) -> list[str]:
        """Coins a new position may open on (today's universe, or the fixed list)."""
        return self.st.members if self.universe is not None else self.s.symbols

    def _active(self) -> list[str]:
        """Coins to watch: today's members plus any coin a virtual position is still open on."""
        return list(dict.fromkeys(self._members() + sorted({v.symbol for v in self.st.vpos.values()})))

    def _refresh_universe(self, now_ms: int) -> None:
        day = now_ms // DAY_MS
        if self.universe is not None and self.st.members_day != day and now_ms >= self._universe_retry:
            try:
                got = list(self.universe(day * DAY_MS))
            except Exception:                       # noqa: BLE001 - keep yesterday's coins, retry in 10 min
                log.exception("universe update failed; keeping the previous coins for now")
                got = []
                self._universe_retry = now_ms + 10 * MIN_MS
            if got:
                self.st.members, self.st.members_day = got, day
        self.feed.set_symbols(self._active() + ["BTCUSDT"], now_ms)

    # ---- one step per closed minute
    def step(self, now_ms: int) -> None:
        self.feed.update(now_ms)
        self._roll_day(now_ms)
        self._refresh_universe(now_ms)
        self._refresh_gate(now_ms)
        # every 1m bar since the last processed minute (one bar normally; more after downtime)
        since = self.st.last_ms if self.st.last_ms else now_ms - MIN_MS
        since = max(since, now_ms - 1000 * MIN_MS)
        mins = {}
        for sym in self._active():
            rows = self.feed.minutes(sym, since)
            if len(rows):
                mins[sym] = rows
                for r in rows:
                    self.broker.mark(sym, r[1], r[2], r[3], r[4])
                self.px[sym] = float(rows[-1, 4])
        # 1) stops / take-profits of positions opened before these minutes (research: stop before tp)
        for v in list(self.st.vpos.values()):
            rows = mins.get(v.symbol)
            if rows is None:
                continue
            for ts, o, h, low, _c in rows:
                if ts < v.opened:
                    continue
                t_exit = int(ts) + MIN_MS
                if v.stop and ((v.d > 0 and low <= v.stop) or (v.d < 0 and h >= v.stop)):
                    self._book_exit(v, min(o, v.stop) if v.d > 0 else max(o, v.stop), t_exit, "stop")
                    break
                if v.tp and ((v.d > 0 and h >= v.tp) or (v.d < 0 and low <= v.tp)):
                    self._book_exit(v, max(o, v.tp) if v.d > 0 else min(o, v.tp), t_exit, "take-profit")
                    break
        self.st.last_ms = now_ms
        # 2) bar closes
        for tf, slots in self.by_tf.items():
            if now_ms % (tf * MIN_MS) == 0:
                self._on_bar(tf, slots, now_ms)
        # 3) kill switch / profit lock on marked equity
        self._risk_exits(now_ms)
        if self._flag("FLATTEN"):
            for v in list(self.st.vpos.values()):
                self._book_exit(v, self.px.get(v.symbol, v.entry), now_ms, "flatten")
        # 4) exchange to target
        self._rebalance(now_ms)
        self.save()
        if self._flag("FLATTEN"):
            raise SystemExit("FLATTEN: all positions closed, bot stopped")

    def _risk_exits(self, now_ms: int, px: dict | None = None) -> bool:
        """Daily kill switch / profit lock on marked equity: closes every virtual position until 00:00 UTC."""
        if self.st.killed_day == self.st.day:
            return False
        eq = self.broker.equity() if px is None else self._equity_at(px)
        why = None
        if eq < self.st.day_start * (1 - self.s.risk.kill):
            why = "kill switch"
        elif eq > self.st.day_start * (1 + self.s.risk.lock):
            why = "profit lock"
        if not why:
            return False
        log.warning("%s: equity %.2f vs day start %.2f, closing everything until 00:00 UTC",
                    why, eq, self.st.day_start)
        px = px or self.px
        for v in list(self.st.vpos.values()):
            self._book_exit(v, px.get(v.symbol, v.entry), now_ms, why)
        self.st.killed_day = self.st.day
        return True

    def _equity_at(self, px: dict) -> float:
        """Equity at these prices without asking the exchange (real accounts: balances from the last step)."""
        at = getattr(self.broker, "equity_at", None)
        return at(px) if at else self.broker.equity()

    def tick(self, now_ms: int, symbol: str, last: float, bid: float, ask: float) -> bool:
        """Second-by-second check between minute steps, on the exchange's live prices: stops, take-profits
        and the daily kill switch / profit lock act at once instead of at the next minute. Entries and
        rule exits still happen only at bar closes, as in the research. A level counts as reached when
        the last trade crosses it (bars are made of trades); the exit is booked at the price a market
        order gets (the bid when selling). The minute step still checks the 1m bar afterwards, so a
        level crossed between two readings is never missed. Returns True when something was closed."""
        if not any(v.symbol == symbol for v in self.st.vpos.values()):
            return False
        self.broker.mark(symbol, last, last, last, last)
        out = {symbol: bid}                          # long-only in practice; shorts would buy at the ask
        closed = False
        for v in list(self.st.vpos.values()):
            if v.symbol != symbol or now_ms <= v.opened:
                continue
            px = bid if v.d > 0 else ask
            if v.stop and ((v.d > 0 and last <= v.stop) or (v.d < 0 and last >= v.stop)):
                self._book_exit(v, px, now_ms, "stop")
                closed = True
            elif v.tp and ((v.d > 0 and last >= v.tp) or (v.d < 0 and last <= v.tp)):
                self._book_exit(v, px, now_ms, "take-profit")
                closed = True
        if any(v.symbol == symbol for v in self.st.vpos.values()):
            closed = self._risk_exits(now_ms, {**self.px, **out}) or closed
        if closed:
            keep = self.px.get(symbol)
            self.px[symbol] = bid
            self._rebalance(now_ms)
            self.px[symbol] = keep or last
            self.save()
        return closed

    def _on_bar(self, tf: int, slots: list[Slot], now_ms: int) -> None:
        btc = self.feed.bars("BTCUSDT", tf)
        btc = btc[["open", "high", "low", "close"]] if len(btc) else None
        may_open = self._may_open(now_ms)
        size = self._size()
        members = set(self._members())
        for sym in self._active():
            bars = self.feed.bars(sym, tf)
            if len(bars) < MIN_BARS or bars.index[-1].value // 1_000_000 + tf * MIN_MS != now_ms:
                continue                               # stale or too little history: no decision
            x = Ctx(bars, tf * MIN_MS, None if sym == "BTCUSDT" else btc)
            cond = conditions(x)
            j = x.n - 1
            c, nt = float(x.c[j]), float(x.natr()[j])
            for sl in slots:
                s = signals(sl.rule, x, cond)
                dirs = (1, -1) if sl.side == "both" else ((1,) if sl.side == "long" else (-1,))
                for d in dirs:
                    key = f"{sl.idx}|{sym}|{d}"
                    v = self.st.vpos.get(key)
                    if v is not None:
                        v.held += 1
                        ex = bool(s["lx"][j]) if d > 0 else bool(s["sx"][j])
                        if ex:
                            self._book_exit(v, c, now_ms, "signal")
                        elif int(s["hold"]) > 0 and v.held >= int(s["hold"]):
                            self._book_exit(v, c, now_ms, "max hold")
                    if key in self.st.vpos or not may_open or sym not in members or not (0 < nt < 1):
                        continue
                    go = bool(s["le"][j]) if d > 0 else bool(s["se"][j])
                    if not go:
                        continue
                    mult = self._gate(now_ms, d)
                    if mult <= 0:
                        continue
                    qty = size * sl.share / c * mult
                    slk, tpk = float(s["sl"]), float(s["tp"])
                    self.st.vpos[key] = VPos(sl.idx, sym, d, qty, c,
                                             c * (1 - d * slk * nt) if slk > 0 else 0.0,
                                             c * (1 + d * tpk * nt) if tpk > 0 else 0.0,
                                             int(s["hold"]), 0, now_ms)

    def _rebalance(self, now_ms: int) -> None:
        target: dict[str, float] = {}
        for v in self.st.vpos.values():
            target[v.symbol] = target.get(v.symbol, 0.0) + v.d * v.qty
        cur = self.broker.net()
        for sym in set(target) | set(cur) | set(self.st.sent):
            px = self.px.get(sym)
            if not px:
                continue
            t, c = target.get(sym, 0.0), cur.get(sym, 0.0)
            sent = self.st.sent.get(sym, 0.0)
            if c == 0 and sent != 0 and t != 0 and abs(sent) * px >= self.min_order:
                # the exchange closed it (disaster stop or liquidation): drop the virtual positions
                log.warning("%s: position closed outside the bot; dropping its virtual positions", sym)
                for v in [v for v in self.st.vpos.values() if v.symbol == sym]:
                    self._book_exit(v, px, now_ms, "closed by exchange")
                t = 0.0
            dq = t - c
            if abs(dq) * px < self.min_order and not (t == 0 and c != 0):
                continue
            done = self.broker.trade(sym, dq, px)
            # remember the position we actually hold: an order the exchange minimum skipped
            # must not later look like a position the exchange closed
            held = c + done
            self.st.sent[sym] = held
            side = int(np.sign(held))                     # the disaster stop follows the real position
            if side != self.st.stop_side.get(sym, 0):
                self.broker.protect(sym, held, px * (1 - side * self.s.risk.disaster) if side else None)
                self.st.stop_side[sym] = side


# ---------------------------------------------------------------- entry points
def make_feed(strat: Strategy, fetch, pause: float = 0.0) -> Feed:
    # with a daily universe the bot adds the day's coins itself
    syms = list(dict.fromkeys((strat.symbols if not strat.universe else []) + ["BTCUSDT"]))
    return Feed(fetch, syms, strat.tfs, pause=pause)


def research_universe(strat: Strategy) -> FrameUniverse:
    """The research membership (all spot coins, from the local 1h archive) for replays."""
    from coinbot.research import bars as B
    from coinbot.research.universe import membership
    u = strat.universe or {}
    return FrameUniverse(membership(B.available("spot1h"), "spot1h", int(u.get("top_n", 25)),
                                    float(u.get("min_adv", 0.0)), int(u.get("min_age_days", 0))))


def replay(strat: Strategy, start: str, days: float, cash: float = 10_000.0, symbols: list[str] | None = None,
           state_dir: Path | None = None, universe=None) -> RuleBot:
    if symbols:
        strat = Strategy(strat.slots, strat.leverage, strat.risk, symbols, None, strat.filters, strat.vol_size)
    t0 = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
    t1 = t0 + int(days * DAY_MS)
    if strat.universe and universe is None:
        universe = research_universe(strat)
    if universe is not None:                       # 1m bars for coins outside the 1m archive
        coins = sorted({c for d in range(t0 // DAY_MS, t1 // DAY_MS + 1) for c in universe(d * DAY_MS)})
        download_recent_1m(coins, t0 - DAY_MS, t1)
    fetch = replay_fetch("spot")
    feed = make_feed(strat, fetch)
    fetch.keep = {b: t0 - (feed.need[b] + 10) * b * MIN_MS for b in feed.bases}
    feed.warmup(t0)
    broker = PaperNet(cash)
    bot = RuleBot(strat, broker, feed, None,
                  (state_dir / "rulebot_replay_trades.csv") if state_dir else None, universe=universe,
                  daily=daily_btc_from(fetch))
    for now in range(t0 + MIN_MS, t1 + 1, MIN_MS):
        bot.step(now)
    return bot


def run(network: str, live_flag: bool, cash: float, strategy_path: Path, exchange: str = "binance",
        data: str | None = None, paper_start: str | None = None, tick_sec: float = 1.0) -> None:
    from coinbot.exchange.binance_futures import BinanceFutures
    strat = load_strategy(strategy_path)
    if network == "live" and not live_flag:
        raise SystemExit("network=live trades real money: add --live to confirm")
    if exchange == "coinone":
        if "longonly" not in strat.filters:
            raise SystemExit("Coinone is spot only (no shorts): use a strategy with the longonly filter, "
                             "e.g. --strategy config/rules_strategy_coinone.json")
        if network == "testnet":
            raise SystemExit("Coinone has no testnet: use --network paper, or --network live --live")
        data = data or "coinone"
        ticks = None
        if data == "coinone" and tick_sec > 0:    # live KRW prices between minutes (same units as the signals)
            from coinbot.exchange.coinone import Coinone
            from coinbot.live.ticks import TickReader
            ticks = TickReader(Coinone(timeout=3))
        if data == "coinone":                     # signals from Coinone KRW-BTC: everything in KRW
            from coinbot.live.feed import CoinoneFetch
            client, fetch, min_order = None, CoinoneFetch(), CoinoneNet.MIN_KRW
        else:                                     # signals from Binance BTCUSDT, as in the research
            client = BinanceFutures(mode="live")                        # public prices only, no key
            fetch, min_order = binance_fetch(client), CoinoneNet.MIN_KRW / 1300.0
        if network == "paper":
            broker = PaperNet(cash, fee=0.0)
        else:
            from coinbot.exchange.coinone import Coinone
            from coinbot.live.run import secrets
            sec = secrets()
            if not sec["COINONE_ACCESS_TOKEN"]:
                raise SystemExit("COINONE_ACCESS_TOKEN / COINONE_SECRET_KEY missing (environment or config/secrets.toml)")
            broker = CoinoneNet(Coinone(sec["COINONE_ACCESS_TOKEN"], sec["COINONE_SECRET_KEY"]))
        start_ms = int(pd.Timestamp(paper_start).tz_convert("UTC").value // 1_000_000) if paper_start else None
        run_loop(strat, client, broker, f"coinone_{network}", min_order=min_order, fee=0.0, fetch=fetch,
                 paper_start_ms=start_ms if network == "paper" else None, ticks=ticks, tick_sec=tick_sec)
        return
    if network == "paper":
        client = BinanceFutures(mode="testnet")       # market data only
        broker = PaperNet(cash)
    else:
        from coinbot.live.run import secrets
        sec = secrets()
        if not sec["BINANCE_API_KEY"]:
            raise SystemExit("BINANCE_API_KEY / BINANCE_API_SECRET missing (environment or config/secrets.toml)")
        client = BinanceFutures(sec["BINANCE_API_KEY"], sec["BINANCE_API_SECRET"], mode=network)
        client.sync_time()
        broker = BinanceNet(client)
    if not strat.universe:
        perps = client.perpetuals()
        missing = [s for s in strat.symbols if s not in perps]
        if missing:
            log.warning("not tradable as perpetuals, left out: %s", missing)
            strat = Strategy(strat.slots, strat.leverage, strat.risk, [s for s in strat.symbols if s in perps],
                             None, strat.filters, strat.vol_size)
    run_loop(strat, client, broker, network)


def run_loop(strat: Strategy, client, broker, tag: str, min_order: float = 6.0, fee: float = 0.0005,
             fetch=None, paper_start_ms: int | None = None, ticks=None, tick_sec: float = 1.0) -> None:
    """Paper accounts only: minutes the bot missed (it was off, or the account started at
    paper_start_ms in the past) are first replayed minute by minute on the recorded prices, through
    the same code and only with bars closed at each minute, so the paper record has no holes.
    Real-money accounts never replay: after downtime they only catch up stops on 1m bars."""
    universe = None
    if strat.universe:
        u = strat.universe
        universe = BinanceUniverse(client, int(u.get("top_n", 25)), float(u.get("min_adv", 0.0)),
                                   int(u.get("min_age_days", 0)))
    fetch = fetch or binance_fetch(client)
    feed = make_feed(strat, fetch, pause=0.05)
    now = int(time.time() * 1000) // MIN_MS * MIN_MS
    STATE.mkdir(parents=True, exist_ok=True)
    sp = STATE / f"rulebot_state_{tag}.json"
    t_from = None
    if isinstance(broker, PaperNet):
        last = json.loads(sp.read_text(encoding="utf-8")).get("last_ms", 0) if sp.exists() else 0
        t_from = last if last else paper_start_ms
        if t_from is not None and now - t_from < 2 * MIN_MS:
            t_from = None
    feed.warmup(t_from or now)
    if t_from:
        for b in feed.bases:                           # fetch the gap once; the replay then reads the cache
            for s_ in feed.symbols:
                fetch(s_, INTERVAL[b], t_from - feed.need[b] * b * MIN_MS, now - 1, 10 ** 9)
    bot = RuleBot(strat, broker, feed, sp, STATE / f"rulebot_trades_{tag}.csv",
                  fee=fee, min_order=min_order, control_dir=STATE, universe=universe, daily=daily_btc_from(fetch),
                  days_path=STATE / f"rulebot_days_{tag}.csv")
    if t_from:
        log.info("paper: replaying %d missed minutes on recorded prices", (now - t_from) // MIN_MS)
        for t in range(t_from + MIN_MS, now + 1, MIN_MS):
            bot.step(t)
    log.info("rule bot on %s: %d rules on %s, %s, leverage %.2f", broker.name, len(strat.slots),
             ", ".join(f"{k}m" for k in strat.tfs),
             f"top {strat.universe.get('top_n')} coins by 30-day traded value, picked daily" if strat.universe
             else f"{len(strat.symbols)} coins", strat.leverage)
    if ticks:
        log.info("reading live prices every %.0f s between minute steps (stops, take-profits, daily limits)", tick_sec)
    nxt = (int(time.time() * 1000) // MIN_MS + 1) * MIN_MS
    while True:
        due = nxt + 3000                                  # let the exchange close the bar
        now = time.time() * 1000
        if now >= due:
            try:
                bot.step(nxt)
            except SystemExit:
                raise
            except Exception:
                log.exception("step failed; retrying next minute")
            nxt = (int(time.time() * 1000) // MIN_MS + 1) * MIN_MS
            continue
        if ticks:
            tk = ticks.read()
            if tk:
                try:
                    bot.tick(tk["recv_ms"], "BTCUSDT", tk["last"], tk["bid"], tk["ask"])
                except Exception:
                    log.exception("price check failed; the minute step carries on")
            now = time.time() * 1000
            time.sleep(max(0.0, min(tick_sec - (now / 1000) % tick_sec, (due - now) / 1000)))
        else:
            time.sleep(max(0.0, (due - now) / 1000))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--network", choices=["paper", "testnet", "live"], default="paper")
    r.add_argument("--exchange", choices=["binance", "coinone"], default="binance",
                   help="coinone: KRW spot, long-only (use config/rules_strategy_coinone.json)")
    r.add_argument("--paper-start", default=None,
                   help="paper account start time (e.g. 2026-12-09T11:12Z): with no saved state, the minutes "
                        "since then are replayed first on recorded Coinone prices")
    r.add_argument("--data", choices=["binance", "coinone"], default=None,
                   help="price source for signals (default: coinone with --exchange coinone, else binance); "
                        "with coinone prices are KRW, so --cash is KRW")
    r.add_argument("--live", action="store_true")
    r.add_argument("--tick-sec", type=float, default=1.0,
                   help="Coinone with Coinone prices: read the live price this often (seconds) between minute "
                        "steps for stops, take-profits and daily limits, and record it (0 = off)")
    r.add_argument("--cash", type=float, default=10_000.0, help="paper starting cash")
    r.add_argument("--strategy", default=str(STRATEGY))
    p = sub.add_parser("replay")
    p.add_argument("--start", required=True)
    p.add_argument("--days", type=float, default=1.0)
    p.add_argument("--cash", type=float, default=10_000.0)
    p.add_argument("--symbols", nargs="*")
    p.add_argument("--strategy", default=str(STRATEGY))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "run":
        run(args.network, args.live, args.cash, Path(args.strategy), args.exchange, args.data, args.paper_start,
            args.tick_sec)
    else:
        bot = replay(load_strategy(Path(args.strategy)), args.start, args.days, args.cash, args.symbols, DATA)
        eq = bot.broker.equity()
        log.info("replay done: equity %.2f (start %.2f), closed virtual trades %d, open %d", eq, args.cash,
                 len(bot.closed), len(bot.st.vpos))


if __name__ == "__main__":
    main()

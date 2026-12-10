"""The trading loop.

Once per closed bar it: updates risk limits, closes positions whose time is up,
scores every coin with the model, and opens the strongest signals within the
risk budget. Between bars it watches prices and enforces each position's
stop-loss / take-profit itself (in addition to the exchange-side orders).

Risk controls
  * risk_per_trade: equity lost if a stop is hit (sizing = risk / stop distance)
  * max_pos_leverage / max_gross_leverage: caps on notional per coin / in total
  * daily_loss_limit: no new entries for the rest of the UTC day after this loss
  * max_drawdown_stop: close everything and halt after this drop from the peak
  * a file named STOP in the state directory halts new entries; FLATTEN closes all
"""
from __future__ import annotations

import csv
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from coinbot.features.build import TF_DELTA

log = logging.getLogger("bot")

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT",
                   "LINKUSDT", "AVAXUSDT", "LTCUSDT"]


@dataclass
class BotConfig:
    exchange: str = "paper"          # paper | binance | coinone
    network: str = "testnet"         # binance only: testnet | live
    data: str = "binance_spot"       # where candles come from: binance_spot | binance_futures | coinone
    tf: str = "1d"                   # the only timeframe that held up out of sample (reports/backtest_report.md)
    symbols: list | str = field(default_factory=lambda: list(DEFAULT_SYMBOLS))  # or "auto"
    universe_size: int = 80          # symbols="auto": the N most traded USDT pairs, refreshed daily
    min_adv: float = 0.0             # skip entries below this 30-day avg daily traded value (USD)
    threshold: float = 0.15
    k_tp: float = 2.0
    k_sl: float = 2.0
    horizon: int = 24
    allow_short: bool = True
    risk_per_trade: float = 0.01
    max_positions: int = 4
    max_pos_leverage: float = 1.0
    max_gross_leverage: float = 3.0
    exchange_leverage: int = 5
    daily_loss_limit: float = 0.05
    max_drawdown_stop: float = 0.20
    poll_seconds: int = 20
    bar_delay_seconds: int = 15
    paper_equity: float = 10_000.0
    state_dir: str = "state"


@dataclass
class Position:
    symbol: str
    direction: int
    qty: float
    entry: float
    tp: float
    sl: float
    opened: str          # ISO time of the bar close at entry
    deadline: str        # ISO time after which the position is closed
    notional: float
    edge: float
    on_exchange: bool = False


class TradingBot:
    def __init__(self, cfg: BotConfig, broker, source, predictor):
        self.cfg = cfg
        self.broker = broker
        self.source = source
        self.predictor = predictor
        self.dir = Path(cfg.state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "bot_state.json"
        self.trades_path = self.dir / "trades.csv"
        self.state = self._load_state()
        self.step = TF_DELTA[cfg.tf]
        if self.state.get("book") and hasattr(broker, "restore_book"):
            broker.restore_book(self.state["book"])  # paper / Coinone keep their own book

    # ---------- persistence ----------
    def _load_state(self) -> dict:
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            st["positions"] = {k: Position(**v) for k, v in st.get("positions", {}).items()}
            return st
        return {"positions": {}, "peak": None, "day": None, "day_start": None, "halted": False,
                "last_bar": None}

    def save(self) -> None:
        st = dict(self.state)
        st["positions"] = {k: asdict(v) for k, v in self.state["positions"].items()}
        if hasattr(self.broker, "book"):
            st["book"] = self.broker.book()
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.state_path)

    def _log_trade(self, when, symbol, action, direction, qty, price, reason, pnl=None) -> None:
        new = not self.trades_path.exists()
        with self.trades_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "symbol", "action", "dir", "qty", "price", "reason", "pnl", "equity"])
            w.writerow([str(when), symbol, action, direction, f"{qty:.8g}", f"{price:.8g}", reason,
                        "" if pnl is None else f"{pnl:.4f}", f"{self.broker.equity():.2f}"])

    # ---------- risk ----------
    def _risk_update(self, now: pd.Timestamp) -> bool:
        """Returns True if new entries are allowed."""
        eq = self.broker.equity()
        st = self.state
        st["peak"] = max(st["peak"] or eq, eq)
        day = str(now.date())
        if st["day"] != day:
            st["day"], st["day_start"] = day, eq
        if (self.dir / "FLATTEN").exists():
            log.warning("FLATTEN file found: closing everything and halting")
            self.close_all(now, "flatten")
            st["halted"] = True
        if eq < st["peak"] * (1 - self.cfg.max_drawdown_stop) and not st["halted"]:
            log.error("max drawdown stop hit (equity %.2f, peak %.2f): closing all, halting", eq, st["peak"])
            self.close_all(now, "max_drawdown")
            st["halted"] = True
        if st["halted"] or (self.dir / "STOP").exists():
            return False
        if eq < st["day_start"] * (1 - self.cfg.daily_loss_limit):
            log.warning("daily loss limit reached: no new entries today")
            return False
        return True

    # ---------- exits ----------
    def _close(self, symbol: str, now, reason: str, price: float | None = None) -> None:
        pos = self.state["positions"].get(symbol)
        if pos is None:
            return
        try:
            fill = self.broker.close(symbol, price)
        except Exception:
            log.exception("close %s failed; will retry", symbol)
            return
        self.state["positions"].pop(symbol, None)
        px = fill.price if fill else (price or pos.entry)
        pnl = pos.direction * pos.qty * (px - pos.entry)
        self._log_trade(now, symbol, "close", -pos.direction, pos.qty, px, reason, pnl)
        log.info("CLOSE %s %s @ %.6g (%s) pnl=%.2f", symbol, "long" if pos.direction > 0 else "short",
                 px, reason, pnl)

    def close_all(self, now, reason: str) -> None:
        for s in list(self.state["positions"]):
            self._close(s, now, reason)

    def check_stops(self, now, quotes: dict) -> None:
        """quotes: symbol -> (open, high, low, last). Enforce SL/TP; stop assumed first if both."""
        for s, pos in list(self.state["positions"].items()):
            q = quotes.get(s)
            if q is None:
                continue
            o, h, l, _ = q
            d = pos.direction
            if (d > 0 and o <= pos.sl) or (d < 0 and o >= pos.sl):
                self._close(s, now, "stop_gap", o)
            elif (d > 0 and l <= pos.sl) or (d < 0 and h >= pos.sl):
                self._close(s, now, "stop", pos.sl)
            elif (d > 0 and o >= pos.tp) or (d < 0 and o <= pos.tp):
                self._close(s, now, "take_profit_gap", o)
            elif (d > 0 and h >= pos.tp) or (d < 0 and l <= pos.tp):
                self._close(s, now, "take_profit", pos.tp)

    def _time_exits(self, now: pd.Timestamp) -> None:
        for s, pos in list(self.state["positions"].items()):
            if now >= pd.Timestamp(pos.deadline):
                self._close(s, now, "time")

    def _sync_with_exchange(self, now) -> None:
        """Positions closed on the exchange (its stop / take-profit fired) leave our book too."""
        live = self.broker.positions()
        for s in list(self.state["positions"]):
            if s not in live:
                pos = self.state["positions"].pop(s)
                if hasattr(self.broker, "forget"):
                    self.broker.forget(s)
                px = self.broker.last_price(s)
                reason = "exchange_tp" if pos.direction * (px - pos.entry) > 0 else "exchange_sl"
                self._log_trade(now, s, "closed_on_exchange", -pos.direction, pos.qty, px, reason,
                                pos.direction * pos.qty * (px - pos.entry))

    # ---------- entries ----------
    def universe(self, now: pd.Timestamp) -> list[str]:
        if self.cfg.symbols != "auto":
            return list(self.cfg.symbols)
        day = str(now.normalize())
        if self.state.get("universe_day") != day or not self.state.get("universe"):
            try:
                cands = self.source.candidates(self.cfg.universe_size)
                tradable = getattr(self.broker, "tradable", None)
                if tradable is not None:
                    cands = [s for s in cands if tradable(s)]
                if cands:
                    self.state["universe"], self.state["universe_day"] = cands, day
                    log.info("universe: %d symbols (%s ...)", len(cands), ",".join(cands[:8]))
            except Exception:
                log.exception("universe refresh failed; keeping the previous list")
        return list(self.state.get("universe") or DEFAULT_SYMBOLS)

    def on_bar_close(self, now: pd.Timestamp) -> pd.DataFrame:
        cfg = self.cfg
        self.source.refresh(now)
        self._time_exits(now)
        if getattr(self.broker, "reconcile", False):
            self._sync_with_exchange(now)
        allowed = self._risk_update(now)
        scores = self.predictor.score(self.universe(now), self.source)
        self.state["last_bar"] = str(now)
        if not allowed or scores.empty:
            self.save()
            return scores
        scores = scores[scores.valid.astype(bool)]
        scores = scores[scores.time + self.step == now]   # only coins whose latest bar just closed
        if cfg.min_adv > 0 and "adv_usd" in scores:
            scores = scores[scores.adv_usd >= cfg.min_adv]  # same liquidity floor as the backtest
        cand = scores[(scores.edge > cfg.threshold) | (cfg.allow_short & (scores.edge < -cfg.threshold))]
        cand = cand.reindex(cand.edge.abs().sort_values(ascending=False).index)
        equity = self.broker.equity()
        gross = sum(p.notional for p in self.state["positions"].values())
        for r in cand.itertuples(index=False):
            if len(self.state["positions"]) >= cfg.max_positions:
                break
            if r.symbol in self.state["positions"]:
                continue
            d = 1 if r.edge > 0 else -1
            if d < 0 and self.cfg.exchange == "coinone":
                continue
            sl_dist = cfg.k_sl * float(r.natr)
            notional = min(equity * cfg.risk_per_trade / max(sl_dist, 1e-4), equity * cfg.max_pos_leverage)
            notional = min(notional, equity * cfg.max_gross_leverage - gross)
            if notional < equity * 0.01:
                continue
            try:
                fill = self.broker.open(r.symbol, d, notional, cfg.k_tp * float(r.natr), sl_dist)
            except Exception:
                log.exception("open %s failed; skipping it this bar", r.symbol)
                continue
            if fill is None:
                continue
            deadline = now + self.step * cfg.horizon
            self.state["positions"][r.symbol] = Position(
                r.symbol, d, fill.qty, fill.price, fill.tp, fill.sl, str(now), str(deadline),
                notional, float(r.edge), fill.protective_on_exchange)
            gross += notional
            self._log_trade(now, r.symbol, "open", d, fill.qty, fill.price, f"edge={r.edge:.3f}")
            log.info("OPEN %s %s notional=%.2f @ %.6g tp=%.6g sl=%.6g edge=%.3f", r.symbol,
                     "long" if d > 0 else "short", notional, fill.price, fill.tp, fill.sl, r.edge)
        self.save()
        return scores

    # ---------- live loop ----------
    def latest_closed_bar(self, now: pd.Timestamp) -> pd.Timestamp:
        t = now - pd.Timedelta(seconds=self.cfg.bar_delay_seconds)
        return t.floor(self.step)

    def settle_funding(self, now: pd.Timestamp) -> None:
        """Charge perpetual funding at 00/08/16 UTC. The exchange does this itself; the paper
        book needs it done here (BinanceFuturesBroker/CoinoneSpotBroker ignore the call)."""
        slot = now.floor("8h")
        last = self.state.get("funding_slot")
        self.state["funding_slot"] = str(slot)
        if last is None or not self.state["positions"]:
            return
        n = int((slot - pd.Timestamp(last)) / pd.Timedelta(hours=8))
        if n <= 0:
            return
        for s in self.state["positions"]:
            fr = self.source.funding(s)
            rate = float(fr.iloc[-1]) if fr is not None and len(fr) else 0.0001
            self.broker.apply_funding(s, rate * n)

    def run_forever(self) -> None:
        log.info("bot started: exchange=%s network=%s tf=%s symbols=%s", self.cfg.exchange,
                 self.cfg.network, self.cfg.tf, ",".join(self.cfg.symbols))
        while True:
            now = pd.Timestamp.now(tz="UTC")
            try:
                self.settle_funding(now)
                bar = self.latest_closed_bar(now)
                if self.state["last_bar"] is None or bar > pd.Timestamp(self.state["last_bar"]):
                    scores = self.on_bar_close(bar)
                    if not scores.empty:
                        top = scores.reindex(scores.edge.abs().sort_values(ascending=False).index).head(5)
                        log.info("bar %s scores: %s", bar, ", ".join(
                            f"{r.symbol}:{r.edge:+.3f}" for r in top.itertuples()))
                elif self.state["positions"]:
                    quotes = {}
                    for s in self.state["positions"]:
                        px = self.broker.last_price(s)
                        quotes[s] = (px, px, px, px)
                    self.check_stops(now, quotes)
                    self.save()
                if self.state["halted"]:
                    log.error("bot halted; remove the halt flag in %s to restart", self.state_path)
                    return
            except Exception:
                log.exception("cycle failed; retrying next poll")
            time.sleep(self.cfg.poll_seconds)


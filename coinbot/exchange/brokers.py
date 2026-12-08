"""Brokers: one interface for paper trading, Binance futures and Coinone spot.

Amounts are in the broker's own account currency (USDT for Binance and paper,
KRW for Coinone). Take-profit / stop-loss are passed as log-distances from the
fill price, so the same signal works whatever the quote currency.
"""
from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass, field

from coinbot.exchange.binance_futures import BinanceError, BinanceFutures, qty_for_notional
from coinbot.exchange.coinone import Coinone

log = logging.getLogger(__name__)


@dataclass
class Fill:
    symbol: str
    direction: int
    qty: float
    price: float
    fee: float
    tp: float = 0.0
    sl: float = 0.0
    protective_on_exchange: bool = False


@dataclass
class PaperBroker:
    """Simulated account: fills at the given price with slippage and taker fees."""
    cash: float = 10_000.0
    fee: float = 0.0005
    slippage: float = 0.0003
    prices: dict = field(default_factory=dict)
    pos: dict = field(default_factory=dict)  # symbol -> {"qty": signed, "entry": px}
    name: str = "paper"

    def set_price(self, symbol: str, price: float) -> None:
        self.prices[symbol] = price

    def last_price(self, symbol: str) -> float:
        return self.prices[symbol]

    def equity(self) -> float:
        upnl = sum(p["qty"] * (self.prices.get(s, p["entry"]) - p["entry"]) for s, p in self.pos.items())
        return self.cash + upnl

    def positions(self) -> dict:
        return {s: dict(p) for s, p in self.pos.items()}

    def open(self, symbol: str, direction: int, notional: float, tp_dist: float, sl_dist: float) -> Fill | None:
        px = self.prices[symbol] * (1 + direction * self.slippage)
        qty = notional / px
        fee = notional * self.fee
        self.cash -= fee
        self.pos[symbol] = {"qty": direction * qty, "entry": px}
        return Fill(symbol, direction, qty, px, fee, px * math.exp(direction * tp_dist),
                    px * math.exp(-direction * sl_dist))

    def close(self, symbol: str, price: float | None = None) -> Fill | None:
        p = self.pos.pop(symbol, None)
        if p is None:
            return None
        d = 1 if p["qty"] > 0 else -1
        px = (price if price is not None else self.prices[symbol]) * (1 - d * self.slippage)
        fee = abs(p["qty"]) * px * self.fee
        self.cash += p["qty"] * (px - p["entry"]) - fee
        return Fill(symbol, -d, abs(p["qty"]), px, fee)

    def apply_funding(self, symbol: str, rate: float) -> None:
        p = self.pos.get(symbol)
        if p:
            self.cash -= p["qty"] * self.prices.get(symbol, p["entry"]) * rate

    def book(self) -> dict:
        return {"cash": self.cash, "pos": self.pos}

    def restore_book(self, book: dict) -> None:
        self.cash = book.get("cash", self.cash)
        self.pos = {k: dict(v) for k, v in book.get("pos", {}).items()}


class BinanceFuturesBroker:
    """USDⓈ-M perpetuals, isolated margin. Places exchange-side stop-loss and take-profit
    orders after each entry; the bot also watches prices itself as a second line."""

    reconcile = True  # the exchange's position list is the source of truth

    def __init__(self, client: BinanceFutures, leverage: int = 5):
        self.c = client
        self.leverage = leverage
        self.name = f"binance-{client.mode}"
        self._prepared: set = set()

    def last_price(self, symbol: str) -> float:
        return self.c.mark_price(symbol)

    def tradable(self, symbol: str) -> bool:
        return symbol in self.c.perpetuals()

    def equity(self) -> float:
        b = self.c.balance_usdt()
        return b["balance"] + b["unrealized"]

    def positions(self) -> dict:
        return {s: {"qty": p["qty"], "entry": p["entry"]} for s, p in self.c.positions().items()}

    def _prepare(self, symbol: str) -> None:
        if symbol in self._prepared:
            return
        self.c.set_margin_type(symbol, "ISOLATED")
        self.c.set_leverage(symbol, self.leverage)
        self._prepared.add(symbol)

    def open(self, symbol: str, direction: int, notional: float, tp_dist: float, sl_dist: float) -> Fill | None:
        self._prepare(symbol)
        self.c.cancel_all(symbol)  # no stale stop/take-profit from an earlier position may survive
        rules = self.c.rules(symbol)
        mark = self.c.mark_price(symbol)
        qty = qty_for_notional(rules, notional, mark)
        if qty == 0:
            log.info("%s: notional %.2f below exchange minimum", symbol, notional)
            return None
        side = "BUY" if direction > 0 else "SELL"
        r = self.c.market_order(symbol, side, qty, client_id=f"cb-{uuid.uuid4().hex[:20]}")
        px = float(r.get("avgPrice") or 0) or mark
        filled = float(r.get("executedQty") or qty)
        tp = px * math.exp(direction * tp_dist)
        sl = px * math.exp(-direction * sl_dist)
        exit_side = "SELL" if direction > 0 else "BUY"
        on_exchange = True
        for kind, level in (("STOP_MARKET", sl), ("TAKE_PROFIT_MARKET", tp)):
            try:
                self.c.stop_order(symbol, exit_side, kind, rules.round_price(level))
            except BinanceError as e:
                on_exchange = False
                log.warning("%s %s not placed on exchange (%s); bot will enforce it", symbol, kind, e)
        return Fill(symbol, direction, filled, px, filled * px * 0.0005, tp, sl, on_exchange)

    def close(self, symbol: str, price: float | None = None) -> Fill | None:
        self.c.cancel_all(symbol)
        pos = self.c.positions().get(symbol)
        if not pos:
            return None
        qty = abs(pos["qty"])
        rules = self.c.rules(symbol)
        side = "SELL" if pos["qty"] > 0 else "BUY"
        r = self.c.market_order(symbol, side, rules.round_qty(qty), reduce_only=True)
        px = float(r.get("avgPrice") or 0) or pos["mark"]
        return Fill(symbol, 1 if side == "BUY" else -1, qty, px, qty * px * 0.0005)

    def apply_funding(self, symbol: str, rate: float) -> None:  # settled by the exchange
        pass

    def forget(self, symbol: str) -> None:
        """Position already gone on the exchange: drop its leftover protective orders."""
        self.c.cancel_all(symbol)


class CoinoneSpotBroker:
    """KRW spot on Coinone: long-only, no leverage; exits are enforced by the bot."""

    def __init__(self, client: Coinone, fee: float = 0.002):
        self.c = client
        self.fee = fee
        self.name = "coinone"
        self.pos: dict = {}

    @staticmethod
    def target(symbol: str) -> str:
        return symbol.removesuffix("USDT")

    def last_price(self, symbol: str) -> float:
        return self.c.ticker(self.target(symbol))["last"]

    def equity(self) -> float:
        bal = self.c.balances()
        eq = bal.get("KRW", 0.0)
        for s in self.pos:
            eq += bal.get(self.target(s), 0.0) * self.last_price(s)
        return eq

    def positions(self) -> dict:
        return {s: dict(p) for s, p in self.pos.items()}

    def open(self, symbol: str, direction: int, notional: float, tp_dist: float, sl_dist: float) -> Fill | None:
        if direction < 0:
            return None  # no shorting on spot
        t = self.target(symbol)
        before = self.c.balances().get(t, 0.0)
        self.c.market_buy(t, notional)
        after = self.c.balances().get(t, 0.0)
        qty = max(after - before, 0.0)
        px = notional / qty if qty else self.last_price(symbol)
        self.pos[symbol] = {"qty": qty, "entry": px}
        return Fill(symbol, 1, qty, px, notional * self.fee, px * math.exp(tp_dist), px * math.exp(-sl_dist))

    def close(self, symbol: str, price: float | None = None) -> Fill | None:
        p = self.pos.pop(symbol, None)
        if not p:
            return None
        t = self.target(symbol)
        qty = min(p["qty"], self.c.balances().get(t, 0.0))
        self.c.market_sell(t, qty)
        px = self.last_price(symbol)
        return Fill(symbol, -1, qty, px, qty * px * self.fee)

    def apply_funding(self, symbol: str, rate: float) -> None:
        pass

    def book(self) -> dict:
        return {"pos": self.pos}

    def restore_book(self, book: dict) -> None:
        self.pos = {k: dict(v) for k, v in book.get("pos", {}).items()}

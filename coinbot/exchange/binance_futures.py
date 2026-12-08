"""Binance USDⓈ-M perpetual futures REST client (leveraged long/short).

* mainnet: https://fapi.binance.com   (real money)
* testnet: https://testnet.binancefuture.com (play money; keys from the testnet site)

Signed requests use HMAC-SHA256 over the query string, as Binance documents.
Only the endpoints the bot needs are wrapped.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import math
import time
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from urllib.parse import urlencode

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE = {"live": "https://fapi.binance.com", "testnet": "https://testnet.binancefuture.com"}
SPOT_BASE = "https://api.binance.com"
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
              "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


class BinanceError(Exception):
    def __init__(self, status: int, code: int | None, msg: str):
        super().__init__(f"HTTP {status} code={code} {msg}")
        self.status, self.code, self.msg = status, code, msg


@dataclass
class SymbolRules:
    symbol: str
    step: Decimal
    min_qty: Decimal
    tick: Decimal
    min_notional: float

    def round_qty(self, qty: float) -> Decimal:
        q = (Decimal(str(qty)) / self.step).to_integral_value(rounding=ROUND_DOWN) * self.step
        return q.normalize() if q != 0 else Decimal(0)

    def round_price(self, px: float) -> Decimal:
        return ((Decimal(str(px)) / self.tick).to_integral_value() * self.tick).normalize()


def klines_to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=KLINE_COLS[: len(rows[0])] if rows else KLINE_COLS)
    out = pd.DataFrame(index=pd.to_datetime(df.open_time.astype("int64"), unit="ms", utc=True))
    out.index.name = "time"
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        out[c] = df[c].astype(float).to_numpy()
    out["trades"] = df["trades"].astype("int64").to_numpy()
    return out


class BinanceFutures:
    def __init__(self, api_key: str = "", api_secret: str = "", mode: str = "testnet",
                 recv_window: int = 5000, timeout: float = 15):
        if mode not in BASE:
            raise ValueError("mode must be 'testnet' or 'live'")
        self.base = BASE[mode]
        self.mode = mode
        self.key = api_key
        self.secret = api_secret.encode()
        self.recv_window = recv_window
        self.timeout = timeout
        self.s = requests.Session()
        self.s.headers["X-MBX-APIKEY"] = api_key
        self._rules: dict[str, SymbolRules] = {}
        self._time_offset = 0

    # ---------- plumbing ----------
    def _request(self, method: str, path: str, params: dict | None = None, signed: bool = False,
                 base: str | None = None, retries: int = 3):
        params = {k: v for k, v in (params or {}).items() if v is not None}
        for attempt in range(retries):
            q = dict(params)
            if signed:
                q["timestamp"] = int(time.time() * 1000) + self._time_offset
                q["recvWindow"] = self.recv_window
                qs = urlencode(q)
                q_sig = hmac.new(self.secret, qs.encode(), hashlib.sha256).hexdigest()
                qs = f"{qs}&signature={q_sig}"
            else:
                qs = urlencode(q)
            url = f"{base or self.base}{path}" + (f"?{qs}" if qs else "")
            try:
                r = self.s.request(method, url, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt == retries - 1:
                    raise
                time.sleep(1 + attempt)
                continue
            if r.status_code in (429, 418) or r.status_code >= 500:
                if attempt == retries - 1:
                    raise BinanceError(r.status_code, None, r.text[:300])
                time.sleep(2 * (attempt + 1))
                continue
            data = r.json() if r.text else {}
            if r.status_code >= 400:
                code = data.get("code") if isinstance(data, dict) else None
                if code == -1021 and attempt < retries - 1:  # timestamp outside recvWindow
                    self.sync_time()
                    continue
                raise BinanceError(r.status_code, code, data.get("msg", r.text) if isinstance(data, dict) else r.text)
            return data
        raise RuntimeError("unreachable")

    def sync_time(self) -> None:
        srv = self._request("GET", "/fapi/v1/time")["serverTime"]
        self._time_offset = int(srv - time.time() * 1000)

    # ---------- market data (no key needed) ----------
    def ping(self) -> bool:
        self._request("GET", "/fapi/v1/ping")
        return True

    def klines(self, symbol: str, interval: str, limit: int = 1000, spot: bool = False,
               end_time: int | None = None) -> pd.DataFrame:
        path = "/api/v3/klines" if spot else "/fapi/v1/klines"
        rows = self._request("GET", path, {"symbol": symbol, "interval": interval, "limit": limit,
                                           "endTime": end_time}, base=SPOT_BASE if spot else None)
        return klines_to_frame(rows)

    def tickers_24h(self, spot: bool = False) -> dict[str, float]:
        """symbol -> traded value (quote volume) over the last 24 hours."""
        path = "/api/v3/ticker/24hr" if spot else "/fapi/v1/ticker/24hr"
        rows = self._request("GET", path, base=SPOT_BASE if spot else None)
        return {r["symbol"]: float(r["quoteVolume"]) for r in rows}

    def perpetuals(self) -> set[str]:
        """USDT-margined perpetual contracts that are currently trading."""
        if not hasattr(self, "_perps"):
            self._perps = {s["symbol"] for s in self.exchange_info()["symbols"]
                           if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"
                           and s.get("status") == "TRADING"}
        return self._perps

    def funding_history(self, symbol: str, limit: int = 100) -> pd.Series:
        rows = self._request("GET", "/fapi/v1/fundingRate", {"symbol": symbol, "limit": limit})
        if not rows:
            return pd.Series(dtype=float)
        idx = pd.to_datetime([int(r["fundingTime"]) for r in rows], unit="ms", utc=True)
        return pd.Series([float(r["fundingRate"]) for r in rows], index=idx, name="funding_rate")

    def mark_price(self, symbol: str) -> float:
        return float(self._request("GET", "/fapi/v1/premiumIndex", {"symbol": symbol})["markPrice"])

    def exchange_info(self) -> dict:
        return self._request("GET", "/fapi/v1/exchangeInfo")

    def rules(self, symbol: str) -> SymbolRules:
        if not self._rules:
            for s in self.exchange_info()["symbols"]:
                f = {x["filterType"]: x for x in s["filters"]}
                lot = f.get("MARKET_LOT_SIZE") or f["LOT_SIZE"]
                self._rules[s["symbol"]] = SymbolRules(
                    s["symbol"], Decimal(lot["stepSize"]), Decimal(lot["minQty"]),
                    Decimal(f["PRICE_FILTER"]["tickSize"]),
                    float(f.get("MIN_NOTIONAL", {}).get("notional", 5)))
        return self._rules[symbol]

    # ---------- account ----------
    def balance_usdt(self) -> dict:
        for b in self._request("GET", "/fapi/v2/balance", signed=True):
            if b["asset"] == "USDT":
                return {"balance": float(b["balance"]), "available": float(b["availableBalance"]),
                        "unrealized": float(b.get("crossUnPnl", 0))}
        return {"balance": 0.0, "available": 0.0, "unrealized": 0.0}

    def positions(self) -> dict[str, dict]:
        out = {}
        for p in self._request("GET", "/fapi/v2/positionRisk", signed=True):
            amt = float(p["positionAmt"])
            if amt != 0:
                out[p["symbol"]] = {"qty": amt, "entry": float(p["entryPrice"]),
                                    "mark": float(p["markPrice"]), "upnl": float(p["unRealizedProfit"]),
                                    "liq": float(p["liquidationPrice"]), "leverage": float(p["leverage"])}
        return out

    def set_leverage(self, symbol: str, leverage: int) -> None:
        self._request("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": leverage}, signed=True)

    def set_margin_type(self, symbol: str, margin_type: str = "ISOLATED") -> None:
        try:
            self._request("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": margin_type},
                          signed=True)
        except BinanceError as e:
            if e.code != -4046:  # "No need to change margin type."
                raise

    # ---------- orders ----------
    def market_order(self, symbol: str, side: str, qty: Decimal, reduce_only: bool = False,
                     client_id: str | None = None) -> dict:
        return self._request("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": side, "type": "MARKET", "quantity": str(qty),
            "reduceOnly": "true" if reduce_only else None, "newClientOrderId": client_id,
            "newOrderRespType": "RESULT"}, signed=True)

    def stop_order(self, symbol: str, side: str, kind: str, trigger: Decimal) -> dict:
        """Exchange-side protective order (kind: STOP_MARKET or TAKE_PROFIT_MARKET) closing the
        whole position. Binance moved conditional orders to its Algo Order API in late 2025;
        the classic endpoint is tried first and the algo endpoint used if it is refused."""
        params = {"symbol": symbol, "side": side, "type": kind, "stopPrice": str(trigger),
                  "closePosition": "true", "workingType": "MARK_PRICE"}
        try:
            return self._request("POST", "/fapi/v1/order", params, signed=True)
        except BinanceError as e:
            if e.code not in (-4120, -1116, -1102):
                raise
        algo = {"algoType": "CONDITIONAL", "symbol": symbol, "side": side, "type": kind,
                "triggerPrice": str(trigger), "closePosition": "true", "workingType": "MARK_PRICE"}
        return self._request("POST", "/fapi/v1/algoOrder", algo, signed=True)

    def cancel_all(self, symbol: str) -> None:
        for path in ("/fapi/v1/allOpenOrders", "/fapi/v1/algoOpenOrders"):
            try:
                self._request("DELETE", path, {"symbol": symbol}, signed=True)
            except BinanceError as e:
                log.debug("cancel %s %s: %s", path, symbol, e)


def qty_for_notional(rules: SymbolRules, notional: float, price: float) -> Decimal:
    q = rules.round_qty(notional / price)
    if q < rules.min_qty or float(q) * price < rules.min_notional:
        return Decimal(0)
    return q


def leverage_for(notional: float, margin_budget: float, cap: int) -> int:
    return int(max(1, min(cap, math.ceil(notional / max(margin_budget, 1e-9)))))

"""Coinone (KRW spot) client.

Coinone is a Korean spot exchange: it has no margin, futures or short selling,
so through Coinone the bot can only buy and later sell (long-only, 1x).

Private endpoints follow Coinone's v2.1 API (payload JSON with access_token +
UUID nonce, base64 in X-COINONE-PAYLOAD, HMAC-SHA512 hex in
X-COINONE-SIGNATURE). They could not be exercised without keys; try them with
a small amount first.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import uuid

import pandas as pd
import requests

BASE = "https://api.coinone.co.kr"


class CoinoneError(Exception):
    pass


class Coinone:
    def __init__(self, access_token: str = "", secret_key: str = "", timeout: float = 15):
        self.token = access_token
        self.secret = secret_key.encode()
        self.timeout = timeout
        self.s = requests.Session()

    # ---------- public ----------
    def chart(self, target: str, interval: str = "1h", size: int = 500, quote: str = "KRW",
              timestamp: int | None = None) -> pd.DataFrame:
        params = {"interval": interval, "size": size}
        if timestamp:
            params["timestamp"] = timestamp
        r = self.s.get(f"{BASE}/public/v2/chart/{quote}/{target}", params=params, timeout=self.timeout)
        d = r.json()
        if d.get("result") != "success":
            raise CoinoneError(d)
        rows = d["chart"]
        df = pd.DataFrame(rows)
        out = pd.DataFrame(index=pd.to_datetime(df.timestamp.astype("int64"), unit="ms", utc=True))
        out.index.name = "time"
        for c in ("open", "high", "low", "close"):
            out[c] = df[c].astype(float).to_numpy()
        out["volume"] = df.target_volume.astype(float).to_numpy()
        out["quote_volume"] = df.quote_volume.astype(float).to_numpy()
        return out.sort_index()

    def ticker(self, target: str, quote: str = "KRW") -> dict:
        d = self.s.get(f"{BASE}/public/v2/ticker_new/{quote}/{target}", timeout=self.timeout).json()
        if d.get("result") != "success":
            raise CoinoneError(d)
        t = d["tickers"][0]
        bid, ask = t["best_bids"][0], t["best_asks"][0]
        return {"ts": int(t["timestamp"]), "last": float(t["last"]), "bid": float(bid["price"]),
                "ask": float(ask["price"]), "bid_qty": float(bid["qty"]), "ask_qty": float(ask["qty"])}

    def markets(self, quote: str = "KRW") -> dict:
        d = self.s.get(f"{BASE}/public/v2/markets/{quote}", timeout=self.timeout).json()
        return {m["target_currency"]: m for m in d.get("markets", [])}

    # ---------- private (v2.1) ----------
    def _private(self, path: str, body: dict) -> dict:
        payload = {"access_token": self.token, "nonce": str(uuid.uuid4()), **body}
        encoded = base64.b64encode(json.dumps(payload).encode())
        sig = hmac.new(self.secret, encoded, hashlib.sha512).hexdigest()
        headers = {"Content-Type": "application/json", "X-COINONE-PAYLOAD": encoded.decode(),
                   "X-COINONE-SIGNATURE": sig}
        r = self.s.post(f"{BASE}{path}", data=json.dumps(payload), headers=headers, timeout=self.timeout)
        d = r.json()
        if d.get("result") != "success":
            raise CoinoneError(d)
        return d

    def balances(self) -> dict[str, float]:
        d = self._private("/v2.1/account/balance/all", {})
        return {b["currency"].upper(): float(b["available"]) for b in d.get("balances", [])}

    def market_buy(self, target: str, krw_amount: float) -> dict:
        return self._private("/v2.1/order", {"side": "BUY", "quote_currency": "KRW",
                                             "target_currency": target, "type": "MARKET",
                                             "amount": str(int(krw_amount))})

    def market_sell(self, target: str, qty: float) -> dict:
        return self._private("/v2.1/order", {"side": "SELL", "quote_currency": "KRW",
                                             "target_currency": target, "type": "MARKET",
                                             "qty": f"{qty:.8f}"})

"""Order-path smoke test on the Binance futures TESTNET (play money).

    export BINANCE_API_KEY=...  BINANCE_API_SECRET=...   # keys from testnet.binancefuture.com
    python scripts/testnet_check.py [SYMBOL] [USDT_NOTIONAL]

Steps: server time + balance -> isolated margin & leverage -> small market buy ->
exchange-side stop-loss and take-profit -> read position -> cancel stops -> close.
Refuses to run against the live network.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coinbot.exchange.binance_futures import BinanceFutures  # noqa: E402
from coinbot.exchange.brokers import BinanceFuturesBroker  # noqa: E402


def main() -> None:
    symbol = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
    notional = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
    key, secret = os.environ.get("BINANCE_API_KEY", ""), os.environ.get("BINANCE_API_SECRET", "")
    if not key:
        sys.exit("set BINANCE_API_KEY / BINANCE_API_SECRET (testnet keys)")
    c = BinanceFutures(key, secret, mode="testnet")
    assert c.base.startswith("https://testnet."), "refusing to run on the live network"
    c.sync_time()
    print("1) balance:", c.balance_usdt())
    b = BinanceFuturesBroker(c, leverage=5)
    print(f"2) opening long {symbol} notional {notional} USDT (isolated, 5x) ...")
    fill = b.open(symbol, 1, notional, tp_dist=math.log(1.02), sl_dist=math.log(1 / 0.98))
    print("   fill:", fill)
    time.sleep(2)
    print("3) position:", c.positions().get(symbol))
    print("   stop-loss/take-profit on exchange:", fill.protective_on_exchange if fill else None)
    time.sleep(2)
    print("4) closing ...")
    print("   close:", b.close(symbol))
    time.sleep(1)
    print("5) position after close:", c.positions().get(symbol), "| balance:", c.balance_usdt())
    print("OK: order path works on testnet")


if __name__ == "__main__":
    main()

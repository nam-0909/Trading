"""Second-by-second prices from Coinone, for the bot's checks between minute bars and for the record.

Every reading (exchange time, last trade, best bid and ask with their sizes) is appended to
state/ticks/BTC_YYYY-MM-DD.csv (one file per UTC day, about 6 MB a day). Kept long enough, these files
are what a later test of very short-term trading needs: the exchange does not publish past order books.
"""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import pandas as pd

from coinbot.config import STATE

log = logging.getLogger("ticks")
FIELDS = ["recv_ms", "ts", "last", "bid", "ask", "bid_qty", "ask_qty"]


class TickReader:
    """read() -> {recv_ms, ts, last, bid, ask, bid_qty, ask_qty}, or None when the exchange did not answer
    or its price is older than max_age_ms (then nothing should be decided on it)."""

    def __init__(self, client, target: str = "BTC", out_dir: Path | None = STATE / "ticks",
                 max_age_ms: int = 10_000):
        self.c, self.target, self.out_dir, self.max_age_ms = client, target, out_dir, max_age_ms
        self._fails, self._warned = 0, 0.0

    def read(self, now_ms: int | None = None) -> dict | None:
        now_ms = now_ms or int(time.time() * 1000)
        try:
            t = self.c.ticker(self.target)
        except Exception as e:                       # network trouble: the minute steps carry on regardless
            self._fails += 1
            if time.time() - self._warned > 60:
                log.warning("ticker failed (%d in a row): %s", self._fails, e)
                self._warned = time.time()
            return None
        self._fails = 0
        row = {"recv_ms": now_ms, **{k: t[k] for k in FIELDS[1:]}}
        self._write(row)
        if now_ms - row["ts"] > self.max_age_ms or not (0 < row["bid"] <= row["ask"]):
            return None
        return row

    def _write(self, row: dict) -> None:
        if self.out_dir is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        day = pd.Timestamp(row["recv_ms"], unit="ms").date()
        path = self.out_dir / f"{self.target}_{day}.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

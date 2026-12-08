"""Project-wide paths and constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("COINBOT_DATA", ROOT / "data"))
RAW = DATA / "raw"            # raw klines as downloaded: RAW/<market>/<interval>/<SYMBOL>.parquet
DERIVED = DATA / "derived"    # resampled bars, feature tables
MODELS = DATA / "models"
REPORTS = ROOT / "reports"
STATE = ROOT / "state"        # live-bot state (positions, logs)

# Binance kline intervals we work with and their length in milliseconds.
INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
    "1w": 7 * 86_400_000,
}

# Pandas resample rules that reproduce Binance candles exactly
# (weekly candles open Monday 00:00 UTC, monthly candles on the 1st 00:00 UTC).
RESAMPLE_RULE = {
    "5m": "5min",
    "15m": "15min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
    "1w": "W-MON",
    "1M": "MS",
}

for _p in (RAW, DERIVED, MODELS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

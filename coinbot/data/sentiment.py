"""Market-sentiment series.

* Crypto Fear & Greed Index (alternative.me, daily since 2018-02). It blends
  volatility, momentum/volume, social media, dominance and search trends, so it
  is the closest freely available, timestamped proxy for news/crowd mood.
"""
from __future__ import annotations

import pandas as pd
import requests

FNG_URL = "https://api.alternative.me/fng/"


def fetch_fear_greed() -> pd.DataFrame:
    r = requests.get(FNG_URL, params={"limit": 0, "format": "json"}, timeout=60)
    r.raise_for_status()
    rows = r.json()["data"]
    df = pd.DataFrame({
        "ts": [int(x["timestamp"]) * 1000 for x in rows],
        "fng": [int(x["value"]) for x in rows],
    })
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

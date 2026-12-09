"""Coinone KRW-BTC 1m bars since 2024-01-01 (public chart API, one month per job, 5 at a time).
Run: python -m coinbot.data.coinone_1m  ->  data/raw/coinone/KRW-BTC_1m.parquet"""
import time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
URL = "https://api.coinone.co.kr/public/v2/chart/KRW/BTC"
months = pd.date_range("2024-01-01", "2027-01-01", freq="MS", tz="UTC")
now = int(time.time() * 1000) // 60000 * 60000
def job(i):
    lo, hi = int(months[i].value // 10**6), min(int(months[i + 1].value // 10**6) - 60000, now)
    if lo > now:
        return []
    s, ts, rows = requests.Session(), hi, []
    while ts >= lo:
        d = {}
        for a in range(6):
            try:
                d = s.get(URL, params={"interval": "1m", "size": 500, "timestamp": ts}, timeout=20).json()
                if d.get("result") == "success":
                    break
            except Exception:
                pass
            time.sleep(2 ** a)
        ch = [x for x in d.get("chart", []) if int(x["timestamp"]) >= lo]
        if not ch:
            break
        rows += ch
        ts = min(int(x["timestamp"]) for x in ch) - 60000
    print(months[i].date(), len(rows), flush=True)
    return rows
if __name__ == "__main__":
    with ThreadPoolExecutor(5) as ex:
        allrows = [r for rows in ex.map(job, range(len(months) - 1)) for r in rows]
    df = pd.DataFrame(allrows).drop_duplicates("timestamp")
    df["ts"] = df.timestamp.astype("int64")
    for c in ("open", "high", "low", "close", "target_volume", "quote_volume"):
        df[c] = df[c].astype(float)
    df = df.sort_values("ts")[["ts", "open", "high", "low", "close", "target_volume", "quote_volume"]]
    df.to_parquet(str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "raw" / "coinone" / "KRW-BTC_1m.parquet"))
    print("done", len(df), pd.to_datetime(df.ts.iloc[0], unit="ms"), pd.to_datetime(df.ts.iloc[-1], unit="ms"), flush=True)

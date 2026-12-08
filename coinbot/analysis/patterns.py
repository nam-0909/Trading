"""Which market conditions came before rises and which came before falls.

For every timeframe and every coin we build the feature table, attach what
happened next (forward return in volatility units, triple-barrier outcome), and
accumulate, for each feature bucket (e.g. "RSI between 23 and 30"):
  * how often a rise / a fall followed, and the mean forward return,
  * separately for the in-sample era (before 2024) and the out-of-sample era
    (2024 onwards), so patterns that only worked once can be told apart from
    patterns that kept working,
  * per coin, to measure how many coins show the same direction.
Swings (zigzag up/down legs) are measured too: size, duration, and what the
indicators looked like at bottoms and tops.

    python -m coinbot.analysis.patterns --tf 1h 1d 1w 1M 5m 1m
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from coinbot.config import DATA, DERIVED
from coinbot.data.store import available, load_bars
from coinbot.features.build import build_feature_table
from coinbot.features import indicators as ta
from coinbot.analysis.labels import forward_z, triple_barrier, zigzag, swings

log = logging.getLogger("patterns")

SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
FIRST_YEAR, NY = 2017, 10            # statistics are kept per calendar year 2017..2026
IS_YEARS = SPLIT.year - FIRST_YEAR   # years before the split are "in-sample"

TF_CFG = {
    "1m": dict(ctx=("15m", "1h", "1d"), h=(15, 60), tb=(2.0, 60), zz=6.0, src="1m", max_rows=None),
    "5m": dict(ctx=("1h", "4h", "1d"), h=(12, 48), tb=(2.0, 48), zz=6.0, src="1m", max_rows=None),
    "1h": dict(ctx=("4h", "1d", "1w"), h=(4, 24), tb=(2.0, 24), zz=5.0, src="1h", max_rows=None),
    "1d": dict(ctx=("1w", "1M"), h=(1, 7), tb=(2.0, 10), zz=4.0, src="1h", max_rows=None),
    "1w": dict(ctx=("1M",), h=(1, 4), tb=(1.5, 6), zz=3.0, src="1h", max_rows=None),
    "1M": dict(ctx=(), h=(1, 3), tb=(1.5, 4), zz=2.5, src="1h", max_rows=None),
}
MIN_BARS = {"1m": 50_000, "5m": 10_000, "1h": 2_000, "1d": 300, "1w": 80, "1M": 30}
EXCLUDE = {"open", "high", "low", "close", "quote_volume", "valid"}
CHUNK_ROWS = 500_000
STATS = ["n", "z1", "z2", "z2sq", "up", "dn", "tb_n"]


def feature_columns(ft: pd.DataFrame) -> list[str]:
    return [c for c in ft.columns if c not in EXCLUDE]


def make_table(symbol: str, tf: str, bars: pd.DataFrame | None = None) -> pd.DataFrame:
    cfg = TF_CFG[tf]
    ft = build_feature_table(symbol, tf, ctx_tfs=cfg["ctx"], bars=bars)
    h1, h2 = cfg["h"]
    natr = ft["natr"].astype("float64")
    ft["y_z1"] = forward_z(ft.close, natr, h1)
    ft["y_z2"] = forward_z(ft.close, natr, h2)
    k, horizon = cfg["tb"]
    lab, _ = triple_barrier(ft, natr, k, k, horizon)
    ft["y_tb"] = lab
    ft["streak"] = ft["streak"].clip(-8, 8)
    return ft


def iter_tables(symbol: str, tf: str):
    """Yield feature+label tables; long 1m/5m histories come in time chunks."""
    cfg = TF_CFG[tf]
    bars = load_bars(symbol, tf)
    if len(bars) <= CHUNK_ROWS * 1.5:
        yield make_table(symbol, tf, bars), bars
        return
    warm = 3000
    fut = max(cfg["h"][1], cfg["tb"][1]) + 1
    for s in range(0, len(bars), CHUNK_ROWS):
        lo = max(0, s - warm)
        hi = min(len(bars), s + CHUNK_ROWS + fut)
        part = bars.iloc[lo:hi]
        ft = make_table(symbol, tf, part)
        keep_end = min(len(part), s + CHUNK_ROWS - lo)
        ft = ft.iloc[s - lo:keep_end]  # labels at the chunk edge still saw `fut` bars of future
        yield ft, bars.iloc[s:s + CHUNK_ROWS]


def compute_edges(sample: pd.DataFrame, cols: list[str], q: int = 10) -> dict[str, list[float]]:
    edges = {}
    for c in cols:
        x = sample[c].dropna().to_numpy(np.float64)
        if len(x) < 100:
            continue
        u = np.unique(x)
        if len(u) <= 17:
            e = (u[:-1] + u[1:]) / 2
        else:
            e = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)[1:-1]))
        edges[c] = e.tolist()
    return edges


@dataclass
class Acc:
    """Additive statistics: per feature -> array [bucket, period, stat]."""
    edges: dict
    data: dict = field(default_factory=dict)
    coin: dict = field(default_factory=dict)       # per feature -> [bucket, 2] (n, sum z2) for one coin
    base: np.ndarray = field(default_factory=lambda: np.zeros((NY, len(STATS))))
    pivot: dict = field(default_factory=dict)       # feature -> [3 groups, 3] (n, sum, sumsq)
    legs: list = field(default_factory=list)

    def ensure(self, c):
        if c not in self.data:
            nb = len(self.edges[c]) + 1
            self.data[c] = np.zeros((nb, NY, len(STATS)))
            self.coin[c] = np.zeros((nb, 2))

    def add(self, ft: pd.DataFrame) -> None:
        ok = ft["valid"].to_numpy(bool) & np.isfinite(ft["y_z2"].to_numpy())
        if not ok.any():
            return
        ft = ft[ok]
        per = np.clip(ft.index.year.to_numpy() - FIRST_YEAR, 0, NY - 1).astype(np.int64)
        z1 = np.nan_to_num(ft["y_z1"].to_numpy(np.float64).clip(-10, 10))
        z2 = ft["y_z2"].to_numpy(np.float64).clip(-10, 10)
        tb = ft["y_tb"].to_numpy(np.float64)
        tbn = np.isfinite(tb).astype(float)
        vals = np.stack([np.ones_like(z2), z1, z2, z2 * z2, (tb == 1).astype(float),
                         (tb == -1).astype(float), tbn], axis=1)
        for p in np.unique(per):
            self.base[p] += vals[per == p].sum(axis=0)
        for c, e in self.edges.items():
            if c not in ft.columns:
                continue
            x = ft[c].to_numpy(np.float64)
            m = np.isfinite(x)
            if not m.any():
                continue
            self.ensure(c)
            b = np.searchsorted(np.asarray(e), x[m], side="right")
            nb = len(e) + 1
            key = b * NY + per[m]
            for si in range(len(STATS)):
                self.data[c][:, :, si] += np.bincount(key, weights=vals[m, si], minlength=nb * NY).reshape(nb, NY)
            # per-coin: both periods pooled
            self.coin[c][:, 0] += np.bincount(b, minlength=nb)
            self.coin[c][:, 1] += np.bincount(b, weights=z2[m], minlength=nb)

    def add_pivots(self, ft: pd.DataFrame, piv: pd.DataFrame) -> None:
        if piv.empty:
            return
        lows = piv.i[piv.type == -1].to_numpy()
        highs = piv.i[piv.type == 1].to_numpy()
        valid = ft["valid"].to_numpy(bool)
        for c in self.edges:
            if c not in ft.columns:
                continue
            x = ft[c].to_numpy(np.float64)
            arr = self.pivot.setdefault(c, np.zeros((3, 3)))
            for g, idx in enumerate((np.arange(len(x)), lows, highs)):
                idx = idx[(idx < len(x))]
                v = x[idx][valid[idx]]
                v = v[np.isfinite(v)]
                arr[g] += (len(v), v.sum(), (v * v).sum())


def process_symbol(symbol: str, tf: str, edges: dict) -> tuple[str, dict]:
    acc = Acc(edges)
    coin_tot = {}
    for ft, bars in iter_tables(symbol, tf):
        acc.add(ft)
        a = ta.atr(bars.high, bars.low, bars.close, 14)
        piv = zigzag(bars, a, TF_CFG[tf]["zz"])
        acc.add_pivots(ft, piv)
        lg = swings(bars, piv)
        if not lg.empty:
            lg["symbol"] = symbol
            acc.legs.append(lg[["start", "dir", "bars", "move", "move_after_conf", "symbol"]])
    for c, arr in acc.coin.items():
        coin_tot[c] = arr
    legs = pd.concat(acc.legs) if acc.legs else pd.DataFrame()
    return symbol, {"data": acc.data, "coin": coin_tot, "base": acc.base, "pivot": acc.pivot, "legs": legs}


def universe(tf: str) -> list[str]:
    src = TF_CFG[tf]["src"]
    syms = available("spot", src)
    rank_path = DATA / "liquidity_rank.csv"
    if rank_path.exists():
        r = pd.read_csv(rank_path)
        stable = set(r.symbol[r.stable])
        syms = [s for s in syms if s not in stable]
    return syms


def _sample_table(symbol: str, tf: str, n: int) -> pd.DataFrame | None:
    try:
        tabs = []
        for ft, _ in iter_tables(symbol, tf):
            tabs.append(ft[ft.valid])
            if sum(len(t) for t in tabs) > 4 * n:
                break
        ft = pd.concat(tabs)
        return ft.sample(min(n, len(ft)), random_state=0) if len(ft) else None
    except Exception as exc:  # pragma: no cover
        log.warning("sample %s failed: %s", symbol, exc)
        return None


def run_tf(tf: str, workers: int, limit: int | None = None) -> None:
    out_dir = DERIVED / "patterns"
    out_dir.mkdir(parents=True, exist_ok=True)
    syms = universe(tf)
    lens = {}
    for s in syms:
        try:
            nb = len(load_bars(s, tf)) if tf in ("1d", "1w", "1M") else None
        except Exception:
            nb = 0
        lens[s] = nb
    if tf in ("1d", "1w", "1M"):
        syms = [s for s in syms if (lens[s] or 0) >= MIN_BARS[tf]]
    if limit:
        syms = syms[:limit]
    log.info("[%s] %d symbols", tf, len(syms))
    t0 = time.time()
    from coinbot.features.build import btc_context
    btc_context(tf)  # build the shared BTC cache once, before worker processes read it
    rng = np.random.default_rng(0)
    sample_syms = list(rng.choice(syms, size=min(len(syms), 40 if tf not in ("1m", "5m") else 6), replace=False))
    if "BTCUSDT" in syms and "BTCUSDT" not in sample_syms:
        sample_syms[0] = "BTCUSDT"
    per = 200_000 // len(sample_syms)
    with ProcessPoolExecutor(workers) as ex:
        samples = [t for t in ex.map(_sample_table, sample_syms, [tf] * len(sample_syms),
                                     [per] * len(sample_syms)) if t is not None]
    sample = pd.concat(samples)
    cols = feature_columns(sample)
    cols = [c for c in cols if not c.startswith("y_")]
    edges = compute_edges(sample, cols)
    log.info("[%s] edges for %d features (%.0fs)", tf, len(edges), time.time() - t0)

    total = None
    coin_rows = []
    legs = []
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(process_symbol, s, tf, edges): s for s in syms}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                _, r = fut.result()
            except Exception as exc:
                log.warning("[%s] %s failed: %s", tf, s, exc)
                continue
            if total is None:
                total = {"data": {c: np.zeros_like(v) for c, v in r["data"].items()},
                         "base": np.zeros_like(r["base"]),
                         "pivot": {c: np.zeros((3, 3)) for c in edges}}
            for c, v in r["data"].items():
                if c in total["data"]:
                    total["data"][c] += v
                else:
                    total["data"][c] = v.copy()
            total["base"] += r["base"]
            for c, v in r["pivot"].items():
                total["pivot"][c] += v
            for c, v in r["coin"].items():
                coin_rows.append((s, c, v))
            if not r["legs"].empty:
                legs.append(r["legs"])
            done += 1
            if done % 50 == 0 or done == len(syms):
                log.info("[%s] %d/%d symbols (%.0fs)", tf, done, len(syms), time.time() - t0)

    summarize(tf, edges, total, coin_rows, pd.concat(legs) if legs else pd.DataFrame(), out_dir)
    log.info("[%s] finished in %.0fs", tf, time.time() - t0)


def _collapse(arr: np.ndarray) -> np.ndarray:
    """[.., years, stats] -> [.., 2 (is/oos), stats]"""
    return np.stack([arr[..., :IS_YEARS, :].sum(-2), arr[..., IS_YEARS:, :].sum(-2)], axis=-2)


def summarize(tf: str, edges: dict, total: dict, coin_rows: list, legs: pd.DataFrame, out_dir) -> None:
    h1, h2 = TF_CFG[tf]["h"]
    base_y = total["base"]                       # [years, stats]
    base = _collapse(base_y)
    bn = base[:, 0]
    base_z2 = base[:, 2] / bn
    base_up = base[:, 4] / base[:, 6]
    base_dn = base[:, 5] / base[:, 6]
    with np.errstate(invalid="ignore", divide="ignore"):
        base_z2_y = base_y[:, 2] / base_y[:, 0]
        base_edge_y = (base_y[:, 4] - base_y[:, 5]) / base_y[:, 6]
    rows = []
    coin_tab: dict[str, list] = {}
    for s, c, v in coin_rows:
        coin_tab.setdefault(c, []).append(v)
    for c, arr_y in total["data"].items():
        arr = _collapse(arr_y)
        e = edges[c]
        nb = arr.shape[0]
        coins = np.stack(coin_tab.get(c, [np.zeros((nb, 2))]))  # [coin, bucket, 2]
        coin_n = coins[:, :, 0]
        coin_mean = np.divide(coins[:, :, 1], coin_n, out=np.full_like(coin_n, np.nan), where=coin_n > 0)
        coin_all = np.divide(coins[:, :, 1].sum(1), coin_n.sum(1), out=np.zeros(len(coins)),
                             where=coin_n.sum(1) > 0)
        for b in range(nb):
            lo = -np.inf if b == 0 else e[b - 1]
            hi = np.inf if b == nb - 1 else e[b]
            row = {"tf": tf, "feature": c, "bucket": b, "lo": lo, "hi": hi}
            for p, tag in ((0, "is"), (1, "oos")):
                n, z1, z2, z2sq, up, dn, tbn = arr[b, p]
                row[f"n_{tag}"] = n
                if n > 0:
                    mz2 = z2 / n
                    sd = np.sqrt(max(z2sq / n - mz2 ** 2, 1e-12))
                    n_eff = max(n / h2, 1)
                    row[f"z1_{tag}"] = z1 / n
                    row[f"z2_{tag}"] = mz2
                    row[f"t2_{tag}"] = (mz2 - base_z2[p]) / (sd / np.sqrt(n_eff))
                    row[f"up_{tag}"] = up / tbn if tbn else np.nan
                    row[f"dn_{tag}"] = dn / tbn if tbn else np.nan
                    row[f"lift_up_{tag}"] = row[f"up_{tag}"] / base_up[p]
                    row[f"lift_dn_{tag}"] = row[f"dn_{tag}"] / base_dn[p]
            # year-by-year agreement with the in-sample direction (time clustering check)
            yn = arr_y[b, :, 0]
            ytb = arr_y[b, :, 6]
            with np.errstate(invalid="ignore", divide="ignore"):
                yedge = (arr_y[b, :, 4] - arr_y[b, :, 5]) / ytb - base_edge_y
                yz = arr_y[b, :, 2] / yn - base_z2_y
            if "up_is" in row and np.isfinite(row.get("up_is", np.nan)):
                sign = np.sign((row["up_is"] - row["dn_is"]) - (base_up[0] - base_dn[0]))
                oky = ytb >= max(30, 2 * h2)
                row["years"] = int(oky.sum())
                row["year_agree"] = float((np.sign(yedge[oky]) == sign).mean()) if oky.any() else np.nan
                row["year_agree_z"] = float((np.sign(yz[oky]) == np.sign(row["z2_is"] - base_z2[0])).mean()) \
                    if oky.any() else np.nan
            # cross-coin agreement with the in-sample direction
            enough = coin_n[:, b] >= max(30, 3 * h2)
            if enough.sum() >= 3 and np.isfinite(row.get("z2_is", np.nan)):
                d = coin_mean[enough, b] - coin_all[enough]
                sign = np.sign(row["z2_is"] - base_z2[0])
                row["coins"] = int(enough.sum())
                row["coin_agree"] = float((np.sign(d) == sign).mean())
            rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_parquet(out_dir / f"stats_{tf}.parquet")
    yearly = pd.DataFrame(base_y, columns=STATS, index=range(FIRST_YEAR, FIRST_YEAR + NY))
    yearly.to_csv(out_dir / f"base_by_year_{tf}.csv")
    meta = {"tf": tf, "h": [h1, h2], "tb": TF_CFG[tf]["tb"], "zz": TF_CFG[tf]["zz"],
            "base": {"n_is": bn[0], "n_oos": bn[1], "z2_is": base_z2[0], "z2_oos": base_z2[1],
                     "up_is": base_up[0], "dn_is": base_dn[0], "up_oos": base_up[1], "dn_oos": base_dn[1]}}
    piv_rows = []
    for c, a in total["pivot"].items():
        r = {"feature": c}
        for g, name in enumerate(("all", "bottom", "top")):
            n, s1, s2 = a[g]
            r[f"mean_{name}"] = s1 / n if n else np.nan
            r[f"sd_{name}"] = np.sqrt(max(s2 / n - (s1 / n) ** 2, 0)) if n else np.nan
            r[f"n_{name}"] = n
        piv_rows.append(r)
    pd.DataFrame(piv_rows).to_parquet(out_dir / f"pivots_{tf}.parquet")
    if not legs.empty:
        legs.to_parquet(out_dir / f"legs_{tf}.parquet")
    (out_dir / f"meta_{tf}.json").write_text(json.dumps(meta, default=float, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1M", "1w", "1d", "1h", "5m", "1m"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(DATA / "patterns.log")])
    import warnings
    warnings.simplefilter("ignore")
    for tf in args.tf:
        w = min(args.workers, 2) if tf in ("1m", "5m") else args.workers
        run_tf(tf, w, args.limit)


if __name__ == "__main__":
    main()

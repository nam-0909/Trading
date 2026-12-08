"""Walk-forward training of the rise/fall classifier.

Target: the triple-barrier outcome (down / neither / up) of each liquid coin-bar.
Every half-year from 2021 is predicted by a model trained only on data that
ended before it (with an embargo the length of the label horizon), so all
predictions used in the backtest are out-of-sample. A final model is then
trained on everything for the live bot.

    python -m coinbot.model.train --tf 1h
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from pathlib import Path

from coinbot.config import DATA, DERIVED, MODELS
from coinbot.features.build import TF_DELTA
from coinbot.model import dataset as ds

log = logging.getLogger("train")

NON_FEATURES = {"symbol", "time", "open", "high", "low", "close", "quote_volume", "adv_usd",
                "y_tb", "y_bars", "y_z"}
PARAMS = dict(objective="multiclass", num_class=3, learning_rate=0.03, num_leaves=63,
              min_data_in_leaf=400, feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1,
              lambda_l2=10.0, max_bin=127, verbose=-1, seed=7,
              num_threads=int(os.environ.get("COINBOT_THREADS", os.cpu_count() or 4)))
SUBSAMPLE = {"1h": 3, "4h": 1, "1d": 1}  # overlapping labels: keep every k-th bar for training


def feature_list(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES and not c.startswith("y_")]


def folds(start: str = "2021-01-01", end: pd.Timestamp | None = None, months: int = 6):
    t = pd.Timestamp(start, tz="UTC")
    end = end or pd.Timestamp.now(tz="UTC")
    while t < end:
        nxt = t + pd.DateOffset(months=months)
        yield t, min(nxt, end)
        t = nxt


def to_class(y: np.ndarray) -> np.ndarray:
    return (y + 1).astype(int)  # -1,0,1 -> 0,1,2


def fit(train: pd.DataFrame, feats: list[str], tf: str, rounds: int | None = None,
        min_leaf: int | None = None) -> tuple[lgb.Booster, int]:
    sub = train.iloc[:: SUBSAMPLE[tf]]
    params = dict(PARAMS)
    if min_leaf:
        params["min_data_in_leaf"] = min_leaf
    if rounds is None:
        cut = sub["time"].quantile(0.85)
        tr, va = sub[sub.time < cut], sub[sub.time >= cut]
        dtr = lgb.Dataset(tr[feats], to_class(tr.y_tb.to_numpy()), free_raw_data=True)
        dva = lgb.Dataset(va[feats], to_class(va.y_tb.to_numpy()), reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds = max(50, bst.best_iteration)
    dall = lgb.Dataset(sub[feats], to_class(sub.y_tb.to_numpy()))
    bst = lgb.train(params, dall, num_boost_round=rounds)
    return bst, rounds


def walk_forward(tf: str, start: str = "2021-01-01") -> pd.DataFrame:
    cfg = ds.MODEL_CFG[tf]
    df = ds.load(tf)
    df = df[np.isfinite(df.y_tb)]
    feats = feature_list(df)
    log.info("[%s] %d rows, %d features, %d symbols", tf, len(df), len(feats), df.symbol.nunique())
    embargo = pd.Timedelta(hours={"1h": 1, "4h": 4, "1d": 24}[tf] * cfg["horizon"] * 2)
    min_leaf = {"1h": 400, "4h": 200, "1d": 100}[tf]
    preds = []
    importances = []
    for a, b in folds(start):
        train = df[df.time < a - embargo]
        test = df[(df.time >= a) & (df.time < b)]
        if len(test) == 0 or len(train) < 10_000:
            continue
        t0 = time.time()
        bst, rounds = fit(train, feats, tf, min_leaf=min_leaf)
        p = bst.predict(test[feats])
        out = test[["time", "symbol", "close", "high", "low", "natr", "adv_usd", "y_tb", "y_bars", "y_z"]].copy()
        out["p_dn"], out["p_mid"], out["p_up"] = p[:, 0], p[:, 1], p[:, 2]
        out["fold"] = str(a.date())
        preds.append(out)
        imp = pd.Series(bst.feature_importance("gain"), index=feats, name=str(a.date()))
        importances.append(imp / imp.sum())
        ll = logloss(p, to_class(test.y_tb.to_numpy()))
        prior = train.y_tb.value_counts(normalize=True).reindex([-1, 0, 1]).fillna(1e-6).to_numpy()
        ll0 = logloss(np.tile(prior, (len(test), 1)), to_class(test.y_tb.to_numpy()))
        log.info("[%s] fold %s..%s train=%d test=%d rounds=%d logloss=%.4f (prior %.4f) %.0fs",
                 tf, a.date(), b.date(), len(train), len(test), rounds, ll, ll0, time.time() - t0)
    pred = pd.concat(preds, ignore_index=True)
    out_dir = DERIVED / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out_dir / f"{tf}.parquet")
    imp = pd.concat(importances, axis=1)
    imp["mean"] = imp.mean(axis=1)
    imp.sort_values("mean", ascending=False).to_csv(out_dir / f"importance_{tf}.csv")
    return pred


def train_final(tf: str, until: str | None = None, out: Path = MODELS) -> None:
    """Deployable model on all labelled data. With `until`, only rows whose label window ended
    before that date: used to replay the bot on a later period the model has never seen."""
    cfg = ds.MODEL_CFG[tf]
    df = ds.load(tf)
    df = df[np.isfinite(df.y_tb)]
    if until:
        df = df[df.time + TF_DELTA[tf] * (cfg["horizon"] + 1) < pd.Timestamp(until, tz="UTC")]
    feats = feature_list(df)
    min_leaf = {"1h": 400, "4h": 200, "1d": 100}[tf]
    bst, rounds = fit(df, feats, tf, min_leaf=min_leaf)
    out.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(out / f"lgbm_{tf}.txt"))
    meta = {"tf": tf, "features": feats, "rounds": rounds, "ctx": list(cfg["ctx"]), "k": cfg["k"],
            "horizon": cfg["horizon"], "trained_until": str(df.time.max()), "rows": len(df),
            "classes": ["down", "neither", "up"]}
    (out / f"lgbm_{tf}.json").write_text(json.dumps(meta, indent=1))
    log.info("[%s] final model: %d rounds on %d rows, data until %s", tf, rounds, len(df), df.time.max())


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p[np.arange(len(y)), y], 1e-9, 1)
    return float(-np.log(p).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1d", "4h", "1h"])
    ap.add_argument("--final", action="store_true", help="also train the deployable model on all data")
    ap.add_argument("--skip-wf", action="store_true")
    ap.add_argument("--until", help="final model only from data labelled before this date")
    ap.add_argument("--out", default=str(MODELS), help="folder for the final model")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(DATA / "train.log")])
    for tf in args.tf:
        if not args.skip_wf:
            walk_forward(tf)
        if args.final:
            train_final(tf, args.until, Path(args.out))


if __name__ == "__main__":
    main()

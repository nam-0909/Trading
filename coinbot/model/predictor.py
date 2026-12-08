"""Load a trained model and score the latest closed bar of each coin."""
from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from coinbot.config import MODELS
from coinbot.features.build import TF_DELTA, build_feature_table

log = logging.getLogger(__name__)


class Predictor:
    def __init__(self, tf: str = "1h", model_dir=MODELS):
        self.tf = tf
        self.meta = json.loads((model_dir / f"lgbm_{tf}.json").read_text())
        self.booster = lgb.Booster(model_file=str(model_dir / f"lgbm_{tf}.txt"))
        self.features = self.meta["features"]
        self.ctx = tuple(self.meta["ctx"])

    def latest_rows(self, symbols: list[str], source) -> pd.DataFrame:
        rows = []
        if hasattr(source, "prefetch"):
            source.prefetch(symbols, (self.tf, *self.ctx))
        for s in symbols:
            try:
                ft = build_feature_table(s, self.tf, ctx_tfs=self.ctx, source=source)
            except Exception as exc:
                log.warning("features %s failed: %s", s, exc)
                continue
            if ft.empty:
                continue
            last = ft.iloc[[-1]].copy()
            last["symbol"] = s
            last["time"] = ft.index[-1]
            # trailing 30-day average daily traded value, as in the training data (model/dataset.py)
            bpd = max(int(pd.Timedelta(days=1) / TF_DELTA[self.tf]), 1)
            qv = ft["quote_volume"].iloc[-30 * bpd:]
            last["adv_usd"] = qv.sum() / 30 if len(qv) >= 10 * bpd else np.nan
            rows.append(last)
        if not rows:
            return pd.DataFrame()
        df = pd.concat(rows, ignore_index=True)
        for c in self.features:
            if c not in df.columns:
                df[c] = np.nan
        return df

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        if rows.empty:
            return rows
        p = self.booster.predict(rows[self.features].astype("float32"))
        out = rows[["symbol", "time", "close", "natr", "valid", "adv_usd"]].copy()
        out["p_dn"], out["p_mid"], out["p_up"] = p[:, 0], p[:, 1], p[:, 2]
        out["edge"] = out.p_up - out.p_dn
        return out

    def score(self, symbols: list[str], source) -> pd.DataFrame:
        return self.predict(self.latest_rows(symbols, source))

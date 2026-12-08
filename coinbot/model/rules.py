"""Readable combination rules: a shallow decision tree fitted on 2017-2023 and
checked leaf by leaf on 2024-2026. Each leaf is an "IF a AND b AND c" rule with
its rise / fall frequencies in both periods.

    python -m coinbot.model.rules --tf 1d 4h 1h
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from coinbot.analysis.report import ko, fmt, pct
from coinbot.config import REPORTS
from coinbot.model import dataset as ds
from coinbot.model.train import feature_list

SPLIT = pd.Timestamp("2024-01-01", tz="UTC")


def leaf_rules(tree: DecisionTreeClassifier, feats: list[str]) -> dict[int, list[str]]:
    t = tree.tree_
    out: dict[int, list[str]] = {}

    def walk(node, conds):
        if t.children_left[node] == -1:
            out[node] = conds
            return
        f, thr = feats[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{ko(f)} ≤ {fmt(thr)}"])
        walk(t.children_right[node], conds + [f"{ko(f)} > {fmt(thr)}"])

    walk(0, [])
    return out


STRIDE = {"1h": 3, "4h": 1, "1d": 1}   # every k-th hourly bar per coin: same statistics, a third of the memory


def load_sample(tf: str) -> pd.DataFrame:
    frames = []
    for p in sorted(ds.dataset_dir(tf).glob("*.parquet")):
        d = pd.read_parquet(p)
        frames.append(d[np.isfinite(d.y_tb)].iloc[::STRIDE.get(tf, 1)])
    df = pd.concat(frames)
    return df.reset_index().rename(columns={"index": "time"}) if "time" not in df.columns else df


def mine(tf: str, depth: int = 4, min_leaf_frac: float = 0.01) -> str:
    df = load_sample(tf)
    feats = [f for f in feature_list(df) if not f.startswith(("hour", "dow"))]
    X = df[feats].to_numpy(np.float32)
    X[np.isnan(X)] = -999
    y = df.y_tb.astype(int).to_numpy()
    is_ = (df.time < SPLIT).to_numpy()
    del df
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(500, int(min_leaf_frac * is_.sum())),
                                  random_state=0)
    tree.fit(X[is_][::3], y[is_][::3])
    leaves = tree.apply(X)
    rules = leaf_rules(tree, feats)
    base = {p: (np.mean(y[m] == 1), np.mean(y[m] == -1)) for p, m in (("is", is_), ("oos", ~is_))}
    rows = []
    for leaf, conds in rules.items():
        m = leaves == leaf
        r = {"rule": " 그리고 ".join(c.replace("-999", "결측") for c in conds)}
        for p, mm in (("is", m & is_), ("oos", m & ~is_)):
            r[f"n_{p}"] = int(mm.sum())
            r[f"up_{p}"] = float(np.mean(y[mm] == 1)) if mm.any() else np.nan
            r[f"dn_{p}"] = float(np.mean(y[mm] == -1)) if mm.any() else np.nan
        r["edge_is"] = r["up_is"] - r["dn_is"] - (base["is"][0] - base["is"][1])
        r["edge_oos"] = r["up_oos"] - r["dn_oos"] - (base["oos"][0] - base["oos"][1])
        rows.append(r)
    t = pd.DataFrame(rows)
    t["abs_is"] = t.up_is - t.dn_is
    t = t.sort_values("abs_is", ascending=False)
    lines = [f"### {tf} 조합 규칙 (결정트리 깊이 {depth}, 2017~2023에서 학습 → 2024~2026에서 검증)", "",
             "| 규칙 | 2017~23 상승/하락 (표본) | 2024~26 상승/하락 (표본) | 검증 |", "|---|---|---|---|"]
    for r in t.itertuples():
        a_is, a_oos = r.up_is - r.dn_is, r.up_oos - r.dn_oos
        if abs(a_is) < 0.05:
            verdict = "중립(쏠림 없음)"
        elif r.n_oos < 300:
            verdict = "검증 표본 부족"
        elif np.sign(a_oos) == np.sign(a_is) and abs(a_oos) > 0.02:
            verdict = ("상승 규칙 유지 ✅" if a_is > 0 else "하락 규칙 유지 ✅")
        else:
            verdict = ("상승 규칙 무너짐 ❌" if a_is > 0 else "하락 규칙 무너짐 ❌")
        lines.append(f"| {r.rule} | {pct(r.up_is)} / {pct(r.dn_is)} ({r.n_is:,}) | "
                     f"{pct(r.up_oos)} / {pct(r.dn_oos)} ({r.n_oos:,}) | {verdict} |")
    lines.append(f"| *(기준)* | {pct(base['is'][0])} / {pct(base['is'][1])} | "
                 f"{pct(base['oos'][0])} / {pct(base['oos'][1])} | |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1d", "4h", "1h"])
    args = ap.parse_args()
    parts = ["# 조합 규칙 (결정트리로 찾은 IF-THEN 규칙)", "",
             "여러 지표를 동시에 고려한 규칙이다. 2017~2023년 데이터로만 나무를 키우고, "
             "그 규칙을 2024~2026년에 그대로 적용했을 때도 상승·하락 쏠림이 유지됐는지 표시했다.", ""]
    for tf in args.tf:
        parts.append(mine(tf))
        parts.append("")
    (REPORTS / "rules_report.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()

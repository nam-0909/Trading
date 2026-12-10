"""Daily paper-trading journal in Korean (reports/paper/), from the bot's state, trade and day files.

    python -m coinbot.live.journal              # the trading day that ended last (09:00 Korean time)
    python -m coinbot.live.journal --final      # adds the end-of-trial evaluation

A trading day is a UTC day: 09:00 to 09:00 Korean time, the same day the bot's daily limits use.
The decision rules for the trial were written down before it started (reports/paper/README.md).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from coinbot.config import ROOT, STATE
from coinbot.live.status import WHY, kst, won

DAY_MS = 86_400_000
OUT = ROOT / "reports" / "paper"
TAG = "coinone_paper"
TRIAL_END = "2027-01-09"            # the user decides on real money after this morning's report
BACKTEST = {                         # config/rules_strategy_coinone.json, Coinone prices (reports/coinone.md)
    "2024.01~2025.06": 0.204, "2025.07~2026.12": -0.030}
DAILY_VOL = 0.006                    # the strategy's daily volatility target


def _load(tag: str, state_dir: Path):
    js = json.loads((state_dir / f"rulebot_state_{tag}.json").read_text(encoding="utf-8"))
    tp, dp = state_dir / f"rulebot_trades_{tag}.csv", state_dir / f"rulebot_days_{tag}.csv"
    trades = pd.read_csv(tp) if tp.exists() else pd.DataFrame(columns=["exit_ms", "pnl"])
    days = pd.read_csv(dp) if dp.exists() else pd.DataFrame(columns=["day", "ms", "equity", "btc", "open_positions"])
    return js, trades, days


def daily_table(js: dict, days: pd.DataFrame) -> pd.DataFrame:
    """One row per finished trading day: start and end equity, BTC price at both ends."""
    start_eq, start_ms = js.get("start_equity") or 0.0, js.get("start_ms") or 0
    pts = [(start_ms, start_eq, np.nan)] + [(int(r.ms), float(r.equity), float(r.btc)) for r in days.itertuples()]
    pts = sorted({p[0]: p for p in pts}.values())
    rows = []
    for (t0, e0, b0), (t1, e1, b1) in zip(pts[:-1], pts[1:]):
        rows.append({"day": str(pd.Timestamp(t0 // DAY_MS * DAY_MS, unit="ms").date()), "t0": t0, "t1": t1,
                     "eq0": e0, "eq1": e1, "btc0": b0, "btc1": b1})
    return pd.DataFrame(rows)


def journal(day: str | None = None, tag: str = TAG, state_dir: Path = STATE, final: bool = False,
            now_ms: int | None = None) -> tuple[str, str]:
    """Returns (trading day, markdown)."""
    js, trades, days = _load(tag, state_dir)
    tab = daily_table(js, days)
    if not len(tab):
        raise SystemExit("아직 끝난 거래일이 없습니다 (첫 하루가 지나지 않았음).")
    row = tab.iloc[-1] if day is None else tab[tab.day == day].iloc[0]
    tab = tab[tab.t0 <= row.t0]
    t0, t1 = int(row.t0), int(row.t1)
    today = trades[(trades["exit_ms"] >= t0) & (trades["exit_ms"] < t1)] if len(trades) else trades
    upto = trades[trades["exit_ms"] < t1] if len(trades) else trades
    start = float(tab.eq0.iloc[0])
    curve = np.r_[start, tab.eq1.to_numpy()]
    dd = float((curve / np.maximum.accumulate(curve) - 1).min())
    dret = tab.eq1 / tab.eq0 - 1
    n_days = (t1 - int(tab.t0.iloc[0])) / DAY_MS
    b_first = next((b for b in np.r_[tab.btc0.to_numpy(), tab.btc1.to_numpy()] if np.isfinite(b)), np.nan)
    lines = [f"# 모의매매 일지 {row.day} (한국시간 {kst(t0)} ~ {kst(t1)})", "",
             "가짜 돈 100만원, 코인원 비트코인, `config/rules_strategy_coinone.json`. 실제 돈은 움직이지 않았다.", "",
             "## 오늘", "",
             f"- 평가금액: {won(row.eq0)} → **{won(row.eq1)}** ({won(row.eq1 - row.eq0, True)}, "
             f"{100 * (row.eq1 / row.eq0 - 1):+.2f}%)"]
    if np.isfinite(row.btc0) and np.isfinite(row.btc1):
        lines.append(f"- 비트코인 가격: {won(row.btc0)} → {won(row.btc1)} ({100 * (row.btc1 / row.btc0 - 1):+.2f}%)")
    if len(today):
        win = int((today.pnl > 0).sum())
        lines.append(f"- 끝난 거래 {len(today)}건: 이익 {win}건, 손실 {len(today) - win}건, 합계 {won(today.pnl.sum(), True)}")
    else:
        lines.append("- 끝난 거래 없음 (신호가 없었거나 아직 들고 있음)")
    lines += ["", "## 시작부터 누적", "",
              f"- {kst(int(tab.t0.iloc[0]))}부터 {n_days:.1f}일: {won(start)} → **{won(row.eq1)}** "
              f"({won(row.eq1 - start, True)}, {100 * (row.eq1 / start - 1):+.2f}%)",
              f"- 수익 난 날 {int((dret > 0).sum())}일, 손실 난 날 {int((dret < 0).sum())}일, 변화 없는 날 {int((dret == 0).sum())}일",
              f"- 가장 좋았던 날 {100 * dret.max():+.2f}%, 가장 나빴던 날 {100 * dret.min():+.2f}%, 최고점 대비 최대 낙폭 {100 * dd:.2f}%",
              f"- 끝난 거래 {len(upto)}건 (하루 평균 {len(upto) / max(n_days, 1e-9):.1f}건), "
              f"이익 {int((upto.pnl > 0).sum()) if len(upto) else 0}건"]
    if np.isfinite(b_first) and np.isfinite(row.btc1):
        lines.append(f"- 같은 기간 비트코인 그냥 보유: {100 * (row.btc1 / b_first - 1):+.2f}%")
    exp = "; ".join(f"{k} 연 {100 * v:+.1f}% → 같은 일수면 {100 * ((1 + v) ** (n_days / 365) - 1):+.2f}%"
                    for k, v in BACKTEST.items())
    lines += [f"- 과거 계산과 비교: {exp}. 하루 변동이 약 {100 * DAILY_VOL:.1f}%라서 {n_days:.0f}일이면 "
              f"±{100 * DAILY_VOL * np.sqrt(max(n_days, 1)):.1f}% 정도는 운으로도 흔들린다."]
    if len(today):
        lines += ["", "## 오늘 끝난 거래", "", "| 산 시각 | 판 시각 | 규칙 | 산 가격 | 판 가격 | 손익 | 이유 |",
                  "|---|---|---|---|---|---|---|"]
        for r in today.itertuples():
            lines.append(f"| {kst(r.opened_ms)} | {kst(r.exit_ms)} | {r.tf_min}분봉 {r.rule} | "
                         f"{won(r.entry)} | {won(r.exit)} | {won(r.pnl, True)} | {WHY.get(r.why, r.why)} |")
    now_ms = now_ms or int(time.time() * 1000)
    gap = (now_ms - js.get("last_ms", 0)) / 60_000
    lines += ["", "## 봇 점검", "",
              f"- 마지막 갱신 {kst(js.get('last_ms', 0))}" + (" (정상)" if gap <= 5 else f" ⚠ {gap:.0f}분 갱신 없음"),
              f"- 지금 열려 있는 규칙 포지션 {len(js.get('vpos', {}))}개"]
    if final:
        lines += ["", final_section(tab, upto, start, float(row.eq1), dd, n_days)]
    return str(row.day), "\n".join(lines) + "\n"


def final_section(tab: pd.DataFrame, upto: pd.DataFrame, start: float, end: float, dd: float, n_days: float) -> str:
    dret = tab.eq1 / tab.eq0 - 1
    worst = float(dret.min())
    ret = end / start - 1
    band = DAILY_VOL * np.sqrt(max(n_days, 1))
    checks = [
        ("하루 손실이 -3%(설정한 한도)를 넘은 날이 없다", worst > -0.03, f"가장 나빴던 날 {100 * worst:+.2f}%"),
        ("최고점 대비 낙폭이 -8%(과거 7년 최악 -8.3%) 안이다", dd > -0.08, f"최대 낙폭 {100 * dd:.2f}%"),
        ("하루 평균 거래가 과거 계산처럼 2~6건이다", 2 <= len(upto) / max(n_days, 1e-9) <= 6,
         f"하루 평균 {len(upto) / max(n_days, 1e-9):.1f}건"),
        ("수익률이 멈춤 기준 -5%보다 낫다", ret > -0.05, f"{100 * ret:+.2f}% (운으로 흔들리는 폭 ±{100 * band:.1f}%)"),
    ]
    out = ["## 시험 기간 최종 평가 (미리 정한 기준)", "",
           "| 기준 | 결과 | 통과 |", "|---|---|---|"]
    out += [f"| {name} | {val} | {'통과' if ok else '**실패**'} |" for name, ok, val in checks]
    out += ["", "- 한 달 수익률만으로 전략이 좋다/나쁘다를 판단할 수는 없다. 위 기준은 '봇이 설계대로 움직였나'와 "
            "'위험이 한도 안에 있었나'를 본다.",
            "- 실제 돈을 넣기 전에 다시 확인할 것: 코인원 수수료가 여전히 0%인지(0.05%면 과거 계산이 크게 나빠진다), "
            "코인원 키를 출금 권한 없이 만들었는지, 처음에는 일부 금액으로 시작하는지.",
            "- 모든 기준을 통과해도 수익을 보장하지 않는다. 2025.07 이후 같은 하락장이면 이 전략은 연 -3% 정도였다."]
    return "\n".join(out)


def update_index(tag: str = TAG, state_dir: Path = STATE) -> str:
    js, trades, days = _load(tag, state_dir)
    tab = daily_table(js, days)
    head = (OUT / "README.md").read_text(encoding="utf-8").split("## 날짜별 성적")[0] if (OUT / "README.md").exists() else ""
    lines = [head.rstrip(), "", "## 날짜별 성적", "", "| 거래일 (09시~09시) | 손익 | 수익률 | 끝난 거래 | 평가금액 | 누적 |",
             "|---|---|---|---|---|---|"]
    start = float(tab.eq0.iloc[0]) if len(tab) else 0.0
    for r in tab.itertuples():
        n = int(((trades["exit_ms"] >= r.t0) & (trades["exit_ms"] < r.t1)).sum()) if len(trades) else 0
        lines.append(f"| [{r.day}]({r.day}.md) | {won(r.eq1 - r.eq0, True)} | {100 * (r.eq1 / r.eq0 - 1):+.2f}% | {n}건 | "
                     f"{won(r.eq1)} | {100 * (r.eq1 / start - 1):+.2f}% |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=None, help="trading day (UTC date); default: the last finished one")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    day, md = journal(a.day, a.tag, final=a.final)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{day}.md").write_text(md, encoding="utf-8")
    (OUT / "README.md").write_text(update_index(a.tag), encoding="utf-8")
    for kind in ("trades", "days"):              # raw record kept in git, not only in the bot's state folder
        src = STATE / f"rulebot_{kind}_{a.tag}.csv"
        if src.exists():
            shutil.copyfile(src, OUT / f"{kind}.csv")
    print(md)
    print(f"[saved] reports/paper/{day}.md")


if __name__ == "__main__":
    main()

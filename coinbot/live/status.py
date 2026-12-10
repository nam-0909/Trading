"""Korean status report of a running (or stopped) rule bot, from its state and trade files.

    python -m coinbot.live.status                     # 코인원 모의매매 (coinone_paper)
    python -m coinbot.live.status --tag coinone_live  # 코인원 실제 돈

Days follow the bot: a day starts at 00:00 UTC = 09:00 Korean time.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from coinbot.config import STATE

WHY = {"signal": "규칙 신호로 청산", "max hold": "보유 기간 끝", "stop": "손절", "tp": "익절", "take profit": "익절",
       "kill switch": "하루 손실 한도(킬 스위치)", "profit lock": "하루 수익 확정", "flatten": "사용자 청산",
       "closed by exchange": "거래소에서 청산됨"}
KST = "Asia/Seoul"


def won(x: float, sign: bool = False) -> str:
    return f"{x:+,.0f}원" if sign else f"{x:,.0f}원"


def kst(ms: int) -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert(KST).strftime("%m-%d %H:%M")


def report(tag: str = "coinone_paper", state_dir: Path = STATE, now_ms: int | None = None, recent: int = 8) -> str:
    sp, tp = state_dir / f"rulebot_state_{tag}.json", state_dir / f"rulebot_trades_{tag}.csv"
    if not sp.exists():
        return f"아직 기록이 없습니다 ({sp.name}). 봇이 시작되지 않았거나 첫 1분이 지나지 않았습니다."
    js = json.loads(sp.read_text(encoding="utf-8"))
    now_ms = now_ms or int(time.time() * 1000)
    book = js.get("broker") or {}
    eq = None
    if "cash" in book:                                   # paper account: cash + coin at the last price
        eq = book["cash"] + sum(q * book.get("px", {}).get(s, 0.0) for s, q in book.get("qty", {}).items())
    start = js.get("start_equity") or js.get("day_start") or 0.0
    lines = [f"[{tag}] 봇 상태 (한국시간 {kst(now_ms)} 기준)"]
    if js.get("start_ms"):
        lines.append(f"- 시작: {kst(js['start_ms'])}, 시작 금액 {won(start)}")
    if eq is not None and start:
        lines.append(f"- 지금 평가금액: {won(eq)} ({won(eq - start, True)}, {100 * (eq / start - 1):+.2f}%)")
        if js.get("day_start"):
            d = eq - js["day_start"]
            lines.append(f"- 오늘(오전 9시부터) 손익: {won(d, True)} ({100 * d / js['day_start']:+.2f}%)")
        held = {s: q for s, q in book.get("qty", {}).items() if q}
        if held:
            for s, q in held.items():
                px = book.get("px", {}).get(s, 0.0)
                lines.append(f"- 들고 있는 비트코인: {q:.6f} BTC (평가 {won(q * px)}, 현재가 {won(px)})")
        else:
            lines.append("- 들고 있는 비트코인: 없음 (전부 현금)")
    lines.append(f"- 열려 있는 규칙 포지션: {len(js.get('vpos', {}))}개")
    last = js.get("last_ms", 0)
    if last:
        gap = (now_ms - last) / 60_000
        lines.append(f"- 마지막 갱신: {kst(last)}" + (f"  ⚠ {gap:.0f}분 동안 갱신 없음: 봇이 멈췄을 수 있습니다"
                                                    if gap > 5 else ""))
    if tp.exists():
        t = pd.read_csv(tp)
        if len(t):
            today = t[t["exit_ms"] // 86_400_000 == now_ms // 86_400_000]
            win = int((t["pnl"] > 0).sum())
            lines.append(f"- 끝난 거래: 전체 {len(t)}건 (이익 {win}건, 손실 {len(t) - win}건, 합계 {won(t['pnl'].sum(), True)}), "
                         f"오늘 {len(today)}건 ({won(today['pnl'].sum(), True)})")
            lines += ["", "최근 거래:", "| 산 시각 | 판 시각 | 규칙 | 산 가격 | 판 가격 | 손익 | 이유 |", "|---|---|---|---|---|---|---|"]
            for r in t.tail(recent).iloc[::-1].itertuples():
                lines.append(f"| {kst(pd.Timestamp(r.opened).value // 10**6)} | {kst(r.exit_ms)} | {r.tf_min}분봉 | "
                             f"{won(r.entry)} | {won(r.exit)} | {won(r.pnl, True)} | {WHY.get(r.why, r.why)} |")
        else:
            lines.append("- 끝난 거래: 아직 없음")
    else:
        lines.append("- 끝난 거래: 아직 없음")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="coinone_paper")
    ap.add_argument("--recent", type=int, default=8)
    a = ap.parse_args()
    print(report(a.tag, recent=a.recent))


if __name__ == "__main__":
    main()

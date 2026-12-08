"""reports/backtest_report.md from data/bt_result_<tf>.json."""
from __future__ import annotations

import json

from coinbot.config import DATA, REPORTS

TF_KO = {"1h": "1시간봉 모델", "4h": "4시간봉 모델", "1d": "1일봉 모델"}
PERIOD_KO = {"selection_2021_2023": "설정 선택 구간 2021~2023", "holdout_2024_2026": "**최종 검증 2024~2026 (미사용 데이터)**",
             "all_2021_2026": "전체 2021~2026"}


def pct(x, sign=True):
    return f"{100 * x:+.1f}%" if sign else f"{100 * x:.1f}%"


def section(r: dict) -> str:
    tf = r["tf"]
    s = r["strategy"]
    lines = [f"## {TF_KO.get(tf, tf)}", "",
             f"- 선택된 설정: 신호 문턱 P(상승)−P(하락) ≥ **{s['threshold']}**, "
             f"익절 {s['k_tp']}×ATR / 손절 {s['k_sl']}×ATR, 최대 보유 {s['horizon']}봉, "
             f"{'롱+숏' if s['allow_short'] else '롱만'}, 동시 {s['max_positions']}종목, "
             f"대상: {'주요 15개 코인' if s['universe'] == 'majors' else '당시 거래대금 2천만달러/일 이상 전 코인'}",
             "- 비용: 테이커 수수료 0.05%×2, 슬리피지 0.03%×2, 실제 펀딩비. 손절 1회 = 자산의 1% 손실이 되도록 포지션 크기 결정", "",
             "| 구간 | 거래 수 | 총수익 | 연환산 | 최대낙폭 | 샤프 | 승률 | 손익비(PF) | 롱 비중 | 같은 기간 BTC 보유 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["results"].items():
        if k == "risk_ladder_holdout":
            continue
        m = v["metrics"]
        if not m.get("trades"):
            lines.append(f"| {PERIOD_KO[k]} | 0 | | | | | | | | {pct(v['btc_buy_hold'])} |")
            continue
        lines.append(f"| {PERIOD_KO[k]} | {m['trades']} | {pct(m['total_return'])} | {pct(m['cagr'])} | "
                     f"{pct(m['max_drawdown'])} | {m['sharpe']:.2f} | {pct(m['win_rate'], False)} | "
                     f"{m['profit_factor']:.2f} | {pct(m['long_share'], False)} | {pct(v['btc_buy_hold'])} |")
    lad = r["results"].get("risk_ladder_holdout")
    if lad:
        lines += ["", "### 위험 크기별 결과 (2024~2026 최종 검증 구간, 같은 신호)",
                  "손절 1회당 잃는 비율을 키우면 포지션(레버리지)이 커진다. 수익과 낙폭이 함께 커지는 것을 확인할 것.", "",
                  "| 손절 1회 손실 | 총 노출 상한 | 총수익 | 연환산 | 최대낙폭 | 샤프 |", "|---|---|---|---|---|---|"]
        for m in lad:
            if not m.get("trades"):
                continue
            lines.append(f"| {pct(m['risk_per_trade'], False)} | {m['max_gross_leverage']:.0f}배 | {pct(m['total_return'])} | "
                         f"{pct(m['cagr'])} | {pct(m['max_drawdown'])} | {m['sharpe']:.2f} |")
    yr = r["results"]["all_2021_2026"].get("yearly", {})
    if yr:
        lines += ["", "연도별 수익: " + ", ".join(f"{y}년 {pct(v)}" for y, v in sorted(yr.items()))]
    lines += ["", f"![{tf} 자산 곡선](img/equity_{tf}.png)", "",
              "### 예측이 실제로 맞았나 (2024~2026, 모든 코인-시점)", r["calibration"], ""]
    return "\n".join(lines)


def build() -> str:
    parts = ["# 백테스트 결과", "",
             "모델의 예측은 전부 **워크포워드**로 만들었다: 반년마다 그 시점 이전 데이터로만 다시 학습하고 다음 반년을 예측했다. "
             "매매 설정(문턱·익절/손절·롱숏·종목 수)은 2021~2023 구간에서만 골랐고, **2024~2026 구간은 설정을 고른 뒤 한 번만 돌린 "
             "최종 시험**이다. 그래서 2024~2026 숫자가 실제 기대치에 가장 가깝다.", ""]
    for tf in ("1d", "4h", "1h"):
        p = DATA / f"bt_result_{tf}.json"
        if p.exists():
            parts.append(section(json.loads(p.read_text())))
    text = "\n".join(parts)
    (REPORTS / "backtest_report.md").write_text(text)
    return text


if __name__ == "__main__":
    print(build())

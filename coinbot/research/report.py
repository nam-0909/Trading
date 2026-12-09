"""Korean report of the timeframe-ladder rule research: reports/rules_research.md

    python -m coinbot.research.report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from coinbot.config import DERIVED, ROOT

OUT = DERIVED / "research"            # first study: 25 coins with 1m history
PIT = DERIVED / "research_pit"        # multi-coin study: coins picked each day by trailing traded value
BTC = DERIVED / "research_btc"        # the bot's strategy: BTC only

REPORT = ROOT / "reports" / "rules_research.md"
SIDE = {"long": "롱", "short": "숏", "both": "롱+숏"}


def tf_name(k: int) -> str:
    if k % 10080 == 0:
        return f"{k // 10080}주봉"
    if k % 1440 == 0:
        return f"{k // 1440}일봉"
    if k % 60 == 0:
        return f"{k // 60}시간봉"
    if k > 60 and k % 30 == 0:
        return f"{k / 60:g}시간봉"
    return f"{k}분봉"


def pct(x, nd=1, sign=True) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{100 * x:+.{nd}f}%" if sign else f"{100 * x:.{nd}f}%"


def load_json(name: str, d=None) -> dict | None:
    p = (d or OUT) / name
    return json.loads(p.read_text()) if p.exists() else None


def tf_table() -> str:
    rows = []
    for p in sorted(OUT.glob("summary_*m.parquet"), key=lambda p: int(p.stem.split("_")[1][:-1])):
        k = int(p.stem.split("_")[1][:-1])
        df = pd.read_parquet(p)
        df = df[df["mode"] == "market"]
        ok = df[df.IS_trades >= 250]
        if not len(ok):
            continue
        b = ok.sort_values("IS_sharpe", ascending=False).iloc[0]
        pos_val = (ok.sort_values("IS_sharpe", ascending=False).head(20).VAL_sharpe > 0).mean()
        rows.append(f"| {tf_name(k)} | {(df.IS_mean_bp > 0).mean() * 100:.0f}% | {b.rule} ({SIDE[b.side]}) | "
                    f"{b.IS_sharpe:.2f} | {b.VAL_sharpe:.2f} | {b.IS_mean_bp:.1f} | {pos_val * 100:.0f}% |")
    head = ("| 시간 단위 | 비용 후 거래당 평균이 플러스인 후보 비율 | 2017~2023 최고 규칙 | 그 규칙 샤프 (2017~2023) | "
            "같은 규칙 샤프 (2024~2025.6, 미사용) | 거래당 순수익 bp | 상위 20개 중 2024~2025에도 플러스 |\n"
            "|---|---|---|---|---|---|---|\n")
    return head + "\n".join(rows)


def period_table(res: dict, names=("IS", "VAL", "TEST", "ALL"), test_label: str | None = None,
                 val_label: str | None = None) -> str:
    label = {"IS": "2017~2023 (규칙·설정 선택)", "VAL": val_label or "2024.01~2025.06 (시간 단위 선택)",
             "TEST": test_label or "**2025.07~2026.12 (최종 시험, 한 번만)**", "ALL": "전체",
             "PRE2017": "2014~2016 (다른 거래소 기록)"}
    out = ["| 구간 | 연환산 | 샤프 | 수익 난 날 (거래한 날 중) | 최악의 날 | 최악의 주 | 최악의 달 | 수익 난 달 | 최대 낙폭 | -2% 넘게 잃은 날 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        st = res["periods"].get(n)
        if not st:
            continue
        out.append(f"| {label[n]} | {pct(st['cagr'])} | {st['sharpe']:.2f} | {pct(st['pos_days_traded'], 0, False)} | "
                   f"{pct(st['worst_day'], 2)} | {pct(st['worst_week'], 2)} | {pct(st['worst_month'], 2)} | "
                   f"{pct(st['pos_months'], 0, False)} | {pct(st['max_drawdown'])} | {st['days_below_-2pct']}일 |")
    return "\n".join(out)


def rules_table(sel: dict) -> list[str]:
    lines = ["| 시간 단위 | 규칙 (계열) | 방향 | 비중 | 2017~2023 샤프 | 2024~2025.6 샤프 | 거래당 순수익(bp, 2017~2023) |",
             "|---|---|---|---|---|---|---|"]
    for c in sel["chosen"]:
        for r in c["rules"]:
            lines.append(f"| {tf_name(c['tf_min'])} | {r['rule']} ({r['family']}) | {SIDE[r['side']]} | {r['weight']:.2f} | "
                         f"{r['IS_sharpe']:.2f} | {r['VAL_sharpe']:.2f} | {r['IS_mean_bp']:.1f} |")
    return lines


def stress_rows(items: list[tuple[dict, str]]) -> list[str]:
    lines = ["| 조건 | 구간 | 연환산 | 샤프 | 최악의 날 | 최대 낙폭 | 수익 난 날 |", "|---|---|---|---|---|---|---|"]
    for j, t in items:
        for n in ("VAL", "TEST"):
            st = j["periods"].get(n)
            if st:
                lines.append(f"| {t} | {n} | {pct(st['cagr'])} | {st['sharpe']:.2f} | {pct(st['worst_day'], 2)} | "
                             f"{pct(st['max_drawdown'])} | {pct(st['pos_days_traded'], 0, False)} |")
    return lines


def final_section() -> list[str]:
    sel, base = load_json("selection.json", PIT), load_json("portfolio_pit_top25.json", PIT)
    if not (sel and base):
        return []
    r = base["risk"]
    test_label = "2025.07~2026.12 (최종 시험; 검수 중 여러 번 봤음)"
    lines = ["## 여러 코인 전략: 그날그날 고른 코인으로 다시 찾은 규칙 (config/rules_strategy_top25.json)",
             "> 비트코인 하나만 거래하기로 한 뒤로 봇의 기본 설정은 위의 비트코인 전략이다. 이 전략은 "
             "`--strategy config/rules_strategy_top25.json`으로 쓸 수 있게 남겨 두었다.", "",
             "아래 '코인 선택 편향 검사'에서 25개 고정 목록이 결과를 부풀린 것이 드러나서, 규칙 탐색부터 다시 했다. "
             "바이낸스 현물 716개 코인(상장폐지 포함)의 1시간봉 전체로, **매일 그 전 30일 거래대금 상위 25개 코인**에서만 "
             "거래를 열도록 하고 1시간~1주봉 11개 시간 단위 × 494개 규칙 × 3방향을 다시 돌렸다. "
             "규칙은 코인 기록이 300봉 이상 쌓인 뒤에만 진입한다(봇과 같은 조건). 고르는 순서와 기준은 처음과 같다: "
             "2017~2023으로 규칙 선택 → 2024.01~2025.06으로 시간 단위 선택(최대 5개) → 2025.07~ 확인.", "",
             "고른 시간 단위: " + ", ".join(tf_name(c["tf_min"]) for c in sel["chosen"])
             + (f" — 기준(2017~2023 조건 + 2024.01~2025.06 샤프 플러스 + 서로 1.5배 이상 떨어진 시간 단위)을 통과한 것이 "
                f"{len(sel['chosen'])}개뿐이라 5개를 채우지 않았다." if len(sel["chosen"]) < 5 else ""), ""]
    lines += rules_table(sel) + [""]
    lines += [f"- 레버리지 {base['leverage']:.2f}배 (2017~2023 하루 변동성 {pct(r['target_daily_vol'], 1, False)} 목표), "
              f"하루 확정 손실 {pct(r['daily_cap'], 0, False)}면 신규 진입 중단, 평가손익 포함 {pct(r['kill'], 0, False)}면 "
              f"전부 청산(킬 스위치), 최고점 대비 -{100 * r['dd']:.0f}%면 절반 크기, -{200 * r['dd']:.0f}%면 {r['pause_days']}일 휴식.",
              f"- 거래 {base['trades_taken']:,}건 (킬 스위치로 중간 청산 {base['trades_cut_by_kill_switch']:,}건)", "",
              period_table(base, test_label=test_label), "",
              "연도별: " + ", ".join(f"{y}년 {pct(v['total_return'])}" for y, v in base["years"].items()), "",
              "최근 24개월: " + ", ".join(f"{k} {pct(v)}" for k, v in base["months_recent"].items()), ""]
    stress = [("portfolio_pit_top25_nocap.json", "손실 한도·킬 스위치 끔"),
              ("portfolio_pit_top25_x2.json", "슬리피지 2배"), ("portfolio_pit_top25_x3.json", "슬리피지 3배"),
              ("portfolio_pit_top25_fund3.json", "롱 펀딩비 3배 (8시간 0.03%)"),
              ("portfolio_pit_top10.json", "코인 상위 10개만"), ("portfolio_pit_top50.json", "코인 상위 50개"),
              ("portfolio_pit_top25_lev2x.json", "레버리지 2배"), ("portfolio_pit_top25_lev4x.json", "레버리지 4배")]
    got = [(load_json(f, PIT), t) for f, t in stress]
    got = [(j, t) for j, t in got if j]
    if got:
        lines += ["### 스트레스 테스트 (최종 전략)", ""] + stress_rows(got) + [
            "", "기본 설정(손실 한도 켬)의 2025.07~ 손실 폭이 작은 것은 2024~2025 낙폭 때문에 낙폭 브레이크(최고점 대비 -5%면 절반 크기)가 "
            "2025.07 이후 내내 켜져 있었기 때문이다. 레버리지 2·4배도 같은 이유로 그 구간에는 절반 크기로 돌았다. "
            "브레이크가 손실을 줄인 대신 반등 수익도 줄였다(브레이크를 끄면 2025.07~ 연 +0.4%, 켜면 -0.8%).", ""]
    leg = load_json("portfolio_pit_legacy.json", PIT)
    if leg and "PRE2017" in leg["periods"]:
        lines += ["### 2017년 이전 (비트스탬프·비트파이넥스, 코인 1~6개)", "", period_table(leg, ("PRE2017",)), "",
                  "연도별: " + ", ".join(f"{y}년 {pct(v['total_return'])}" for y, v in leg["years"].items() if int(y) < 2017), ""]
    par = load_json("parity_real.json", PIT)
    if par:
        lines += ["### 봇 = 연구 코드 (최종 전략)",
                  f"실제 봇 코드로 {par['start']}부터 {par['days']}일을 재생했다(매일 상위 {par['universe']['top_n']}개 코인 선정 포함, "
                  f"그 기간 후보 {par['coins']}개). 연구 시뮬레이터 거래 {par['total']}건 중 **{par['matched']}건 일치**, "
                  f"연구에 없는 봇 거래 {par['extra']}건.", ""]
    return lines


def btc_section() -> list[str]:
    sel, pre = load_json("selection.json", BTC), load_json("portfolio_btc_final.json", BTC)
    base = load_json("portfolio_btc_final_traders.json", BTC) or pre     # with the filters adopted from traders.md
    if not (sel and base):
        return []
    r = base["risk"]
    g = (pre or {}).get("grid") or {}
    S2 = "btc2_" if base is not pre else "btc_"
    test_label = "2025.07~2026.12 (확인 구간)"
    lines = ["## 봇이 쓰는 전략: 비트코인 하나만 (config/rules_strategy.json)",
             "원칙 2 **비트코인(BTCUSDT) 하나만 거래**, 원칙 1 **하루 단위로 보고 수익은 최대로, 손실은 최소로**에 맞춰 다시 만들었다.", "",
             "1. 비트코인 현물 1분봉 전체(2017.08~2026.12)로 1분봉~1주봉 44개 시간 단위 × 494개 규칙 × 3방향을 다시 돌렸다.",
             f"2. 코인이 하나라 거래 수가 적으므로 규칙 기준만 바꿨다: 2017~2023 거래 {sel['filter']['min_trades']:.0f}건 이상, "
             f"샤프 {sel['filter']['min_sharpe']:.1f} 이상 (나머지: 7년 중 5년 이상 플러스, 거래당 비용 후 "
             f"{sel['filter']['min_mean_bp']:.0f}bp 이상, 수익 난 달 {pct(sel['filter']['min_pos_months'], 0, False)} 이상은 그대로). "
             "이 기준은 2017~2023 숫자만 보고 정했다.",
             "3. 시간 단위는 2024.01~2025.06 성적으로 최대 5개 (서로 1.5배 이상 떨어지고 상관 0.7 이하).",
             f"4. 위험 설정은 2017~2023만 보고 정했다: 최악의 날 -{100 * g.get('max_worst_day', 0.02):.0f}% 이내, "
             f"최대 낙폭 -{100 * g.get('max_mdd', 0.10):.0f}% 이내인 조합 중 **수익(연환산)이 가장 큰 것**. "
             "후보: 하루 변동성 목표 0.3~1.2%, 킬 스위치 2%/3%/없음, 하루 손실 한도 1%/2%/없음, "
             "하루 수익 잠금 +0.5%/1%/2%/3%/없음.", "",
             "고른 시간 단위: " + ", ".join(tf_name(c["tf_min"]) for c in sel["chosen"]), ""]
    if base is not pre and pre:
        lines += [f"5. 그 뒤 코인 투자자 115명을 조사해 원칙을 시험했고([`traders.md`](traders.md)), 두 가지를 더했다: "
                  "**변동성에 따른 크기 조절**(어제 변동성이 1년 중앙값보다 크면 작게, 0.5~2배)과 **반감기 사이클 필터**"
                  "(반감기 후 0~540일 숏 금지, 540~900일 롱 금지). 채택 기준은 미리 정했다: 같은 위험에서 "
                  "2017~2023과 2024.01~2025.06 **둘 다** 샤프가 좋아지고 가짜 필터(플라시보)보다 나을 것. "
                  "그래서 2024.01~2025.06도 이제 선택에 쓴 기간이다. 레버리지는 같은 위험으로 다시 맞췄다. "
                  f"더하기 전: 2017~2023 연 {pct(pre['periods']['IS']['cagr'])}·샤프 {pre['periods']['IS']['sharpe']:.2f}, "
                  f"2024.01~2025.06 연 {pct(pre['periods']['VAL']['cagr'])}·샤프 {pre['periods']['VAL']['sharpe']:.2f}, "
                  f"2025.07~ 연 {pct(pre['periods']['TEST']['cagr'])}·샤프 {pre['periods']['TEST']['sharpe']:.2f}.", ""]
    lines += rules_table(sel) + [""]
    lock = "없음" if r.get("lock", 1e9) >= 1e8 else f"+{100 * r['lock']:g}%"
    lines += [f"- 레버리지 {base['leverage']:.2f}배 (모든 규칙이 동시에 포지션을 잡았을 때 자본 대비 명목 금액), "
              f"하루 확정 손실 {pct(r['daily_cap'], 0, False)}면 신규 진입 중단, 평가손익 포함 -{100 * r['kill']:g}%면 전부 청산"
              f"(킬 스위치), 평가손익 포함 {lock}면 전부 청산하고 그날 수익 확정(수익 잠금), "
              f"최고점 대비 -{100 * r['dd']:.0f}%면 절반 크기, -{200 * r['dd']:.0f}%면 {r['pause_days']}일 휴식.",
              f"- 거래 {base['trades_taken']:,}건, 킬 스위치 발동 {base.get('days_kill_switch', 0)}일, "
              f"수익 잠금 발동 {base.get('days_profit_lock', 0)}일 (2017~2026 전체)", "",
              period_table(base, test_label=test_label,
                           val_label="2024.01~2025.06 (시간 단위·필터 선택)" if base is not pre else None), "",
              "연도별: " + ", ".join(f"{y}년 {pct(v['total_return'])}" for y, v in base["years"].items()), "",
              "최근 24개월: " + ", ".join(f"{k} {pct(v)}" for k, v in base["months_recent"].items()), ""]
    grid = pd.DataFrame((pre or base).get("risk_grid_in_sample") or [])
    if len(grid):
        sub = grid[(grid.target_daily_vol == r["target_daily_vol"]) & (grid["kill"] == r["kill"])
                   & (grid.daily_cap == r["daily_cap"])]
        lines += ["### 하루 수익 잠금은 도움이 되나? (2017~2023, 필터를 더하기 전 전략, 나머지 설정은 같음)", "",
                  "| 수익 잠금 | 발동한 날 | 연환산 | 샤프 | 최악의 날 | 최대 낙폭 |", "|---|---|---|---|---|---|"]
        for x in sub.itertuples():
            lk = "없음" if x.lock >= 1e8 else f"+{100 * x.lock:g}%"
            lines.append(f"| {lk} | {x.lock_days}일 | {pct(x.cagr)} | {x.sharpe:.2f} | {pct(x.worst_day, 2)} | "
                         f"{pct(x.max_drawdown)} |")
        hi = grid[grid.target_daily_vol == grid.target_daily_vol.max()]
        lines += ["", "잠금을 +0.5~1%로 낮게 걸면 수익이 크게 준다: 이 규칙들은 이기는 날 크게 벌고 지는 날 조금씩 잃는 구조라서, "
                  "잠금이 큰 수익의 날을 잘라 버린다. 위험을 키울수록 더 그렇다(하루 변동성 "
                  f"{pct(hi.target_daily_vol.iloc[0], 1, False)} 목표에서 잠금 없음 연 {pct(hi[hi['lock'] >= 1e8].cagr.max())}, "
                  f"+0.5% 잠금 연 {pct(hi[hi['lock'] == 0.005].cagr.max())}). "
                  "고른 설정의 +3% 잠금은 거의 발동하지 않아서 결과에 미치는 영향이 작다 — '매일 조금씩 확정'은 이 전략에 맞지 않는다.", ""]
    stress = [(f"portfolio_{S2}nocap.json", "손실 한도·킬 스위치·잠금 끔"), (f"portfolio_{S2}nolock.json", "수익 잠금만 끔"),
              (f"portfolio_{S2}x2.json", "슬리피지 2배"), (f"portfolio_{S2}x3.json", "슬리피지 3배"),
              (f"portfolio_{S2}fund3.json", "롱 펀딩비 3배 (8시간 0.03%)"),
              (f"portfolio_{S2}um.json", "선물 가격으로 신호·체결 (2019.09~)"), (f"portfolio_{S2}lev2x.json", "레버리지 2배")]
    got = [(load_json(f, BTC), t) for f, t in stress]
    got = [(j, t) for j, t in got if j]
    if got:
        lines += ["### 스트레스 테스트 (비트코인 전략)", ""] + stress_rows(got) + [""]
        if base.get("days_kill_switch", 0) == 0:
            lines += ["손실 한도·킬 스위치를 꺼도 결과가 같은 것은 이 전략이 백테스트에서 그 한도에 한 번도 닿지 않았기 때문이다"
                      "(평가손익 포함 하루 -2%에 닿은 날이 없음). 한도는 백테스트에 없던 날을 위한 보험이다.", ""]
    leg = load_json(f"portfolio_{S2}legacy.json", BTC)
    if leg and "PRE2017" in leg["periods"]:
        lines += ["### 2017년 이전 (비트스탬프 비트코인, 규칙 선택에 안 쓴 기간)", "", period_table(leg, ("PRE2017",)), "",
                  "연도별: " + ", ".join(f"{y}년 {pct(v['total_return'])}" for y, v in leg["years"].items() if int(y) < 2017), ""]
    par = load_json("parity_real.json", BTC)
    par2 = load_json("parity_traders.json", BTC)
    if par2 and base is not pre:
        lines += ["### 봇 = 연구 코드 (비트코인 전략, 필터 포함)"]
        for w in par2["windows"]:
            lines.append(f"- 실제 봇 코드로 {w['start']}부터 {w['days']}일을 실제 1분봉으로 재생: 연구 시뮬레이터 거래 {w['total']}건 중 "
                         f"**{w['matched']}건 일치**, 연구에 없는 봇 거래 {w['extra']}건, 필터가 막은 거래 {w['blocked_by_filter']}건.")
        lines.append("")
    elif par:
        lines += ["### 봇 = 연구 코드 (비트코인 전략)",
                  f"실제 봇 코드로 {par['start']}부터 {par['days']}일을 실제 1분봉으로 재생했다. 연구 시뮬레이터 거래 "
                  f"{par['total']}건 중 **{par['matched']}건 일치**, 연구에 없는 봇 거래 {par['extra']}건.", ""]
    strat_p = ROOT / "config" / "rules_strategy.json"
    if strat_p.exists():
        st = json.loads(strat_p.read_text())
        if st.get("symbols") == ["BTCUSDT"]:
            m = min(x["share"] for x in st["slots"]) * st["leverage"]
            vs = " (변동성 배수 1배일 때)" if st.get("vol_size") else ""
            lo = (f" 변동성 크기 조절로 배수가 0.5배인 날은 {200 / m:,.0f} USDT, 거기에 낙폭 브레이크까지 겹치면 {400 / m:,.0f} USDT."
                  if st.get("vol_size") else f" 낙폭 브레이크로 절반 크기일 때는 {200 / m:,.0f} USDT.")
            lines += ["### 필요한 자본",
                      f"바이낸스 BTCUSDT 선물의 최소 주문은 100 USDT다. 가장 작은 규칙 한 건이 자본의 {pct(m, 1, False)}{vs}라서, "
                      f"그 주문이 100 USDT를 넘으려면 자본 **약 {100 / m:,.0f} USDT**가 필요하다.{lo} "
                      "그보다 작으면 작은 규칙의 주문이 다른 규칙과 합쳐지거나 모였다가 100 USDT를 넘을 때 나가서, "
                      "결과가 백테스트와 조금씩 달라진다(봇은 실제 체결 수량으로 장부를 맞춘다).", ""]
    lines += ["### 솔직한 결론 (비트코인 전략)",
              f"- 2017~2023에는 연 {pct(base['periods']['IS']['cagr'])}였지만, 규칙 선택에는 안 쓰고 시간 단위"
              + ("·필터" if base is not pre else "") + f" 선택에만 쓴 2024.01~2025.06은 "
              f"연 {pct(base['periods']['VAL']['cagr'])}, 2025.07~는 연 {pct(base['periods']['TEST']['cagr'])}다. "
              "최근의 우위는 0 근처다.",
              f"- 수익 난 날은 거래한 날의 {pct(base['periods']['ALL']['pos_days_traded'], 0, False)}뿐이다. "
              "이기는 날 크게, 지는 날 작게 잃는 구조라서 **'매일 수익'은 불가능**하고, 하루 손실을 "
              f"{pct(-base['periods']['ALL']['worst_day'], 1, False)} 안쪽으로 묶는 것까지가 이 설정이 하는 일이다.",
              "- 여러 코인 전략(아래)과 비교해도 최근 성적은 비슷하게 0 근처다. 코인을 하나로 줄여 운영은 단순해졌지만 "
              "분산 효과는 사라졌다.", ""]
    return lines


def main() -> None:
    sel = load_json("selection.json")
    base = load_json("portfolio_spot_x1.json")
    lines = ["# 규칙 탐색 보고서: 1분봉부터 1주봉까지 44개 시간 단위", "",
             "검수 결과는 [`review.md`](review.md). 이 보고서는 세 번의 탐색을 담는다: 맨 앞이 봇이 쓰는 **비트코인 전략**, "
             "그다음이 **여러 코인 전략**(그날그날 고른 코인), 그 뒤가 **1차 탐색**(지금 기준 상위 25개 코인, 사후 선택 편향이 "
             "있었음)과 편향 검사다.", ""]
    lines += btc_section()
    lines += final_section()
    lines += [
        "# 1차 탐색: 25개 고정 코인 (사후 선택 편향 있음)", "",
        "> 이 부분의 표는 검수 전 계산이다. 검수에서 두 가지를 고쳤다: ① 코인 목록이 사후 선택이었다(아래 '코인 선택 편향 검사'), "
        "② 오늘 기준 기록이 300봉 이상인 코인은 과거 첫 봉부터 거래할 수 있게 되어 있었다(미래 정보). ②를 고치면 같은 25개 코인 "
        "기준 2017~2023 +12.0% → +9.8%, 2024~2025.6 +9.1% → +8.5%, 2025.07~ +1.3% → +1.3%였다.", "",
        "## 무엇을 했나",
        "- **데이터**: 바이낸스 현물 25개 코인의 1분봉 전체(2017.07~2026.12.07)에서 모든 시간 단위를 직접 만들었다. "
        "2017년 이전은 바이낸스가 없었으므로 비트스탬프(BTC, 2011~)와 비트파이넥스(LTC·ETH·XRP·ZEC·DASH)의 1분봉으로 따로 확인했다.",
        "- **시간 단위 44개**: 1·2·3…30분봉(1분씩 늘려 가며), 40·45분, 1·1.5·2·3·4·6·8·12시간, 1·2·3일, 1주.",
        "- **규칙 494개 × 롱/숏/양방향**: 볼린저밴드(되돌림·돌파·수축), 이동평균 교차, 돈치안 돌파, RSI·RSI(2), MACD, 스토캐스틱, "
        "켈트너, Z점수, 시계열 모멘텀, 급등락 추종/역추세, 연속 봉, BTC 선행, 눌림목, 박스권, 매수세(테이커) 등 20개 계열 106개, "
        "지정가(메이커) 변형 12개, 그리고 20개 조건(RSI<30, %B<0, 거래량 급증, ADX, 200EMA 위/아래, BTC 추세 등)의 2개 조합 376개를 "
        "새로 만들어 같이 시험했다. 모두 44개 시간 단위 × 25개 코인에 돌렸다(후보 약 6만 5천 개).",
        "- **비용을 모두 뺐다**: 수수료 0.05% + 슬리피지 0.03% (매수·매도 각각), 손절·갭 청산 시 0.02% 추가, 롱은 8시간마다 펀딩 0.01%(숏은 받는 펀딩을 계산하지 않음).",
        "- **과최적화를 막는 순서**: ① 2017~2023 데이터로만 각 시간 단위의 규칙을 고르고(거래 250회 이상, 7년 중 5년 이상 플러스, "
        "코인 60% 이상에서 플러스, 거래당 순수익 6bp 이상), ② 고른 적 없는 2024.01~2025.06 성적으로 시간 단위 5개를 뽑고, "
        "③ 2025.07~2026.12는 마지막에 **한 번만** 돌렸다.",
        "",
        "## 시간 단위별 결과",
        "짧은 시간 단위일수록 거래당 기대수익이 비용(왕복 약 0.16%)보다 작다. 1~5분봉에서 비용 후 플러스인 후보는 거의 없고, "
        "2017~2023에 좋아 보였던 규칙도 2024년 이후에는 크게 마이너스였다.",
        "",
        tf_table(),
        "",
    ]
    if sel:
        lines += ["## 고른 5개 시간 단위와 규칙", ""]
        lines += ["| 시간 단위 | 규칙 (계열) | 방향 | 비중 | 2017~2023 샤프 | 2024~2025.6 샤프 | 거래당 순수익(bp, 2017~2023) |",
                  "|---|---|---|---|---|---|---|"]
        for c in sel["chosen"]:
            for r in c["rules"]:
                lines.append(f"| {tf_name(c['tf_min'])} | {r['rule']} ({r['family']}) | {SIDE[r['side']]} | {r['weight']:.2f} | "
                             f"{r['IS_sharpe']:.2f} | {r['VAL_sharpe']:.2f} | {r['IS_mean_bp']:.1f} |")
        lines += ["", "시간 단위별 묶음(슬리브) 성적:", "",
                  "| 시간 단위 | 2017~2023 샤프 | 수익 난 날 | 2024~2025.6 샤프 | 수익 난 날 | 하루 거래 수 |", "|---|---|---|---|---|---|"]
        for c in sel["chosen"]:
            m = c["metrics"]
            lines.append(f"| {tf_name(c['tf_min'])} | {m['IS']['sharpe']:.2f} | {pct(m['IS']['pos_days'], 0, False)} | "
                         f"{m['VAL']['sharpe']:.2f} | {pct(m['VAL']['pos_days'], 0, False)} | {m['VAL']['per_day']:.1f} |")
        lines.append("")
    if base:
        r = base["risk"]
        lines += ["## 포트폴리오 결과 (매일 시가평가, 비용 포함)", "",
                  f"- 레버리지(전체 노출 배수) {base['leverage']:.2f}배: 2017~2023의 하루 변동성이 {pct(r['target_daily_vol'], 1, False)}가 되도록 정했다.",
                  f"- 하루 손실 한도: 그날 확정 손실이 {pct(r['daily_cap'], 0, False)}에 닿으면 자정(UTC)까지 신규 진입 금지. "
                  f"보유 포지션 평가손익 포함 {pct(r['kill'], 0, False)} 손실이면 전부 청산(킬 스위치, 시뮬레이션은 1시간마다 확인, 봇은 1분마다).",
                  f"- 낙폭 브레이크: 최고점 대비 -{100 * r['dd']:.0f}%면 절반 크기, -{200 * r['dd']:.0f}%면 {r['pause_days']}일 휴식.",
                  f"- 거래 {base['trades_taken']:,}건 (킬 스위치로 중간 청산 {base['trades_cut_by_kill_switch']:,}건)", "",
                  period_table(base), ""]
        yrs = base["years"]
        lines += ["연도별: " + ", ".join(f"{y}년 {pct(v['total_return'])}" for y, v in yrs.items()), ""]
        mr = base["months_recent"]
        lines += ["최근 24개월: " + ", ".join(f"{k} {pct(v)}" for k, v in mr.items()), ""]
    stress = [("portfolio_spot_x2.json", "슬리피지 2배 (0.06%×2)"), ("portfolio_spot_x3.json", "슬리피지 3배 (0.09%×2)"),
              ("portfolio_um_x1.json", "선물(무기한) 가격으로 다시 계산"), ("portfolio_spot_x1_nocap.json", "손실 한도·킬 스위치 끔")]
    got = [(load_json(f), t) for f, t in stress]
    got = [(j, t) for j, t in got if j]
    if got:
        lines += ["## 스트레스 테스트", "", "| 조건 | 구간 | 연환산 | 샤프 | 최악의 날 | 최대 낙폭 | 수익 난 날 |", "|---|---|---|---|---|---|---|"]
        for j, t in got:
            for n in ("VAL", "TEST"):
                st = j["periods"].get(n)
                if st:
                    lines.append(f"| {t} | {n} | {pct(st['cagr'])} | {st['sharpe']:.2f} | {pct(st['worst_day'], 2)} | "
                                 f"{pct(st['max_drawdown'])} | {pct(st['pos_days_traded'], 0, False)} |")
        lines.append("")
    levs = [(load_json(f"portfolio_spot_lev{x}.json"), x) for x in ("0.425", "0.85")]
    levs = [(j, x) for j, x in levs if j]
    if base and levs:
        lines += ["## 레버리지를 키우면", "",
                  "수익도 커지지만 하루 손실·낙폭이 함께 커지고, 킬 스위치가 1시간 안의 급락은 막지 못한다. "
                  "최종 시험 구간에서는 오히려 손실이 났다. 그래서 기본값은 가장 낮은 단계다.", "",
                  "| 레버리지 | 2024~2025.6 연환산 | 그 구간 최악의 날 | 2025.07~ 연환산 | 그 구간 최대 낙폭 | 전체 최악의 날 |",
                  "|---|---|---|---|---|---|"]
        for j, x in [(base, f"{base['leverage']:.2f}")] + levs:
            v, t, a = j["periods"]["VAL"], j["periods"]["TEST"], j["periods"]["ALL"]
            lines.append(f"| {float(x):.2f}배 | {pct(v['cagr'])} | {pct(v['worst_day'], 2)} | {pct(t['cagr'])} | "
                         f"{pct(t['max_drawdown'])} | {pct(a['worst_day'], 2)} |")
        lines.append("")
    uni = [("portfolio_spot1h_25.json", "지금 고른 25개 고정"),
           ("portfolio_allcoins_top25.json", "그날그날 거래대금 상위 25개"),
           ("portfolio_allcoins_top50.json", "그날그날 거래대금 상위 50개"),
           ("portfolio_allcoins_adv20m.json", "하루 평균 거래대금 2천만 달러 이상 전부"),
           ("portfolio_u_top10.json", "그날그날 상위 10개"),
           ("portfolio_u_top10_age365.json", "상장 1년 이상 중 상위 10개"),
           ("portfolio_u_top10_age730.json", "상장 2년 이상 중 상위 10개"),
           ("portfolio_u_top25_age365.json", "상장 1년 이상 중 상위 25개"),
           ("portfolio_u_top25_age730.json", "상장 2년 이상 중 상위 25개"),
           ("portfolio_u_btceth.json", "BTC·ETH 두 개만")]
    got = [(load_json(f), t) for f, t in uni]
    got = [(j, t) for j, t in got if j]
    if got:
        lines += ["## 코인 선택 편향 검사 (가장 중요한 검수 결과)",
                  "위 25개 코인은 **2026년 12월 기준** 거래대금 상위 코인이다. PEPE·SUI·TAO·ENA·WLD처럼 2023~2024년에 크게 올라서 "
                  "지금 큰 코인이 된 것들이 들어 있어, 추세를 따라 사는 규칙에는 유리하게 기울어 있다(사후 선택·생존 편향). "
                  "그래서 같은 15개 규칙·같은 설정을 **상장폐지 코인을 포함한 바이낸스 현물 716개 전체**에서, 그날 이전 30일 거래대금만 보고 "
                  "고른 코인으로 다시 돌렸다(스테이블코인·래핑 코인·레버리지 토큰·2026년 6월부터 상장된 미국 주식 토큰은 제외).", "",
                  "| 코인 고르는 법 | 2017~2023 연환산 (샤프) | 2024~2025.6 연환산 (샤프) | 2025.07~ 연환산 (샤프) | 2025.07~ 최대 낙폭 |",
                  "|---|---|---|---|---|"]
        for j, t in got:
            ps = j["periods"]
            cell = lambda n: f"{pct(ps[n]['cagr'])} ({ps[n]['sharpe']:.2f})" if n in ps else "-"
            lines.append(f"| {t} | {cell('IS')} | {cell('VAL')} | {cell('TEST')} | "
                         f"{pct(ps['TEST']['max_drawdown']) if 'TEST' in ps else '-'} |")
        pit = [j for j, t in got if not t.startswith("지금 고른")]
        fixed = [j for j, t in got if t.startswith("지금 고른")]
        if pit:
            v = [j["periods"]["VAL"]["cagr"] for j in pit if "VAL" in j["periods"]]
            te = [j["periods"]["TEST"]["cagr"] for j in pit if "TEST" in j["periods"]]
            dd = [j["periods"]["ALL"]["max_drawdown"] for j in pit if "ALL" in j["periods"]]
            fx = fixed[0]["periods"] if fixed else None
            lines += ["", f"**해석**: 그날 알 수 있던 정보로 코인을 고르면 같은 규칙의 2024.01~2025.06 성적이 연 {pct(min(v))} ~ {pct(max(v))}, "
                      f"2025.07 이후는 연 {pct(min(te))} ~ {pct(max(te))}였다"
                      + (f" (25개 고정 목록으로는 {pct(fx['VAL']['cagr'])}, {pct(fx['TEST']['cagr'])})" if fx else "")
                      + ". 고정 목록의 좋은 성적은 상당 부분 코인을 사후에 고른 덕이었다. "
                      f"레버리지가 낮아 손실 폭(전체 기간 최대 낙폭 {pct(max(dd))} ~ {pct(min(dd))})은 작았다. "
                      "(이 표는 모두 '코인 기록 300봉 전에는 진입 금지'를 적용해 다시 계산했다.)", ""]
    leg = load_json("portfolio_legacy_x1.json")
    if leg:
        lines += ["## 2017년 이전 (다른 거래소 기록)",
                  "바이낸스 상장 전 비트스탬프·비트파이넥스 1분봉으로, 같은 규칙과 같은 설정을 그대로 돌렸다(2014년부터; 그 전은 거래가 드물고 "
                  "이상 체결가가 있어 뺐다). 당시 코인이 1~4개뿐이라 분산 효과가 작다.", "",
                  period_table(leg, ("PRE2017",)), "",
                  "연도별: " + ", ".join(f"{y}년 {pct(v['total_return'])}" for y, v in leg["years"].items() if int(y) < 2017), ""]
    par = load_json("parity_real.json")
    if par:
        lines += ["## 봇이 연구 코드와 똑같이 매매하는지",
                  f"실제 봇 코드(1분마다 봉 갱신 → 신호 → 가상 포지션 → 코인별 순포지션 주문)로 {par['start']}부터 {par['days']}일을 "
                  f"{par['coins']}개 코인·{par['rules']}개 규칙 그대로 재생했다. 연구용 시뮬레이터가 낸 거래 {par['total']}건 중 "
                  f"**{par['matched']}건이 진입 시각·진입가·청산 시각까지 일치**했다(소요 {par['seconds']}초).", ""]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()

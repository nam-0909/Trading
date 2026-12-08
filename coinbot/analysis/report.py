"""Write the Korean pattern report (reports/pattern_report.md + charts) from the statistics."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from coinbot.config import DERIVED, REPORTS

PAT_DIR = DERIVED / "patterns"
IMG = REPORTS / "img"
UP_RED, DN_BLUE = "#ec4647", "#257de0"     # Korean convention: red = rise, blue = fall
IS_C, OOS_C = "#257de0", "#f47230"
TF_ORDER = ["1m", "5m", "1h", "1d", "1w", "1M"]
TF_KO = {"1m": "1분봉", "5m": "5분봉", "1h": "1시간봉", "1d": "1일봉", "1w": "7일봉(주봉)", "1M": "30일봉(월봉)"}
TF_BAR = {"1m": "분", "5m": "×5분", "1h": "시간", "1d": "일", "1w": "주", "1M": "개월"}
MIN_N = {"1m": 200_000, "5m": 60_000, "1h": 30_000, "1d": 3_000, "1w": 500, "1M": 150}

PREFIX = {"m15_": "15분봉 ", "h1_": "1시간봉 ", "h4_": "4시간봉 ", "d1_": "일봉 ", "w1_": "주봉 ",
          "mo1_": "월봉 ", "btc_": "BTC "}
NAMES = {
    "natr": "변동성(ATR/가격)", "rsi14": "RSI(14)", "rsi6": "RSI(6)", "macd_n": "MACD(ATR 단위)",
    "macd_hist_n": "MACD 히스토그램", "macd_cross": "MACD 교차(+1 골든/-1 데드)", "bb_pctb": "볼린저 %B",
    "bb_width": "볼린저 밴드폭", "bb_width_rank": "밴드폭 백분위(120봉)", "adx": "ADX(추세강도)",
    "di_diff": "+DI − −DI", "stoch_k": "스토캐스틱 %K", "stoch_kd": "스토캐스틱 %K−%D", "willr": "윌리엄스 %R",
    "cci": "CCI", "mfi": "MFI(자금흐름)", "ema_stack": "이평 정배열 점수(-2~+2)",
    "rv_24": "실현변동성(24봉)", "rv_ratio": "단기/장기 변동성 비율", "vol_z20": "거래량 z점수(20봉)",
    "vol_ratio_50": "거래량/50봉 평균", "taker_ratio": "시장가 매수 비중", "taker_ratio_ma6": "시장가 매수 비중(6봉 평균)",
    "taker_ratio_z": "시장가 매수 비중 z점수", "trades_z": "체결 건수 z점수", "obv_slope": "OBV 기울기",
    "streak": "연속 양봉(+)/음봉(−) 개수", "body_n": "캔들 몸통(ATR 단위)", "upper_wick": "윗꼬리 비율",
    "lower_wick": "아랫꼬리 비율", "clv": "종가 위치(봉 안)", "div_rsi": "RSI 다이버전스(+1 상승/-1 하락)",
    "fng": "공포·탐욕 지수", "fng_chg7": "공포·탐욕 7일 변화", "funding": "펀딩비", "funding_ma3": "펀딩비(3회 평균)",
    "hour": "시각(UTC)", "dow": "요일(0=월)",
    "pat_doji": "도지 캔들", "pat_hammer": "망치형(하락 후)", "pat_shooting_star": "유성형(상승 후)",
    "pat_bull_engulf": "상승 장악형", "pat_bear_engulf": "하락 장악형", "pat_morning_star": "샛별형",
    "pat_evening_star": "석별형", "pat_three_soldiers": "적삼병", "pat_three_crows": "흑삼병",
    "pat_inside_bar": "인사이드 바", "pat_outside_bar": "아웃사이드 바", "pat_breakout_20": "20봉 고점 돌파",
    "pat_breakdown_20": "20봉 저점 이탈", "pat_golden_cross": "골든크로스(EMA50>200)",
    "pat_death_cross": "데드크로스(EMA50<200)", "pat_big_up": "장대 양봉", "pat_big_down": "장대 음봉",
}
for n in (1, 3, 6, 12, 24, 72):
    NAMES[f"ret_{n}"] = f"직전 {n}봉 수익률"
    NAMES[f"zret_{n}"] = f"직전 {n}봉 수익률(변동성 조정)"
for n in (20, 50, 200):
    NAMES[f"dist_ema{n}"] = f"EMA{n} 대비 이격(ATR 단위)"
    NAMES[f"slope_ema{n}"] = f"EMA{n} 기울기"
for n in (24, 168):
    NAMES[f"range_pos_{n}"] = f"{n}봉 고저 범위 내 위치(0=저점,1=고점)"
    NAMES[f"dd_{n}"] = f"{n}봉 고점 대비 하락폭(ATR 단위)"
    NAMES[f"ru_{n}"] = f"{n}봉 저점 대비 상승폭(ATR 단위)"


def ko(feature: str) -> str:
    for p, k in PREFIX.items():
        if feature.startswith(p):
            return k + NAMES.get(feature[len(p):], feature[len(p):])
    return NAMES.get(feature, feature)


def fmt(v: float) -> str:
    if not np.isfinite(v):
        return ""
    a = abs(v)
    if a >= 100:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.2f}"
    return f"{v:.3g}"


def condition(row) -> str:
    name = ko(row.feature)
    lo, hi = row.lo, row.hi
    if row.feature.startswith("pat_") or row.feature in ("div_rsi", "macd_cross") or \
            row.feature.endswith(("pat_", "div_rsi")):
        val = (lo + hi) / 2 if np.isfinite(lo) and np.isfinite(hi) else (hi - 0.5 if np.isfinite(hi) else lo + 0.5)
        return f"{name} = {val:+.0f}" if row.feature in ("div_rsi", "macd_cross") else \
            (f"{name} 발생" if val > 0.5 else f"{name} 없음")
    if not np.isfinite(lo):
        return f"{name} ≤ {fmt(hi)}"
    if not np.isfinite(hi):
        return f"{name} > {fmt(lo)}"
    if row.feature in ("hour", "dow", "streak", "ema_stack") or row.feature.endswith(("ema_stack", "streak")):
        return f"{name} = {(lo + hi) / 2:.0f}"
    return f"{fmt(lo)} < {name} ≤ {fmt(hi)}"


def load(tf: str):
    p = PAT_DIR / f"stats_{tf}.parquet"
    if not p.exists():
        return None
    s = pd.read_parquet(p)
    meta = json.loads((PAT_DIR / f"meta_{tf}.json").read_text())
    b = meta["base"]
    s["edge_is"] = s.up_is - s.dn_is
    s["edge_oos"] = s.up_oos - s.dn_oos
    s["de_is"] = s.edge_is - (b["up_is"] - b["dn_is"])
    s["de_oos"] = s.edge_oos - (b["up_oos"] - b["dn_oos"])
    s["dz_is"] = s.z2_is - b["z2_is"]
    s["dz_oos"] = s.z2_oos - b["z2_oos"]
    piv = pd.read_parquet(PAT_DIR / f"pivots_{tf}.parquet")
    legs = pd.read_parquet(PAT_DIR / f"legs_{tf}.parquet") if (PAT_DIR / f"legs_{tf}.parquet").exists() else None
    return s, meta, piv, legs


def robust_rules(s: pd.DataFrame, tf: str) -> pd.DataFrame:
    n = MIN_N[tf]
    ok = ((s.n_is >= n) & (s.n_oos >= n / 2)
          & (np.sign(s.de_is) == np.sign(s.de_oos)) & (np.sign(s.dz_is) == np.sign(s.dz_oos))
          & (np.sign(s.de_is) == np.sign(s.dz_is))
          & (s.t2_is.abs() >= 2) & (s.year_agree.fillna(0) >= 0.6)
          & (s.coin_agree.fillna(1) >= 0.6))
    nb = s.groupby("feature").bucket.transform("max") + 1
    extreme = (nb < 8) | (s.bucket <= 1) | (s.bucket >= nb - 2)   # deciles: keep the tails only
    r = s[ok & extreme].copy()
    r["score"] = np.minimum(r.de_is.abs(), r.de_oos.abs())
    return r.sort_values("score", ascending=False)


def pct(x):
    return f"{100 * x:.1f}%" if np.isfinite(x) else "-"


def rule_table(r: pd.DataFrame, meta: dict, k: int = 12) -> str:
    b = meta["base"]
    lines = ["| 조건 | 2017~23 상승/하락 확률 | 2024~26 상승/하락 확률 | 연도 일치 | 코인 일치 |",
             "|---|---|---|---|---|"]
    for row in r.head(k).itertuples():
        lines.append(f"| {condition(row)} | **{pct(row.up_is)}** / {pct(row.dn_is)} | "
                     f"**{pct(row.up_oos)}** / {pct(row.dn_oos)} | {row.year_agree:.0%} ({int(row.years)}년) | "
                     f"{'' if not np.isfinite(row.coin_agree) else f'{row.coin_agree:.0%}'} |")
    lines.append(f"| *(기준: 아무 조건 없을 때)* | {pct(b['up_is'])} / {pct(b['dn_is'])} | "
                 f"{pct(b['up_oos'])} / {pct(b['dn_oos'])} | | |")
    return "\n".join(lines)


def rule_table_down(r: pd.DataFrame, meta: dict, k: int = 12) -> str:
    b = meta["base"]
    lines = ["| 조건 | 2017~23 하락/상승 확률 | 2024~26 하락/상승 확률 | 연도 일치 | 코인 일치 |",
             "|---|---|---|---|---|"]
    for row in r.head(k).itertuples():
        lines.append(f"| {condition(row)} | **{pct(row.dn_is)}** / {pct(row.up_is)} | "
                     f"**{pct(row.dn_oos)}** / {pct(row.up_oos)} | {row.year_agree:.0%} ({int(row.years)}년) | "
                     f"{'' if not np.isfinite(row.coin_agree) else f'{row.coin_agree:.0%}'} |")
    lines.append(f"| *(기준: 아무 조건 없을 때)* | {pct(b['dn_is'])} / {pct(b['up_is'])} | "
                 f"{pct(b['dn_oos'])} / {pct(b['up_oos'])} | | |")
    return "\n".join(lines)


def pattern_table(s: pd.DataFrame, meta: dict) -> str:
    pats = s[s.feature.str.startswith("pat_") & (s.bucket == 1)]
    b = meta["base"]
    lines = ["| 캔들/차트 패턴 | 발생 횟수 | 2017~23 상승/하락 | 2024~26 상승/하락 | 판정 |", "|---|---|---|---|---|"]
    for row in pats.itertuples():
        d_is, d_oos = row.de_is, row.de_oos
        if not (np.isfinite(d_is) and np.isfinite(d_oos)):
            continue
        if np.sign(d_is) == np.sign(d_oos) and min(abs(d_is), abs(d_oos)) > 0.02:
            verdict = "상승 쪽 우위 유지" if d_is > 0 else "하락 쪽 우위 유지"
        elif np.sign(d_is) != np.sign(d_oos) and max(abs(d_is), abs(d_oos)) > 0.02:
            verdict = "기간마다 방향이 바뀜(신뢰 불가)"
        else:
            verdict = "효과 거의 없음"
        lines.append(f"| {ko(row.feature)} | {int(row.n_is + row.n_oos):,} | {pct(row.up_is)} / {pct(row.dn_is)} | "
                     f"{pct(row.up_oos)} / {pct(row.dn_oos)} | {verdict} |")
    lines.append(f"| *(기준)* | | {pct(b['up_is'])} / {pct(b['dn_is'])} | {pct(b['up_oos'])} / {pct(b['dn_oos'])} | |")
    return "\n".join(lines)


def pivot_table(piv: pd.DataFrame, k: int = 10) -> str:
    p = piv.copy()
    p = p[~p.feature.str.startswith(("pat_", "hour", "dow"))]
    p["d"] = (p.mean_bottom - p.mean_top) / p.sd_all
    p = p.reindex(p.d.abs().sort_values(ascending=False).index).head(k)
    lines = ["| 지표 | 바닥(저점)에서 평균 | 천장(고점)에서 평균 | 전체 평균 |", "|---|---|---|---|"]
    for r in p.itertuples():
        lines.append(f"| {ko(r.feature)} | {fmt(r.mean_bottom)} | {fmt(r.mean_top)} | {fmt(r.mean_all)} |")
    return "\n".join(lines)


def swing_summary(legs: pd.DataFrame, tf: str) -> str:
    if legs is None or legs.empty:
        return ""
    out = []
    for d, name in ((1, "상승 구간"), (-1, "하락 구간")):
        g = legs[legs.dir == d]
        cap = (g.move_after_conf / g.move).replace([np.inf, -np.inf], np.nan)
        out.append(f"| {name} | {len(g):,} | {g.bars.median():.0f}{TF_BAR[tf]} | {100 * g.move.median():+.1f}% | "
                   f"{100 * g.move.quantile(0.9 if d > 0 else 0.1):+.1f}% | {100 * cap.median():.0f}% |")
    head = ("| 구분 | 개수 | 지속기간(중앙값) | 크기(중앙값) | 상위 10% 크기 | 추세 확인 후 남은 몫(중앙값) |\n"
            "|---|---|---|---|---|---|")
    return head + "\n" + "\n".join(out)


def _setup_font():
    fonts = sorted(font_manager.findSystemFonts(), key=lambda f: not f.endswith("NanumGothic.ttf"))
    for f in fonts:
        if any(k in f for k in ("NanumGothic", "NotoSansCJK", "NotoSansKR", "UnDotum")):
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def decile_chart(s: pd.DataFrame, tf: str, features: list[str], path) -> None:
    has_ko = _setup_font()
    fig, axes = plt.subplots(1, len(features), figsize=(4.2 * len(features), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, features):
        g = s[s.feature == f].sort_values("bucket")
        x = np.arange(len(g))
        ax.bar(x - 0.2, 100 * g.de_is, 0.38, color=IS_C, label="2017~2023")
        ax.bar(x + 0.2, 100 * g.de_oos, 0.38, color=OOS_C, label="2024~2026")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(ko(f) if has_ko else f, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i + 1) for i in x], fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_xlabel("구간 (낮음 → 높음)" if has_ko else "decile (low -> high)", fontsize=7)
    axes[0].set_ylabel("(상승확률-하락확률) - 기준, %p" if has_ko else "P(up)-P(down) vs base, %p", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_report() -> str:
    IMG.mkdir(parents=True, exist_ok=True)
    parts = []
    summary_rows = []
    for tf in TF_ORDER:
        loaded = load(tf)
        if loaded is None:
            continue
        s, meta, piv, legs = loaded
        b = meta["base"]
        r = robust_rules(s, tf)
        up = r[r.de_is > 0]
        dn = r[r.de_is < 0]
        summary_rows.append((tf, int(b["n_is"] + b["n_oos"]), len(up), len(dn)))
        h1, h2 = meta["h"]
        k, hz = meta["tb"]
        sec = [f"## {TF_KO[tf]}",
               f"- 분석 표본: {int(b['n_is']):,}개(2017~2023) + {int(b['n_oos']):,}개(2024~2026) 봉",
               f"- 판정 기준: 이후 {hz}봉 안에 **+{k}×ATR 먼저 도달 = 상승**, **−{k}×ATR 먼저 도달 = 하락**, 둘 다 아니면 횡보",
               "", "### 추세(스윙) 통계", swing_summary(legs, tf), "",
               "*추세 확인 후 남은 몫: 저점·고점이 확정(반대로 " + str(meta["zz"]) +
               "×ATR 움직임)되는 시점에 들어가도 그 추세의 몇 %를 먹을 수 있었는지*", "",
               "### 바닥과 천장의 모습 (사후적으로 본 저점·고점에서의 지표)", pivot_table(piv), "",
               "*주의: 저점·고점은 지나고 나서야 알 수 있으므로 이 표는 '설명'이지 매매 신호가 아님*", "",
               f"### 상승 전에 나타난 조건 (두 기간 모두 유지된 것, 상위 {min(12, len(up))}개)",
               rule_table(up, meta) if len(up) else "*두 기간에 걸쳐 일관된 상승 조건 없음*", "",
               f"### 하락 전에 나타난 조건 (두 기간 모두 유지된 것, 상위 {min(12, len(dn))}개)",
               rule_table_down(dn, meta) if len(dn) else "*두 기간에 걸쳐 일관된 하락 조건 없음*", "",
               "### 캔들·차트 패턴의 실제 성적", pattern_table(s, meta), ""]
        feats = [f for f in ("rsi14", "dist_ema50", "vol_z20", "taker_ratio_ma6") if f in set(s.feature)]
        if feats:
            img = IMG / f"deciles_{tf}.png"
            decile_chart(s, tf, feats, img)
            sec.insert(4, f"![{TF_KO[tf]} 주요 지표 구간별 상승-하락 확률차](img/{img.name})\n")
        parts.append("\n".join(sec))
    head = ["# 코인 차트 상승·하락 패턴 분석 보고서", "",
            "바이낸스 현물 USDT 마켓 전 종목(상장폐지 코인 포함)의 차트 기록 전체를 시간대별로 점검한 결과다.",
            "각 조건이 나타난 뒤 실제로 오른 비율과 내린 비율을 세고, **2017~2023년에서 찾은 패턴이 2024~2026년에도 "
            "같은 방향으로 유지됐는지**, **연도별·코인별로도 같은 방향이었는지**를 확인해 우연한 패턴을 걸렀다.", "",
            "| 시간대 | 분석한 봉 수 | 일관된 상승 조건 수 | 일관된 하락 조건 수 |", "|---|---|---|---|"]
    for tf, n, u, d in summary_rows:
        head.append(f"| {TF_KO[tf]} | {n:,} | {u} | {d} |")
    text = "\n".join(head) + "\n\n" + "\n\n".join(parts)
    (REPORTS / "pattern_report.md").write_text(text)
    return text


if __name__ == "__main__":
    build_report()
    print((REPORTS / "pattern_report.md").read_text()[:3000])

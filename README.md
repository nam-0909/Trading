# coinbot — 코인 차트 패턴 분석 + 자동 마진(선물) 매매 봇

바이낸스 전 종목의 과거 차트(1분·5분·1시간·1일·7일·30일봉)를 전부 점검해 **상승 전/하락 전에 나타난 패턴**을 찾고,
그 패턴을 학습한 모델이 신호를 내면 **바이낸스 USDⓈ-M 선물(레버리지 롱/숏)** 로 자동 매매하는 프로그램이다.
코인원은 현물만 지원하므로(마진·공매도 없음) 코인원 연결 시에는 **롱(매수) 전용**으로 동작한다.

> ⚠️ **먼저 읽어 주세요.** 아래 결과는 과거 데이터에 대한 시뮬레이션이다. 수수료·슬리피지·펀딩비를 넣고
> 미래 정보를 쓰지 않도록 검증했지만, 과거에 통한 패턴이 앞으로도 통한다는 보장은 없다. 레버리지 거래는 원금 이상의
> 손실 위험이 있다. **반드시 테스트넷(가짜 돈) → 소액 실거래 순서로** 확인할 것.

## 결과 요약

- 분석 보고서: [`reports/pattern_report.md`](reports/pattern_report.md) (시간대별 상승·하락 패턴, 캔들 패턴 성적, 추세 통계)
- 조합 규칙: [`reports/rules_report.md`](reports/rules_report.md) (IF-THEN 규칙과 2024~26 검증 결과)
- 백테스트: [`reports/backtest_report.md`](reports/backtest_report.md)

데이터: 바이낸스 현물 USDT 마켓 전 종목(상장폐지 포함 약 700개)의 1시간봉 전체 기록(2017-08 ~ 2026-12-07),
거래대금 상위 25개 코인의 1분봉 전체 기록, 펀딩비, 공포·탐욕 지수. 1시간봉 → 1일/7일/30일봉, 1분봉 → 5분봉은 정확히 합성.
분석한 봉: 1분봉 8,964만 · 5분봉 1,792만 · 1시간봉 1,968만 · 1일봉 69만 · 주봉 9.4만 · 월봉 1.6만 개.

### 찾은 패턴 (2017~2023에서 찾고 2024~2026에도 같은 방향이었던 것만)

- **1일봉**: 가장 강한 신호는 **BTC의 흐름**. BTC가 최근 크게 오른 국면(24일 수익률·RSI·EMA50 이격 상위)에서
  알트코인이 10일 안에 +2×ATR 먼저 갈 확률 48~50%, −2×ATR 먼저 갈 확률 20~25% (기준 30% / 24%). 두 기간·전 연도·96% 코인에서 같은 방향.
  EMA200보다 크게 아래(−6 ATR 이하)·24개월 범위 바닥 근처도 상승 쪽.
- **추세의 크기**(1일봉): 상승 구간 중앙값 +78.7%/23일, 하락 구간 −47.9%/29일. 추세가 확인된 뒤(반대로 4×ATR 움직인 뒤) 들어가도
  상승은 37%, 하락은 57%가 남아 있었다 → 하락 추세가 더 늦게까지 따라갈 만하다.
- **캔들 패턴**: 망치형·도지 등 고전 패턴은 대부분 효과가 없거나 기간마다 방향이 바뀌었다(보고서의 패턴 성적표 참고).
- **1시간봉**: 효과는 2~5%p 수준. 금요일 상승·일요일 하락 경향 정도.
- **1분·5분봉**: 직전 24봉 바닥에서 마감하면 다음에 오를 확률 56%/내릴 확률 40%, 꼭대기면 그 반대 — 10년 내내 일관된 단기 되돌림.
  하지만 판정폭(2×ATR)이 0.1~0.17%로 **왕복 수수료+슬리피지(약 0.16%)와 같은 크기**라 매매로는 남는 게 없다.
- **조합 규칙**(결정트리): 2017~23에서 찾은 **상승 규칙은 2024~26 알트 약세장에서 대부분 무너졌고, 하락 규칙은 유지**됐다.

### 자동매매 전략 성적 (2024-01 ~ 2026-12, 설정을 고를 때 쓰지 않은 구간)

| 모델 | 총수익 (연환산) | 최대낙폭 | 슬리피지 0.10%×2 일 때 | 2026년 | 판정 |
|---|---|---|---|---|---|
| **1일봉** (롱+숏, 동시 3종목) | **+23.0%** (+7.4%/년) | −13.3% | +17.8% | +10.4% | **기본값. 비용을 올려도 버팀** |
| 4시간봉 (롱만) | +15.1% | −14.1% | +3.7% | +4.2% | 약함 — 모의매매용 |
| 1시간봉 | 백테스트상 +1,410% | −66% | **−34.5%** | **−55%** | **사용 금지**: 체결비용에 무너지고 2026년 큰 손실 |
| (같은 기간 BTC 보유) | +7.4% | | | | |

**봇 재생 테스트**: 2026-01-01 ~ 2026-12-08을 **2025년까지의 데이터로만 학습한 모델**로, 실제 봇 코드(매일 코인 80개 선정 → 특징 계산 →
예측 → 진입 → 손절/익절/기간 만료 청산 → 펀딩비)를 하루씩 돌렸다: **+9.0%, 최대낙폭 −9.5%, 102회 거래 중 55회 수익**
(익절 39 · 손절 25 · 기간 만료 38). 같은 구간 백테스트는 +10.4%로 거의 같다.

1일봉 전략은 손절 1회 = 자산 1% 기준. 위험을 2%로 키우면 수익 +45.5% / 최대낙폭 −25.5%, 5%면 +91% / −55%로 함께 커진다.

## 구조

```
coinbot/
  data/       archive.py   바이낸스 공개 데이터 아카이브(data.binance.vision) 다운로더
              download.py  CLI: 전 종목 1h, 상위 코인 1m, 펀딩비, 공포·탐욕 지수
              store.py     1h→1d/1w/1M, 1m→5m 정확한 OHLCV 합성
  features/   indicators.py RSI, MACD, 볼린저, ATR, ADX, 스토캐스틱, CCI, MFI, OBV, 다이버전스 …
              candles.py    망치형·장악형·샛별형·적삼병·돌파·골든크로스 등 캔들/차트 패턴
              build.py      다중 시간대 + BTC + 공포·탐욕 + 펀딩비를 합친 특징 표(미래 정보 차단)
  analysis/   labels.py     트리플 배리어(익절선/손절선 중 먼저 닿는 쪽), 지그재그 추세 구간
              patterns.py   조건별 상승/하락 확률 통계(기간·연도·코인별 일관성 검사)
              report.py     한국어 보고서 생성
  model/      dataset.py    시점별 유동성 필터(생존 편향 없음) 학습 데이터
              train.py      LightGBM 워크포워드 학습(반년마다 재학습, 항상 과거만 보고 미래 예측)
              rules.py      결정트리로 읽을 수 있는 조합 규칙 추출
              predictor.py  실시간 점수 계산
  backtest/   engine.py     수수료·슬리피지·펀딩비·익절/손절·갭·레버리지 한도 포함 포트폴리오 시뮬레이션
              run.py        2021~23로 설정 선택 → 2024~26 최종 검증
  exchange/   binance_futures.py  바이낸스 선물 REST(서명, 레버리지, 격리마진, 시장가, 손절/익절 주문)
              coinone.py          코인원 v2.1 (현물)
              brokers.py          모의계좌 / 바이낸스 / 코인원 공통 인터페이스
  live/       bot.py        매매 루프 + 리스크 관리
              source.py     실시간 캔들(완성된 봉만) / 과거 재생
              run.py        실행 진입점(모의·테스트넷·실거래·재생)
tests/        미래 정보 누수, 봉 합성, 라벨, 청산 시뮬레이션, 포지션 크기, 봇 동작 테스트
```

## 설치

```bash
pip install -r requirements.txt
```

## 처음부터 다시 돌리기 (데이터 → 분석 → 학습 → 백테스트)

```bash
python -m coinbot.data.download all --top 25          # 약 10~20분, 약 5GB
python -m coinbot.analysis.patterns                   # 전 시간대 패턴 통계 (1m/5m 포함 시 수 시간)
python -m coinbot.analysis.report                     # reports/pattern_report.md
python -m coinbot.model.dataset --tf 1d 4h 1h
python -m coinbot.model.train --tf 1d 4h 1h --final   # 워크포워드 + 배포용 최종 모델
python -m coinbot.model.rules --tf 1d 4h 1h           # reports/rules_report.md
python -m coinbot.backtest.run --tf 1d 4h 1h          # 설정 선택 + 최종 검증
```

## 봇 실행

1. 설정 복사: `cp config/bot.example.toml config/bot.toml`
2. 키 설정(환경변수 또는 `config/secrets.toml`, 깃에 올라가지 않음):
   ```toml
   BINANCE_API_KEY = "..."
   BINANCE_API_SECRET = "..."
   # COINONE_ACCESS_TOKEN = "..."
   # COINONE_SECRET_KEY = "..."
   ```
   - 테스트넷 키: https://testnet.binancefuture.com 에서 발급(가짜 USDT 지급)
   - 실거래 키: 바이낸스 API 관리에서 **선물 거래만 허용, 출금 권한 끄기, IP 제한 걸기**
3. 실행
   ```bash
   python -m coinbot.live.run --config config/bot.toml --once   # 현재 신호만 한 번 계산해서 출력
   python -m coinbot.live.run --config config/bot.toml          # 계속 실행 (exchange/network 설정대로)
   python -m coinbot.live.run --config config/bot.toml --live   # network="live" 일 때만, 실제 돈
   python -m coinbot.live.run replay --days 60                  # 과거 데이터로 봇 전체 동작 재생
   ```
4. 멈추기: `state/STOP` 파일을 만들면 신규 진입 중단, `state/FLATTEN` 을 만들면 전부 청산 후 정지.
   거래 기록은 `state/trades.csv`, 상태는 `state/bot_state.json`.

### 리스크 관리 기본값
| 항목 | 기본값 | 의미 |
|---|---|---|
| symbols | `"auto"` 또는 목록 | auto: 매일 거래대금 상위 80개(선물 상장 코인만) 중 최근 30일 하루 평균 거래대금 2천만 달러 이상만 진입 — 백테스트와 같은 조건 |
| risk_per_trade | 1% | 손절 한 번에 잃는 돈 = 자산의 1% (포지션 크기는 손절폭으로 역산) |
| max_positions | 3~4 | 동시 보유 코인 수 |
| max_pos_leverage / max_gross_leverage | 1배 / 2~3배 | 실제 노출 한도 |
| exchange_leverage | 5배 격리 | 거래소 설정값. 손절이 청산가보다 훨씬 가깝게 놓임 |
| daily_loss_limit | 5% | 하루 손실 한도 도달 시 그날 신규 진입 중단 |
| max_drawdown_stop | 20% | 고점 대비 손실 한도 도달 시 전부 청산 후 정지 |

`python -m coinbot.backtest.run` 이 시간대별로 고른 설정을 `data/models/strategy_<tf>.json` 에 써 두고, 봇은 그 값을 기본으로 쓴다
(`config/bot.toml` 에 적은 값이 우선). 거래소에 손절(STOP_MARKET)/익절(TAKE_PROFIT_MARKET) 주문을 걸고, 봇도 가격을 직접 감시해 이중으로 청산한다.
모의계좌는 8시간마다(00/08/16시 UTC) 펀딩비도 정산한다.

### 알아둘 점
- 바이낸스 실거래 API(api.binance.com, fapi.binance.com)는 미국 등 일부 지역에서 막혀 있다. 봇은 접속 가능한 지역의 PC/서버에서 돌려야 한다.
- 한국 거주자의 해외 거래소 파생상품 이용은 약관·규제 이슈가 있을 수 있으니 본인이 확인할 것.
- 모델은 시간이 지나면 낡는다. 몇 달마다 데이터를 다시 받고 `train --final` 로 재학습할 것.

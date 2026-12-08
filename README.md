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

# coinbot — 코인 차트 패턴 분석 + 자동 마진(선물) 매매 봇

바이낸스 전 종목의 과거 차트(1분·5분·1시간·1일·7일·30일봉)를 전부 점검해 **상승 전/하락 전에 나타난 패턴**을 찾고,
그 패턴을 학습한 모델이 신호를 내면 **바이낸스 USDⓈ-M 선물(레버리지 롱/숏)** 로 자동 매매하는 프로그램이다.
코인원은 현물만 지원하므로(마진·공매도 없음) 코인원 연결 시에는 **롱(매수) 전용**으로 동작한다.

> ⚠️ **먼저 읽어 주세요.** 아래 결과는 과거 데이터에 대한 시뮬레이션이다. 수수료·슬리피지·펀딩비를 넣고
> 미래 정보를 쓰지 않도록 검증했지만, 과거에 통한 패턴이 앞으로도 통한다는 보장은 없다. 레버리지 거래는 원금 이상의
> 손실 위험이 있다. **반드시 테스트넷(가짜 돈) → 소액 실거래 순서로** 확인할 것.

## 3단계 (2026-12): 비트코인 하나만 — 지금 봇의 기본 설정

원칙 1: 하루 단위로 보고, 수익은 최대로, 손실은 최대한 작게. 원칙 2: 비트코인(BTCUSDT) 하나만 거래한다.

- 비트코인 1분봉 전체(2017.08~2026.12)로 1분봉~1주봉 44개 시간 단위 × 494개 규칙 × 3방향을 다시 탐색했다.
  고른 시간 단위는 **14분·30분·45분·3시간·12시간봉**, 규칙은 12개다(`config/rules_strategy.json`).
- 위험 설정은 2017~2023만 보고 골랐다. 기준은 최악의 날 -2%·최대 낙폭 -10% 안에서 수익이 가장 큰 조합이다.
  - 레버리지 0.52배 (아래 두 필터를 더한 뒤 같은 위험으로 다시 맞춤)
  - 하루 확정 손실 1%면 신규 진입 중단
  - 평가손익 포함 -2%면 전부 청산 (킬 스위치)
  - 평가손익 포함 +3%면 전부 청산하고 그날 수익 확정 (수익 잠금)
  - 최고점 대비 -5%면 절반 크기, -10%면 3일 휴식
- **코인 투자자 115명 조사에서 가져온 두 가지** ([`reports/traders.md`](reports/traders.md)):
  - 변동성에 따른 크기 조절: 어제 변동성(ATR%)이 1년 중앙값보다 크면 작게, 작으면 크게 (0.5~2배).
  - 반감기 사이클 필터: 반감기 후 0~540일은 숏 금지, 540~900일은 롱 금지.
  - 미리 정한 기준(같은 위험에서 2017~2023과 2024.01~2025.06 **둘 다** 샤프 개선 + 가짜 필터보다 나음)을 통과한 것만 넣었다.
    추세 필터(200일선 등), ADX, 공포·탐욕 지수, 펀딩비, 주말 쉬기, 일목균형표, 변동성 돌파는 통과하지 못했다.

  | 구간 | 연환산 | 샤프 | 최악의 날 | 최대 낙폭 | 수익 난 달 |
  |---|---|---|---|---|---|
  | 2017~2023 (규칙·설정 선택) | +15.0% | 2.09 | -1.69% | -5.1% | 62% |
  | 2024.01~2025.06 (시간 단위·필터 선택) | +7.3% | 1.37 | -1.25% | -3.4% | 50% |
  | 2025.07~2026.12 (확인) | +0.6% | 0.21 | -0.82% | -3.8% | 39% |
  | 2014~2016 (비트스탬프, 선택에 안 씀) | +11.3% | 1.68 | -2.65% | -3.0% | 58% |

  필터를 더하기 전 같은 구간: +14.2% / +3.3% / -0.9% / +4.7%.

- **정직한 요약.**
  - 하루 손실은 작게 묶였다. 2017~2026에 -2%를 넘게 잃은 날이 없었다 (2014~2016 기록에서는 1일).
  - 2024.01~2025.06이 좋아진 것은 그 기간을 보고 필터를 골랐기 때문이기도 하다. 고를 때 안 쓴 2025.07 이후는 연 +0.6%로 0 근처다.
  - 수익 난 날은 거래한 날의 43%뿐이다. "매일 수익"은 이 방식으로는 불가능하다.
  - 하루 수익 잠금은 낮게 걸수록 수익을 줄였다. 자세한 표는 [`reports/rules_research.md`](reports/rules_research.md)에 있다.
- **필요한 자본**: BTCUSDT 선물 최소 주문이 100 USDT다. 가장 작은 규칙 한 건이 자본의 1.2%라서 약 8,200 USDT,
  변동성 배수 0.5배인 날까지 맞추려면 약 16,500 USDT가 있어야 백테스트대로 매매된다.
- **반감기 날짜는 손으로 넣는다** (`coinbot/research/filters.py`의 `HALVINGS`). 다음 반감기(2028년 4월 무렵)가 지나면 날짜를 추가할 것.
  마지막 반감기가 1,400일 넘게 지나면 봇이 경고를 남긴다.
- **판매·홍보 전에** [`reports/review.md`](reports/review.md) 2-6을 읽을 것.
  수익 난 날만 보여 주는 홍보는 구매자를 속이는 것이고, 법적 확인도 필요하다.

```bash
python -m coinbot.live.rulebot run --network paper                    # 비트코인 전략, 가상 체결 (키 불필요)
python -m coinbot.live.rulebot replay --start 2026-11-23 --days 14    # 실제 1분봉으로 봇 전체 동작 재생
python -m coinbot.live.rulebot run --network paper --strategy config/rules_strategy_top25.json   # 이전 여러 코인 전략

# 비트코인 전략 연구 다시 돌리기
export COINBOT_RESEARCH_OUT=data/derived/research_btc
python -m coinbot.research.scan --symbols BTCUSDT
python -m coinbot.research.select --min-trades 60 --min-sharpe 0.6
python -m coinbot.research.portfolio --symbols BTCUSDT --grid --grid-lock --grid-vols 0.003,0.004,0.006,0.008,0.01,0.012 \
    --select-by cagr --max-worst-day 0.02 --max-mdd 0.10 --write-strategy --tag btc_final
# 투자자 원칙 시험: 필터 하나씩 (--filter 이름, --vol-size), 같은 위험으로 레버리지 다시 맞춤 (--retarget)
python -m coinbot.research.portfolio --symbols BTCUSDT --from-strategy config/rules_strategy.json --retarget \
    --filter sma200 --tag tr_sma200            # 이름: sma50 sma100 sma200 adx20 adx25 noweekend fng funding cycle
python -m coinbot.research.placebo           # 가짜 필터(요일·사이클 날짜 이동·크기 섞기)와 비교
python -m coinbot.research.classic           # 변동성 돌파(k=0.3~0.7)·일목균형표
python -m coinbot.research.portfolio --symbols BTCUSDT --from-strategy config/rules_strategy.json --retarget \
    --vol-size --filter cycle --tag btc_final_traders --write-strategy    # 채택한 두 가지로 봇 설정 갱신
unset COINBOT_RESEARCH_OUT; python -m coinbot.research.report
python -m coinbot.research.traders           # reports/traders.md (115명 표 + 시험 결과)
```

## 모의매매 (가짜 돈 100만원) 시작하기

코인원 가격만 쓰므로 바이낸스 접속도, 키도 필요 없다. 실제 돈은 움직이지 않는다.

- **윈도우 PC**: [Python](https://www.python.org/downloads/) 설치(설치 화면에서 "Add python.exe to PATH" 체크) →
  이 저장소를 내려받아 폴더에서 `pip install -r requirements.txt` 한 번 → `run_paper.bat` 더블클릭. 창을 켜 둔 동안 돈다.
- **맥·리눅스**: `pip install -r requirements.txt` 후 `./run_paper.sh`.
- **상태 보기**: `python -m coinbot.live.status` → 평가금액, 오늘 손익, 거래 목록을 한국어로 보여 준다.
  하루는 한국시간 오전 9시에 바뀐다(연구와 같은 UTC 기준).
- 컴퓨터가 꺼지거나 잠자기에 들어가면 봇도 멈춘다. 다시 켜면 **꺼져 있던 시간을 코인원 실제 가격으로 1분씩 다시 돌려 채운 뒤**
  이어서 돈다(모의매매만; 실제 돈 계좌는 지난 시간을 다시 매매하지 않는다). 계좌 시작 시각은 `--paper-start`(스크립트에 2026-12-09 20:12 한국시간).
- **1초마다 가격 확인**: 봇은 1분마다 봉을 보고 사고팔 신호를 내고(연구와 같음), 그 사이 **1초마다 코인원 현재가·호가**를 읽어
  손절·익절·하루 손실 한도를 바로 실행한다(1분을 기다리지 않음). 1초 기록은 `state/ticks/BTC_날짜.csv`에 쌓인다(하루 약 6MB).
  나중에 아주 짧은 단타를 제대로 시험하려면 이 기록이 필요하다(거래소는 지난 호가를 주지 않는다). 끄기: `--tick-sec 0`.
  꺼져 있던 시간을 다시 채울 때는 1초 기록이 없으므로 1분봉으로 계산한다. 그래서 1초 확인의 효과는 **컴퓨터가 계속 켜져 있을 때만** 난다.
- 코인원 데이터로 봇을 14일 재생한 거래와 연구 계산이 65건 중 65건 일치했다.
- 멈추기: 창 닫기(또는 Ctrl+C). `state/STOP` 파일을 만들면 새 매수만 멈추고, `state/FLATTEN` 파일을 만들면 전부 팔고 끝낸다.
- 신호도 코인원 가격으로 만든다(`--data coinone`, 기본값). 연구는 바이낸스 가격으로 했지만, 같은 전략을 코인원 1분봉으로
  다시 계산해도 2024~2025.6 연 +20.4%, 2025.07 이후 연 -3.0%로 비슷했다(바이낸스 가격 기준 +11.0%, -2.6%).

## 100만원으로 시작한다면: 코인원 현물, 자주 거래하는 수익 우선 전략

바이낸스 BTCUSDT 선물은 최소 주문이 100 USDT라서 100만원으로는 대부분의 규칙이 주문되지 않는다. 그래서 **코인원 원화 현물**로 돌린다.
코인원 수수료 0%(2026년 8월부터, 별도 공지 시까지라는 보도) 조건으로 규칙 탐색을 처음부터 다시 했다. 자세한 표는 [`reports/coinone.md`](reports/coinone.md).

- **하루 평균 약 4번 거래**한다. 15분·40분·1시간·2시간·4시간봉 규칙 15개, 롱만, 노출 최대 0.63배(빌리지 않음).
- 100만원이면 가장 작은 주문이 약 17,000원이라 코인원 최소 주문(5,000원)에 걸리지 않는다.

  | 기간 | 연 수익 | 최악의 날 | 최대 낙폭 | 비트코인 그냥 보유 |
  |---|---|---|---|---|
  | 2017~2023 (규칙·설정 선택) | +27.8% | -2.29% | -8.3% | +4,138% |
  | 2024.01~2025.06 (시간 단위 선택) | +11.1% | -2.09% | -6.5% | +143% |
  | 2025.07~2026.12 (선택에 안 씀) | **-2.6%** | -0.72% | -5.0% | -55% |

- 100만원으로 보면 1년에 과거 좋은 장이면 약 +28만원, 2024~2025.6 같은 장이면 약 +11만원, 최근 하락장이면 약 -2.6만원이다.
- **자주 거래하는 만큼 수수료에 민감하다.** 수수료가 0.05%가 되면 2024~2025.6이 +4.6%, 최근이 -5.8%로 떨어진다.
- 같은 거래를 코인원 실제 가격(1분봉)으로 다시 계산해도 나빠지지 않았다. 봇이 연구와 똑같이 매매하는 것도 확인했다(48/48, 57/57건).
- 이전 느린 전략(하루 약 1번, 반감기 필터, 하락장에서는 거의 쉼)은 `config/rules_strategy_coinone_slow.json`.

```bash
python -m coinbot.live.rulebot run --exchange coinone --network paper --cash 725 \
    --strategy config/rules_strategy_coinone.json                       # 가상 체결 (키 불필요, 725 USDT ≈ 100만원)
python -m coinbot.live.rulebot run --exchange coinone --network live --live \
    --strategy config/rules_strategy_coinone.json                       # 실제 돈 (코인원 키 필요)

# 코인원 조건 연구 다시 돌리기
export COINBOT_RESEARCH_OUT=data/derived/research_coinone
export COINBOT_COSTS="fee_taker=0,fee_maker=0,slippage=0.0002,stop_extra=0.0002,funding_8h=0"
python -m coinbot.research.scan --symbols BTCUSDT
python -m coinbot.research.select --min-trades 60 --min-sharpe 0.6 --sides long
python -m coinbot.research.portfolio --symbols BTCUSDT --grid --grid-lock --grid-vols 0.004,0.006,0.008,0.01,0.012,0.015,0.02 \
    --select-by cagr --max-worst-day 0.03 --max-mdd 0.15 --max-lev 1.0 --filter longonly --tag co_base \
    --write-strategy --strategy-out config/rules_strategy_coinone.json
python -m coinbot.data.coinone_1m && python -m coinbot.research.venue   # 코인원 가격으로 다시 계산
```

- 키는 환경변수 `COINONE_ACCESS_TOKEN` / `COINONE_SECRET_KEY` 또는 `config/secrets.toml`(깃 제외)에만 둔다. 출금 권한은 주지 않는다.
- **봇 전용 계정(또는 봇만 쓰는 잔고)으로 돌릴 것.** 봇은 계정의 BTC 전부를 자기 포지션으로 본다.
- 현물은 강제 청산이 없어서 거래소 비상 손절을 걸지 않는다. 봇이 꺼지면 포지션은 그대로 남는다.
- 코인원 주문 API는 키가 없어 이 환경에서 실제로 시험하지 못했다. 처음에는 최소 금액으로 확인할 것.

## 2단계 (2026-12): 시간 단위별 규칙 탐색 + 규칙 봇

요청: 1분·2분·3분…으로 시간 단위를 늘려 가며 볼린저밴드·이동평균 등 모든 지표로 규칙을 만들고 찾아서,
가장 좋은 시간 단위 5개로 매일 매매하되 손실은 감내할 수 있게. 첫째 원칙은 "돈을 잃지 않는다".

- 보고서: [`reports/rules_research.md`](reports/rules_research.md) (모든 표), 검수: [`reports/review.md`](reports/review.md)
- **"절대 잃지 않는" 전략은 찾지 못했고, 존재한다고 볼 근거도 없다.** 할 수 있는 것은 손실의 크기를 정해 두는 것이다
  (하루 손실 한도, 킬 스위치, 낙폭 브레이크, 거래소 비상 손절, 낮은 레버리지).
- **여러 코인에서는 1~30분봉에 비용 후 남는 규칙이 없었다.** 왕복 비용(수수료+슬리피지 약 0.16%)이 거래당 기대수익보다 크다.
  비트코인만 따로 보면 14·30·45분봉에서도 기준을 통과한 규칙이 나왔다(3단계).
- **처음 고른 25개 코인은 사후 선택이었다.** 그 목록은 "지금" 큰 코인이라 PEPE·SUI·TAO처럼 오른 뒤 커진 코인이 들어 있어,
  추세추종 규칙이 실제보다 좋아 보였다. 그래서 상장폐지 코인 포함 716개 전체에서 **매일 직전 30일 거래대금 상위 25개**만 거래하는 방식으로 탐색을 다시 했다.
- **여러 코인 전략** (이전 기본값, 지금은 `config/rules_strategy_top25.json`): 1시간·4시간·8시간·1일봉의 추세·돌파 규칙 12개.
  5개를 고르려 했지만 기준(2017~2023 성적 + 2024~2025.6에도 플러스)을 통과한 시간 단위가 4개뿐이었다.

  | 구간 | 연환산 | 샤프 | 수익 난 날 | 최악의 날 | 최대 낙폭 |
  |---|---|---|---|---|---|
  | 2017~2023 (규칙 선택) | +13.2% | 1.60 | 51% | -2.17% | -5.2% |
  | 2024.01~2025.06 | -0.0% | 0.03 | 46% | -1.54% | -6.5% |
  | 2025.07~2026.12 | -0.8% | -0.25 | 49% | -0.93% | -4.1% |

  **정직한 요약: 2024년 이후로는 벌지 못했다(거의 0, 약간 마이너스). 손실은 작게 묶였다.** 실제 돈으로 수익을 기대하고 돌릴 근거는 아직 없다.

### 규칙 봇 실행 (아래 설명은 여러 코인 전략 기준; 지금 기본값은 3단계의 비트코인 전략)

```bash
python -m coinbot.live.rulebot run --network paper              # 실시간 가격, 가상 체결 (키 불필요)
python -m coinbot.live.rulebot run --network testnet            # 바이낸스 선물 테스트넷 (테스트넷 키)
python -m coinbot.live.rulebot run --network live --live        # 실제 돈: 두 옵션 모두 필요
python -m coinbot.live.rulebot replay --start 2026-11-24 --days 3   # 과거 데이터로 봇 전체 동작 재생
```

- 매일 00:00 UTC에 직전 30일 거래대금 상위 25개 코인(선물 상장된 것)을 고르고, 그 코인에서만 새 포지션을 연다.
- 규칙마다·코인마다 가상 포지션을 두고, 거래소에는 코인별 순포지션만 시장가로 맞춘다. 손절은 1분마다 확인한다.
  봇이 꺼져 있던 동안의 손절도 다시 켜질 때 소급해서 확인한다. 거래소에는 -30% 비상 손절(봇이 꺼졌을 때 대비)을 걸어 둔다.
- 위험 한도: 레버리지(전체 노출) 0.32배, 하루 확정 손실 1%면 그날 신규 진입 중단, 평가손익 포함 -3%면 전부 청산(킬 스위치),
  최고점 대비 -5%면 절반 크기, -10%면 3일 휴식.
- 멈추기: `state/STOP` 파일 → 신규 진입 중단, `state/FLATTEN` 파일 → 전부 청산 후 종료.
  상태는 `state/rulebot_state_<network>.json`, 거래 기록은 `state/rulebot_trades_<network>.csv`.
- **계좌가 작으면 백테스트대로 매매되지 않는다.** 가상 포지션 하나가 1만 USDT 계좌에서 중간값 약 8 USDT이고,
  바이낸스 최소 주문금액은 5 USDT(BTC는 100 USDT)다. 백테스트에 가깝게 따라가려면 3만~5만 USDT 이상이 필요하다.

### 연구 다시 돌리기

```bash
python -m coinbot.data.download all --top 25                     # 1h 전 종목 + 상위 25개 1분봉
python -m coinbot.research.scan                                  # 1차: 25개 코인, 1분~1주봉 44개 시간 단위
export COINBOT_RESEARCH_OUT=data/derived/research_pit            # 최종: 매일 상위 25개 코인
python -m coinbot.research.scan --market spot1h --top-n 25 --tf 60 120 180 240 360 480 720 1440 2880 4320 10080
python -m coinbot.research.select
python -m coinbot.research.portfolio --market spot1h --top-n 25 --grid --kill 0.03 --write-strategy \
    --strategy-out config/rules_strategy_top25.json --tag pit_top25
unset COINBOT_RESEARCH_OUT; python -m coinbot.research.report  # reports/rules_research.md
```

## 1단계 결과 요약 (패턴 분석 + 1일봉 모델)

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
  research/   bars.py       1분봉(또는 1시간봉)에서 임의의 k분봉을 정확히 합성(유닉스 시각 기준 정렬)
              ind.py rules.py  지표와 규칙 494개(20개 계열 + 조건 2개 조합) — 봇도 같은 코드를 씀
              sim.py        규칙 시뮬레이터(numba): 손절/익절/보유 한도/갭, 비용 포함
              scan.py       전 규칙 × 전 코인 × 시간 단위 탐색 (--top-n: 그날그날 상위 N개 코인)
              universe.py   그날 이전 정보만으로 고른 코인 목록(상장폐지 포함, 스테이블·주식 토큰 제외)
              select.py     2017~23로 규칙, 2024~25.6으로 시간 단위 선택
              portfolio.py  시간 단위 묶음 포트폴리오: 1시간마다 시가평가, 손실 한도·킬 스위치·낙폭 브레이크
              filters.py    하루 단위 필터(반감기 사이클, 추세, ADX, 주말 …)와 변동성 크기 배수 — 봇도 같은 코드를 씀
              placebo.py    필터를 같은 모양의 가짜 필터와 비교
              classic.py    변동성 돌파·일목균형표 시험
              traders.py    코인 투자자 115명 표와 출처, reports/traders.md
              report.py     reports/rules_research.md
  live/       bot.py        (1단계) 매매 루프 + 리스크 관리
              source.py     실시간 캔들(완성된 봉만) / 과거 재생
              run.py        실행 진입점(모의·테스트넷·실거래·재생)
              rulebot.py    (2단계) 규칙 봇: 가상 포지션 → 코인별 순포지션, 1분 손절, 재시작 소급
              feed.py       연구와 같은 k분봉을 실시간으로 만드는 데이터 공급
              universe.py   매일 00:00 UTC 상위 25개 코인 선정(연구와 같은 규칙)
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

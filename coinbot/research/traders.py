"""Crypto traders and investors with "small money -> large money" stories, and the rules they state.

The list below was collected from web searches (December 2026). Every row carries the links it came
from; amounts are as reported (often self-reported or unrealized), not verified here. `tags` mark the
rules a person states, so the report can count how many people state each rule.

Run: python -m coinbot.research.traders   (writes reports/traders.md with the BTC test results)"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from coinbot.config import ROOT

BTC = ROOT / "data" / "derived" / "research_btc"
OUT = ROOT / "reports" / "traders.md"

TAGS = {
    "risk": "생존·위험관리가 먼저",
    "stop": "손절을 미리 정하고 지킨다",
    "lowlev": "레버리지를 낮게 (또는 안 씀)",
    "sizing": "한 번에 거는 금액 상한, 올인 금지",
    "noavg": "물타기(손실 포지션에 추가) 금지",
    "trend": "추세를 따른다, 상위 시간대 우선",
    "patience": "좋은 자리까지 기다림, 횡보장은 쉰다",
    "contrarian": "군중·과열 반대편",
    "cycle": "반감기·4년 사이클",
    "hold": "장기 보유",
    "dca": "분할 매수",
    "cash": "현금 비중",
    "system": "규칙·자동화로 감정 배제",
    "emotion": "감정·조급함 통제",
    "early": "남보다 일찍 (초기 진입·정보 우위)",
    "conviction": "확신 있는 곳에 크게 집중",
    "highlev": "(행동) 고레버리지",
}

CATS = ("한국", "선물·대회", "온체인 레버리지", "밈코인·ICO 지갑", "장기 보유·초기 투자", "분석가·교육자", "실패·파산")


@dataclass
class P:
    name: str
    cat: str
    story: str            # what is reported
    level: str            # how well it is checked
    after: str            # what happened later
    rules: str            # the rules they state
    tags: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    s2l: bool = True      # a "small -> large" (or very large result) story


PEOPLE: list[P] = [
    # ---------------------------------------------------------------- 한국
    P("워뇨띠", "한국", "BitMEX 비트코인 선물. 600만원 → 3,800억원대 수익으로 보도 (같은 숫자가 AOA에게 귀속된 기사도 있어 엇갈림)",
      "언론·커뮤니티 (본인 확인 없음)", "2025-10 포지션 200 → 100 BTC 축소 추적 보도",
      "리스크 관리가 살아남은 이유, 승률 중시(큰 손익비를 노리면 요행을 바라게 됨), 신호를 맹목적으로 따르지 않음, 예상과 다르면 즉시 비중 조절; (영상 자동 요약) 매매당 -10% 손절",
      ["risk", "stop", "sizing"],
      ["https://www.tokenpost.kr/news/cryptocurrency/337224", "https://v.daum.net/v/PLcL5Pe7AN",
       "https://lilys.ai/notes/1070449"]),
    P("AOA", "한국", "BitMEX 선물. 2017년 약 600만원(5,000 USDT 미만)으로 시작, 3,800억원 이상 수익 보도; 리더보드로 수익 공개",
      "거래소 공식 블로그 인터뷰 + 언론", "2021년 잠적 후 2025년 인터뷰로 복귀",
      "레버리지 총자산 1배 안팎, 격리 마진, 거래소 자산의 20%(2018년엔 자본 30%)를 강제 손절선, 진입 시 최대 손실 10~20%, 특정 포지션과 사랑에 빠지지 말 것, 올인 금지, 한 번에 진입·청산이 물타기보다 수익률이 좋았다, 고배율은 잃어도 되는 돈으로만, 시장을 끊임없이 의심",
      ["lowlev", "stop", "sizing", "noavg", "risk"],
      ["https://blog.bitmex.com/whale-trader-talks-aoa", "https://www.hankyung.com/article/202509183671O",
       "https://bloomingbit.io/feed/news/97220"]),
    P("200만원 → 9억5천만원 인증 개인", "한국", "코인 200만원어치로 9억5천만원 (계좌 인증 글)", "본인 인증 글",
      "—", "여윳돈으로만, 분할 매수 등 원칙 준수", ["dca", "sizing"], ["https://www.wikitree.co.kr/articles/742852"]),
    P("코인 형제 (200억)", "한국", "형은 장기 투자, 동생은 차트 분석으로 200억원", "언론 인터뷰 (머니투데이)", "—",
      "\"매일 사고팔면 도박\", 대출 투자는 위험, 초보는 우량 현물 위주", ["hold", "lowlev", "patience"],
      ["https://www.mt.co.kr/estate/2022/02/24/2022022312282318838"]),
    P("W.T.C 팀", "한국", "Bybit 세계 트레이딩 대회(WSOT) 2020 BTC 팀전 우승, 상금 35 BTC 보도", "대회 기록", "—",
      "공개된 원칙 없음", [], ["https://partners.coinspeaker.com/world-series-of-trading-wsot-winners-walk-away-with-whopping-1-27m-in-prizes"],
      s2l=False),
    P("junki84", "한국", "Bybit WSOT 2020 USDT 개인전 1위", "대회 기록", "—", "공개된 원칙 없음", [],
      ["https://partners.coinspeaker.com/world-series-of-trading-wsot-winners-walk-away-with-whopping-1-27m-in-prizes"], s2l=False),
    P("블록미디어 기자 (실패담 연재)", "한국", "시드의 20~30%만 넣다가 판돈을 키운 뒤 시드 70% 이상 증발", "본인 연재",
      "실패 사례", "추세를 거스르지 말 것, 꼭지·바닥 맞히지 말 것, 분할 매매, 현금 비중, 손절선 준수, 레버리지 절제 (같은 매체 칼럼)",
      ["trend", "stop", "cash", "lowlev", "dca"], ["(블록미디어 칼럼·연재: 검색 요약 기준, 개별 기사 링크 미특정)"], s2l=False),
    # ---------------------------------------------------------------- 선물·대회
    P("Bybit WSOT 2024 1위", "선물·대회", "대회 기간 약 1,650만 달러 수익", "대회 기록 (거래소 발표)", "—", "공개된 원칙 없음", [],
      ["https://cointelegraph.com/commissioned/bybit-wsot-2024-concludes-setting-a-new-standard-for-crypto-trading-events"]),
    P("Aniki (바이낸스 카피트레이딩 리드 트레이더)", "선물·대회", "170일 +165%, 최대 낙폭 15%", "거래소 블로그 (홍보성)", "—",
      "순수 퀀트, 수동 개입 없음, 포지션 크기와 손절로 위험 관리, 한두 거래로 큰 기대 말 것",
      ["system", "sizing", "stop", "emotion"],
      ["https://www.binance.com/en/blog/futures/top-lead-trader-tips-aniki-on-trusting-algorithms-over-emotions-7284697113918657670"],
      s2l=False),
    P("바이낸스 선물 토너먼트 상위자들", "선물·대회", "토너먼트 상위권 인터뷰", "인터뷰 모음", "—",
      "장기·단기 결합, 자동매매로 감정 제거", ["system", "emotion"],
      ["https://www.cryptohopper.com/news/exchange/binance/3582-5-trading-secrets-we-learned-from-interviewing-futures-tournament-s-top-traders"],
      s2l=False),
    P("MEXC 선물대회 우승자", "선물·대회", "6일 동안 +798%", "거래소 블로그", "—", "승률이 떨어지자 레버리지를 낮춤, 보호가 먼저",
      ["lowlev", "risk"], ["https://blog.mexc.com/?p=6907"]),
    P("Daniel (BitMEX 고래 인터뷰)", "선물·대회", "10년간 BitMEX에서 개인 마켓메이킹", "거래소 블로그 인터뷰", "—",
      "레버리지 2배 미만", ["lowlev"], ["https://www.bitmex.com/zh-hans/blog/whale-trader-talks-daniel"], s2l=False),
    P("ETFdeniedbot", "선물·대회", "BitMEX 트레이더 인터뷰 대상", "거래소 블로그 인터뷰", "—", "세부 원칙 요약 미확보", [],
      ["https://blog.bitmex.com/trader-interview-etfdeniedbot"], s2l=False),
    P("Dan (익명)", "선물·대회", "5,000달러 → 수백만 달러", "본인 주장 (Benzinga)", "—",
      "과레버리지 트레이더의 반대편, 청산·펀딩비·미결제약정 데이터 사용", ["contrarian"],
      ["https://www.benzinga.com/markets/cryptocurrency/24/08/40580243/crypto-trader-turns-5-000-into-millions-shares-key-insights-from-his-journey-looking-in-hi"]),
    P("Erebos (익명)", "선물·대회", "6년간 15,000달러 → 1,400만 달러", "본인 주장 (Benzinga)", "—",
      "저평가 토큰 조기 발굴, 확신 포지션 하나에 최대 25%", ["early", "conviction", "sizing"], ["https://benzinga.com/z/39089340"]),
    P("Cyclop", "선물·대회", "8,000달러 → 300만 달러", "출처 신뢰 낮음", "—", "기사 참조", [],
      ["https://thecurrencyanalytics.com/crypto-exchanges/unveiling-the-secrets-of-a-crypto-millionaire-how-one-trader-turned-8000-into-3-million-111089"]),
    P("메이커 거래량 트레이더", "선물·대회", "2주 만에 6,800달러 → 150만 달러", "온체인 (보도)", "—",
      "방향 중립, 지정가 주문 리베이트로 수익 (고위험 전략으로 보도)", ["system"],
      ["https://vn.tradingview.com/news/cointelegraph%3Abea91b3bc094b%3A0-this-trader-turned-6-8k-into-1-5m-by-using-a-high-risk-strategy-here-s-how"]),
    P("Crypto Cactus", "선물·대회", "16개월 만에 2,000달러 → 200만 달러", "본인 주장 (블로그)", "—", "기사 참조", [],
      ["https://www.nichepursuits.com/the-crypto-cactus-success-story/"]),
    P("Richard Vitoria", "선물·대회", "크립토로 1,200만 달러를 벌었다가 잃음", "본인 칼럼", "잃음",
      "12가지 교훈 (크립토는 모두에게 맞지 않는다 등)", ["risk"],
      ["https://cointelegraph.com/opinion/12-lessons-from-winning-and-losing-12-million-in-crypto"]),
    P("초고빈도 트레이더 (중국)", "선물·대회", "2,500달러 → 70만 달러", "인터뷰 (시나)", "—", "성장 과정과 교훈 (기사 참조)", ["system"],
      ["https://cj.sina.com.cn/articles/view/3784088814/e18c9cee001024sn0"]),
    P("2100U → 58000U 게시자", "선물·대회", "2,100 USDT → 58,000 USDT", "본인 게시물 (홍보성, 검증 불가)", "—",
      "실수를 줄이는 것에 집중", ["risk"], ["https://www.binance.com/en/square/post/344125568186466"]),
    P("Jeff Ma가 따라 한 트레이더", "선물·대회", "\"백만 장자의 꿈\"으로 시작한 트레이더", "인터뷰 (TechFlow)", "—",
      "최악 낙폭은 절반 가까이였지만 청산(강제 청산)은 한 번도 없었다는 점이 핵심", ["risk", "lowlev"],
      ["https://www.techflowpost.com/article/30049"], s2l=False),
    P("Judy", "선물·대회", "2020년부터 선물", "인터뷰 (ChainCatcher)", "—", "초기의 조급함 → 냉정한 분석으로 바꿈", ["emotion"],
      ["https://www.chaincatcher.com/article/2231650"], s2l=False),
    P("익명 ($20K → $1.7M)", "선물·대회", "2만 달러 → 170만 달러 (제목 기준)", "블로그 글", "—", "기사 참조", [],
      ["https://www.goodreads.com/author_blog_posts/25374574-he-turned-20k-into-1-7m-trading-crypto?tab=book"]),
    P("익명 (수백 달러 → 100만 달러)", "선물·대회", "수백 달러 → 100만 달러 (2021-01 보도)", "언론 보도", "—", "기사 참조", [],
      ["https://fxstreet.com/cryptocurrencies/news/heres-how-a-cryptocurrency-trader-turned-a-few-hundred-dollars-into-a-million-bucks-202101091441"]),
    # ---------------------------------------------------------------- 온체인 레버리지
    P("James Wynn", "온체인 레버리지", "Hyperliquid. 300만~400만 달러 → 8,700만~1억 달러 (미실현)", "온체인",
      "2025-05 40배 BTC 롱 청산, 약 1억 달러 손실", "공개 고레버리지 매매", ["highlev"],
      ["https://www.theblock.co/news/ecosystems/2025-05-30-hyperliquid-trader-james-wynn-hit-with-over-100-million-loss-as-leveraged-bitcoin-trade-unravels-356341",
       "https://cointelegraph.com/explained/james-wynns-big-wins-and-losses-the-truth-about-trading-with-leverage"]),
    P("Machi Big Brother (Jeffrey Huang)", "온체인 레버리지", "5.6만 달러 → 1,225만 달러, 한때 수익 4,400만 달러", "온체인",
      "누적 손실 8,000만 달러 이상, 수십 차례 청산, 계좌가 거의 0으로", "고레버리지 롱", ["highlev"],
      ["https://cryptonews.com/news/hyperliquid-liquidation-account-reversal/",
       "https://beincrypto.com/machi-big-brother-liquidations-hyperliquid-loss",
       "https://www.kucoin.com/news/flash/hyperliquid-trader-machi-big-brother-loses-over-80m-sells-bored-ape-nfts-for-margin"]),
    P("'트럼프 내부자' 고래", "온체인 레버리지", "2025-10-10 폭락 직전 BTC 숏으로 1.5억~2억 달러 수익 (특정인과의 연관 주장은 당사자 부인)",
      "온체인 (신원은 주장)", "이후 새 숏 포지션; 같은 계열 지갑의 미실현 수익이 손실로 바뀐 보도", "사전 정보 의혹",
      ["early", "highlev"],
      ["https://decrypt.co/345734/alleged-trump-insider-whale-closes-200-million-bitcoin-short",
       "https://www.theblock.co/post/374290/hyperliquid-whale-who-made-150-million-with-short-bet-opens-new-160-million-short"]),
    P("'10월 관세' 트레이더", "온체인 레버리지", "10-10 폭락에서 큰 수익", "온체인", "이후 청산으로 1.4억 달러 손실, 10-10 수익 전부 반납",
      "—", ["highlev"],
      ["https://cryptoslate.com/october-trump-tariff-trader-just-got-liquidated-loses-140m-erasing-all-10-10-gains/"]),
    P("TheWhiteWhaleHL", "온체인 레버리지", "Hyperliquid 30일 4,580만 달러 (2025-08)", "온체인 리더보드", "—", "ETH·SOL·HYPE 롱", [],
      ["https://phemex.com/news/article/top-trader-thewhitewhalehl-leads-hyperliquid-leaderboard-with-458m-profits-14834"]),
    P("0xa523", "온체인 레버리지", "Hyperliquid 대형 계좌", "온체인", "-4,000만 달러, Hyperliquid 최대 손실자로 보도", "—", ["highlev"],
      ["https://cointelegraph.com/news/whale-ousts-james-wynn-as-hyperliquid-s-biggest-loser-after-40m-blowup"], s2l=False),
    P("0x77c3…5e45", "온체인 레버리지", "계정 가치 약 5억 달러, 리더보드 1위", "온체인 리더보드", "—", "—", [],
      ["https://cryptorank.io/news/feed/62ceb-hyperliquid-has-a-new-top-trader"]),
    P("0xc2a3", "온체인 레버리지", "50건 넘게 승률 100%, 4억 달러 레버리지 롱", "온체인 (짧은 기간)", "—", "—", ["highlev"],
      ["https://tradebrains.in/crypto/anonymous-whale-0xc2a3-builds-400m-long-positions-on-hyperliquid-100-win-rate/"]),
    P("0x418a", "온체인 레버리지", "30일 승률 100%, 누적 3,620만 달러", "온체인 (거래소 블로그 분석)", "—", "긴 보유", ["hold"],
      ["https://www.bitmex.com/blog/long-hold-strategy"]),
    P("14연승 고래", "온체인 레버리지", "14연승, 승률 100%", "온체인", "11-05 전액 청산", "—", ["highlev"],
      ["https://www.techflowpost.com/en-US/article/28923"]),
    P("MK4", "온체인 레버리지", "승률 92.3%, 누적 2,012만 달러, 숏 8연속 1,680만 달러", "온체인", "—", "—", [],
      ["https://coinstats.app/news/2a636659a62a2cb8ec892a99d52a710073297b6f09d17160e594e630fd3a42c6_Hyperliquid-whale-MK4-nets-168M-from-eight-straight-shorts/"]),
    P("ETH 12.5만 달러 → 4,300만 달러 트레이더", "온체인 레버리지", "수익으로 포지션을 키워(피라미딩) 3억 달러 ETH 롱", "온체인 (보도)",
      "—", "이긴 포지션에 추가 (피라미딩)", ["conviction", "highlev"],
      ["https://cointelegraph.com/explained/how-one-trader-turned-125k-into-43m-on-ether-and-what-you-can-learn-from-it"]),
    P("Hyperliquid 2.8만 달러 → 300만 달러", "온체인 레버리지", "레버리지 롱으로 2.8만 → 300만 달러", "온체인 (보도)", "—", "—",
      ["highlev"], ["https://www.kucoin.com/news/flash/hyperliquid-trader-turns-28k-into-3m-with-leveraged-longs"]),
    P("'Beat the house' 고래", "온체인 레버리지", "Hyperliquid에서 2,500만 달러 수익 후 떠났다가 복귀 (제목 기준)", "온체인 (보도)", "복귀", "—", [],
      ["https://forklog.com/en/beat-the-house-hyperliquid-whale-left-with-a-25m-profit-then-returned/"]),
    P("HYPE 1,300만 달러 고래", "온체인 레버리지", "HYPE 사상 최고가에서 1,300만 달러 수익 (제목 기준)", "온체인 (보도)", "—", "—", [],
      ["https://coingape.com/hyperliquid-whale-mints-13-million-profit-as-hype-price-hits-new-all-time-high"]),
    # ---------------------------------------------------------------- 밈코인·ICO 지갑
    P("Cupsey", "밈코인·ICO 지갑", "솔라나 밈코인, OKX 리더보드 최상위", "온체인 리더보드", "조직적 매매(신디케이트) 의혹",
      "발행 직후 선점, 고빈도", ["early"], ["https://www.techflowpost.com/en-US/article/27393"]),
    P("Cented", "밈코인·ICO 지갑", "3개월 182만 달러", "온체인 리더보드", "—", "발행 직후 선점, 고빈도", ["early"],
      ["https://www.techflowpost.com/en-US/article/27393", "https://www.techflowpost.com/en-US/article/19306"]),
    P("paulo.sol", "밈코인·ICO 지갑", "솔라나 밈코인 매매로 실현 2,283만 달러", "온체인 (보도)", "—", "—", ["early"],
      ["https://cointelegraph.com/news/trader-earns-23-million-profit-solana-memecoin-trading"]),
    P("Pump.fun 최다 수익 트레이더", "밈코인·ICO 지갑", "누적 약 4,000만 달러", "온체인 (보도)", "밈코인 거래량 감소", "—", ["early"],
      ["https://www.theblock.co/post/345046/top-pump-fun-traders-profits-near-40-million-as-solana-memecoin-volumes-shrink"]),
    P("밈코인 8,524달러 → 1,280만 달러", "밈코인·ICO 지갑", "몇 주 만에 8,524달러 → 1,280만 달러", "온체인 (보도)", "—", "—", ["early"],
      ["https://dailyhodl.com/2024/04/25/heres-how-a-memecoin-trader-multiplied-8524-into-over-12800000-in-just-weeks-on-chain-data"]),
    P("밈코인 1만7천 개 발행자", "밈코인·ICO 지갑", "3개월에 밈코인 17,000개를 만들어 84만 달러", "온체인 (보도)", "—",
      "남이 사는 토큰을 대량 발행 (매수자 손실 위의 수익)", ["early"],
      ["https://decrypt.co/303439/crypto-trader-840k-17000-meme-coins-three-months"]),
    P("대형 밈코인 73.58만 달러 수익자", "밈코인·ICO 지갑", "사상 최고가 밈코인에서 735,800달러 (제목 기준)", "온체인 (보도)", "—", "—", [],
      ["https://dailyhodl.com/2024/05/23/crypto-trader-books-735800-profit-on-large-cap-memecoin-thats-just-hit-new-all-time-high-on-chain-data/amp"]),
    P("SOL 2.2천 → 226만 달러 (8시간)", "밈코인·ICO 지갑", "밈코인 한 건으로 8시간에 2,200 SOL 상당 → 226만 달러 (제목 기준)", "온체인 (보도)", "—", "—", ["early"],
      ["https://cointelegraph.com/news/trader-turns-2-2k-sol-2-26m-8-hours-memecoin"]),
    P("솔라나 밈코인 94배 트레이더", "밈코인·ICO 지갑", "밈코인 한 건으로 94배 (제목 기준)", "온체인 (보도)", "—", "—", ["early"],
      ["https://cointelegraph.com/news/solana-memecoin-trader-earns-94x-profit"]),
    P("솔라나 밈코인 2,600만 달러 트레이더", "밈코인·ICO 지갑", "솔라나 밈코인으로 2,600만 달러 (제목 기준)", "온체인 (보도)", "—", "—", ["early"],
      ["https://crypto.news/trader-made-26m-investing-in-solana-meme-tokens/"]),
    P("PEPE 2,184달러 지갑", "밈코인·ICO 지갑", "2,184달러 → 최고 4,300만 달러 평가, 실현 약 1,000만 달러 (보도 시점마다 금액 다름)", "온체인 (보도)", "고점에서 많이 반납",
      "—", ["early"],
      ["https://cointelegraph.com/news/crypto-trader-turns-2k-into-43m-with-pepe-sells-for-10m-profit",
       "https://forklog.com/en/trader-turns-2184-into-6-66-million-with-pepe-long/"]),
    P("PEPE 3,000달러 지갑", "밈코인·ICO 지갑", "3,000달러 → 4,600만~7,300만 달러 (보도마다 시점 다름)", "온체인 (보도)", "내부자 의혹", "—", ["early"],
      ["https://cointelegraph.com/news/crypto-trader-46m-3k-pepe-price-soars",
       "https://forklog.com/en/trader-turns-3000-into-73-million-with-meme-token-pepe/"]),
    P("PEPE 462달러 지갑", "밈코인·ICO 지갑", "462달러 → 340만 달러", "온체인 (보도)", "—", "—", ["early"],
      ["https://coingape.com/trending/heres-how-this-trader-turned-462-into-3-4-million-with-pepe/"]),
    P("PEPE 70달러 지갑", "밈코인·ICO 지갑", "70달러 → 700만 달러 (제목 기준)", "온체인 (보도)", "—", "—", ["early"],
      ["https://coingape.com/trending/from-70-to-7m-the-incredible-pepe-token-journey-of-a-crypto-investor/"]),
    P("PEPE 모방 코인 1.2만 → 100만 달러", "밈코인·ICO 지갑", "10일 만에 1.2만 달러 → 100만 달러", "온체인 (보도)", "—", "—", ["early"],
      ["https://www.benzinga.com/markets/cryptocurrency/23/07/33146202/crypto-trader-turns-12k-into-1m-in-10-days-with-this-pepe-coin-knockoff"]),
    P("SHIB 8,000달러 지갑", "밈코인·ICO 지갑", "2020-08 8,000달러어치 SHIB → 평가액 57억 달러 (2021-10)", "온체인 (평가액)", "현금화 가능성 의문 보도",
      "—", ["early", "hold"],
      ["https://fortune.com/2021/11/04/shiba-inu-coin-shib-army-price-increase-warehouse-manager",
       "https://www.businessinsider.in/cryptocurrency/news/a-crypto-wallet-shows-an-investor-made-an-8000-shiba-inu-coin-purchase-last-year-today-it-is-worth-5-7-billion-/amp_articleshow/87340255.cms"]),
    P("Naseem (TRUMP 스나이퍼)", "밈코인·ICO 지갑", "TRUMP 발표 2분 안에 109만 달러 → 9,000만~1.09억 달러", "온체인 (Bubblemaps 분석)", "—",
      "발표 직후 선점", ["early"],
      ["https://www.theblock.co/news/ecosystems/2025-01-18-trader-who-spotted-trump-memecoin-early-turned-1-million-into-90-million-335537"]),
    P("블룸버그 'Cluster A'", "밈코인·ICO 지갑", "TRUMP 첫 이틀 실현 1.7억 달러", "온체인 (블룸버그 분석)", "타이밍 의혹", "—", ["early"],
      ["https://www.bloomberg.com/graphics/2025-trump-token-memecoin-crypto-finance/"]),
    P("TRUMP 너무 일찍 판 고래", "밈코인·ICO 지갑", "수익을 냈지만 일찍 팔아 1.8억 달러를 놓침", "온체인 (Lookonchain)", "—", "—", [],
      ["https://dailyhodl.com/2025/01/23/whale-trader-misses-180000000-profit-after-selling-trump-coin-too-early-lookonchain"]),
    P("Murad Mahmudov", "밈코인·ICO 지갑", "SPX6900 38.7만 달러 → 2,360만 달러(4개월), 미실현 최고 7,000만 달러", "온체인 (보도)",
      "9개월 동안 -6,000만 달러, 팔지 않음, 포트폴리오 96%가 한 코인", "밈코인 슈퍼사이클 확신, 팔지 않음", ["conviction", "hold"],
      ["https://cointelegraph.com/news/murad-mahmudov-memecoin-supercycle-spx-holdings-controversy",
       "https://cointelegraph.com/news/memecoin-messiah-lost-60m-trading-spx6900-giga-hes-still-not-selling"]),
    P("Ansem", "밈코인·ICO 지갑", "FTX 붕괴 후에도 SOL 강세 유지, BONK·WIF 조기 매수로 유명", "언론 프로필", "펌프앤덤프 비판 받음",
      "일찍, 확신 있게", ["early", "conviction"],
      ["https://bravenewcoin.com/insights/ansems-ansem-gamble-can-one-traders-stimmy-for-the-trenches-reignite-solanas-memecoin-machine",
       "https://www.theblock.co/amp/post/319090/crypto-trader-ansem-says-there-was-a-misalignment-of-incentives-in-certain-celebrity-backed-memecoins"]),
    P("ETH ICO 31만 달러 지갑", "밈코인·ICO 지갑", "2014 ICO 31만 달러 → 100만 ETH (약 43억 달러 평가)", "온체인 (보도)", "—", "장기 보유", ["early", "hold"],
      ["https://cryptorank.io/news/feed/93ad9-early-ethereum-investor-turns-310k-into-4-3-billion"]),
    P("ETH ICO 3,100달러 지갑", "밈코인·ICO 지갑", "3,100달러 → 2,300만 달러, 10년 만에 이동", "온체인 (보도)", "—", "장기 보유", ["early", "hold"],
      ["https://decrypt.co/365926/ethereum-ico-whale-who-turned-3100-into-23m-wakes-up-after-a-decade?amp=1"]),
    P("ETH 120달러 → 90만 달러", "밈코인·ICO 지갑", "120달러 → 90만 달러", "온체인 (보도)", "—", "장기 보유", ["early", "hold"],
      ["https://cryptorank.io/news/feed/c2b75-from-120-to-900000-the-ethereum-trade-that-just-surfaced-on-chain"]),
    P("ETH 초기 투자자 (10년 보유, 2,300만 달러 매도)", "밈코인·ICO 지갑", "10년 보유 후 2,300만 달러 포지션 매도", "온체인 (보도)", "매도", "장기 보유",
      ["early", "hold"], ["https://crypto.jobs/news/early-ethereum-investor-sells-23-million-eth-position-after-decade-long-hold"]),
    P("ETH 프리세일 420만 달러", "밈코인·ICO 지갑", "10년 뒤 420만 달러", "온체인 (보도)", "—", "장기 보유", ["early", "hold"],
      ["https://coinfomania.com/ethereum-presale-investor-bags-4-2m-windfall-after-10-years/"]),
    P("ETH 2년 보유 500만 달러", "밈코인·ICO 지갑", "2년 보유로 500만 달러 수익", "온체인 (보도)", "—", "장기 보유", ["hold"],
      ["https://coinstats.app/news/a4eb988a9e16dfcd6bfdb46e1bdf42f7f6b6fc4d05e862bda6721277199e5c11_Early-ETH-Investor-Secures-5M-Profit-Following-Strategic-TwoYear-Hold"]),
    P("ETH 초기 투자자 83.8만 달러", "밈코인·ICO 지갑", "83.8만 달러 수익 후 거래소 입금", "온체인 (Lookonchain)", "—", "장기 보유", ["hold"],
      ["https://dailyhodl.com/2024/09/24/early-ethereum-investor-prints-837964-gains-deposits-eth-to-crypto-exchange-kraken-lookonchain"]),
    # ---------------------------------------------------------------- 장기 보유·초기 투자
    P("BTC 120달러 → 1.79억 달러 고래", "장기 보유·초기 투자", "120달러어치 비트코인 → 1.79억 달러 (제목 기준)", "온체인 (보도)", "—", "장기 보유",
      ["early", "hold"], ["https://www.benzinga.com/24/11/42026892/heres-how-bitcoin-whale-nets-179-million-from-a-120-investment"]),
    P("BTC 12년 보유 166만 → 4.35억 달러", "장기 보유·초기 투자", "12년 보유로 166만 달러 → 4.35억 달러 (제목 기준)", "온체인 (보도)", "—", "장기 보유",
      ["hold"], ["https://www.tekedia.com/early-investor-turns-1-66m-into-435m-after-12-year-btc-hold/"]),
    P("Erik Finman", "장기 보유·초기 투자", "12세에 1,000달러 → 수백만 달러", "언론·본인", "—", "장기 보유", ["early", "hold"],
      ["https://beincrypto.com/crypto-success-stories/"]),
    P("Kingsley Advani", "장기 보유·초기 투자", "3.4만 달러 → 6개월 만에 7자리 수익", "언론·본인", "—", "\"큰 도박이었다\"", ["conviction"],
      ["https://beincrypto.com/crypto-success-stories/"]),
    P("Eddy Zillan", "장기 보유·초기 투자", "100달러 → 18세에 100만 달러", "언론·본인", "—", "장기 보유", ["early", "hold"],
      ["https://beincrypto.com/crypto-success-stories/"]),
    P("CZ (창펑 자오)", "장기 보유·초기 투자", "2014년 아파트(약 90만 달러)를 팔아 비트코인 매수", "본인 발언 보도", "바이낸스 창업",
      "하락 중에도 현금이 들어올 때마다 분할 매수", ["dca", "hold", "conviction"],
      ["https://www.digitaltoday.co.kr/en/view/18398/changpeng-zhao-says-he-sold-900000-apartment-in-2014-to-go-all-in-on-bitcoin",
       "https://coinedition.com/changpeng-zhao-says-he-sold-900k-apartment-to-buy-bitcoin-for-around-400-without-a-job/"]),
    P("Tim Draper", "장기 보유·초기 투자", "2014 미 연방보안관 경매에서 실크로드 BTC 29,656개 낙찰", "공식 경매 기록·언론", "—", "장기 보유",
      ["hold", "conviction"], ["https://fortune.com/2014/07/02/venture-capitalist-draper-wins-bitcoin-auction/"]),
    P("Glauber Contessoto (도지 백만장자)", "장기 보유·초기 투자", "저축·카드빚·가족 대출로 18만 달러 DOGE → 최고 200만~300만 달러",
      "본인 공개·언론", "수십만 달러로 줄었다가 2024년 회복, 이번엔 팔 계획", "팔지 않고 버팀 (대출 올인은 반면교사)", ["hold", "conviction"],
      ["https://www.cnbc.com/2021/06/22/millennial-dogecoin-investor-refuses-to-sell-despite-crypto-crash.html",
       "https://decrypt.co/291491/dogecoin-millionaire-regains-title-plans-sell?amp=1"]),
    P("Michael Saylor", "장기 보유·초기 투자", "회사 자금으로 비트코인 대량 매수", "공시 (2차 출처)", "—", "팔지 않는다", ["hold", "conviction"],
      ["https://levelup.gitconnected.com/michael-saylors-explanation-about-bitcoin-is-the-most-important-in-history-eb8599f22e66"],
      s2l=False),
    P("Raoul Pal", "장기 보유·초기 투자", "거시 투자자, 비트코인 장기 강세론", "인터뷰", "—",
      "5년 이상 비트코인 보유는 잘 될 것, 레버리지로 사지 말 것, \"레버리지 금지, FOMO 금지\"", ["hold", "lowlev", "emotion"],
      ["https://www.benzinga.com/markets/cryptocurrency/22/11/29694485/macro-guru-raoul-pal-says-owning-bitcoin-will-work-very-well-over-5-years-but-never-use-le",
       "https://feeds2.benzinga.com/markets/cryptocurrency/24/11/41773856/raoul-pal-urges-crypto-investors-do-not-use-leverage-do-not-lose-your-mind"],
      s2l=False),
    P("Mike Novogratz", "장기 보유·초기 투자", "갤럭시 창업자", "인터뷰", "—", "시가총액·채택 분석, 버블에서 배움, 레버리지는 부와 재앙을 함께 만든다",
      ["lowlev"], ["https://rosetta.to/u/realvisionfinance/mike-novogratz-s-approach-to-investing-in-crypto-w-raoul-pal"], s2l=False),
    P("Tetranode", "장기 보유·초기 투자", "2014 BTC, 2015 ETH 초기 매수, 디파이 유동성 공급으로 고래가 됨", "위키 프로필", "—", "초기 진입, 디파이 이자",
      ["early", "hold"], ["https://www.iq.wiki/en/wiki/tetranode"]),
    P("Cobie", "장기 보유·초기 투자", "투자 플랫폼 Echo를 코인베이스에 3.75억 달러에 매각", "2차 출처 프로필", "—",
      "대부분 BTC·ETH, 알트는 1% 미만, 레버리지 거의 안 씀, 새 토큰은 증명 전까지 가치 0", ["lowlev", "sizing", "hold"],
      ["https://iq.wiki/wiki/cobie"]),
    P("GCR (GiganticRebirth)", "장기 보유·초기 투자", "2021 알트 숏, 도권과 1,000만 달러 내기 후 LUNA 숏 성공", "언론", "—",
      "역발상, 과대평가된 것을 숏", ["contrarian"],
      ["https://www.theblock.co/post/145739/trader-doubles-down-on-10-million-bet-against-do-kwon-by-shorting-luna",
       "https://www.coindesk.com/markets/2022/02/17/how-the-big-short-dao-bet-against-the-crypto-market-and-won"]),
    P("일본 '오쿠리비토' (뉴스위크 7억엔)", "장기 보유·초기 투자", "암호화폐로 7억엔", "언론 인터뷰", "—", "하드웨어 지갑, 디파이·폰지 조심", ["risk"],
      ["https://www.newsweekjapan.jp/articles/-/42363"]),
    P("일본 전직 FX 트레이더 (ザイFX)", "장기 보유·초기 투자", "FX에서 크립토로 옮겨 큰 수익", "언론 인터뷰", "—", "시장의 비효율을 노림", [],
      ["https://zai.diamond.jp/articles/-/292722"]),
    P("일본 두바이 이주 오쿠리비토", "장기 보유·초기 투자", "크립토로 억 단위 수익 후 두바이 이주", "언론", "몇 시간 만에 5,000만엔을 잃고 귀국", "—",
      ["highlev"], ["https://gendai.media/articles/-/154098"]),
    # ---------------------------------------------------------------- 분석가·교육자
    P("Arthur Hayes", "분석가·교육자", "BitMEX 공동 창업자", "인터뷰", "—",
      "팔지 말고 흔들리지 말고 레버리지를 너무 쓰지 마라(2024), 상승장 레버리지 롱 추격은 펀딩비·청산 위험", ["hold", "lowlev"],
      ["https://cryptonews.com.au/news/arthur-hayes-on-2024-trading-strategy-its-easy-actually-121499/",
       "https://www.gncrypto.news/news/arthur-hayes-leveraged-longs-bitcoin-rally-fragile/"], s2l=False),
    P("Eugene Ng Ah Sio", "분석가·교육자", "유명 트레이더, 2024-08 한 달 190만 달러", "본인 공개·언론", "6,000만 달러 SOL 롱에서 620만 달러 손실 (손절 규율 붕괴 인정)",
      "하방 통제가 최우선, 손절 강제, 확신에 맞춘 크기와 엄격한 위험 관리", ["risk", "stop", "sizing"],
      ["https://www.mexc.com/news/230",
       "https://en.bitcoinsistemi.com/trader-who-opened-a-60-million-long-position-in-this-altcoin-lost-big-talks-about-his-mistakes/amp",
       "https://www.benzinga.com/markets/cryptocurrency/24/08/40586797/top-trader-makes-1-9m-in-august-but-rues-difficult-conditions-this-month-required-absolute"]),
    P("Rekt Capital", "분석가·교육자", "반감기 사이클 분석가", "분석 글", "—",
      "반감기 전후 위험 구간·재축적·포물선 단계, 2016·2020 사이클 정점은 반감기 후 518·546일", ["cycle", "dca"],
      ["https://bravenewcoin.com/insights/rekt-capital-returns-200-days-until-the-bitcoin-halving",
       "https://www.benzinga.com/markets/cryptocurrency/24/04/38111545/what-do-the-three-phases-of-the-bitcoin-halving-mean"],
      s2l=False),
    P("SmartContracter (Bluntz)", "분석가·교육자", "2018-06에 바닥 3,200±200달러 예측 → 12월 3,150달러", "언론", "—", "엘리어트 파동", ["trend"],
      ["https://www.benzinga.com/analyst-ratings/analyst-color/22/12/30001977/crypto-analyst-who-correctly-predicted-2018-bitcoin-bottom-sees-one-more-low-before"],
      s2l=False),
    P("Pentoshi", "분석가·교육자", "유명 트레이더", "본인 게시물 요약", "—",
      "모든 기회에 참여할 필요 없음, 좋은 자리까지 기다림, 횡보장은 몇 주씩 쉼, 현금 비중·방어적 운용", ["patience", "cash"],
      ["https://coinfomania.com/pentosh1-advocates-for-cash-reserves-and-defensive-trading-tactics/",
       "https://coinfomania.com/trading-insights-from-pentosh1-consistency-key/"], s2l=False),
    P("Hsaka", "분석가·교육자", "2017-12부터 활동한 선물 트레이더", "프로필 (미검증)", "—", "무기한 선물·호가·청산 분석", [],
      ["https://coinlaunch.space/de/influencers/hsakatrades/"], s2l=False),
    P("Andrew Kang", "분석가·교육자", "\"0에서 9자리 자산으로\" 보도된 투자사 대표", "온체인 (Arkham·Lookonchain 주장)",
      "40배 BTC 롱 2억 달러, 8번 중 7번 청산 주장",
      "한 거래에 전부 걸지 말고 여유 자본을 둘 것", ["sizing", "highlev"],
      ["https://alpha-maven.com/news/crypto/andrew-kang-top-crypto-traders-2026-arkham-research",
       "https://chaincatcher.com/en/article/2131390"]),
    P("DonAlt", "분석가·교육자", "고시간대 스윙 트레이더", "프로필·언론", "—", "큰 차트의 추세 전환, 단순하게", ["trend"],
      ["https://iq.wiki/en/wiki/cryptodonalt",
       "https://benzinga.com/markets/cryptocurrency/24/05/38854828/veteran-trader-donalt-signals-potential-cycle-top-says-its-over-for-memes"],
      s2l=False),
    P("Loomdart", "분석가·교육자", "X 인플루언서", "실적 불명", "—", "밈·차트 노트", [], ["https://www.tradingview.com/ideas/loomdart"], s2l=False),
    P("Peter Brandt", "분석가·교육자", "50년 경력 선물 트레이더", "인터뷰 (CFA 등)", "—",
      "거래당 위험 0.5~1%, 며칠 안에 손절을 올림, 손실 포지션에 절대 추가 안 함, 규칙을 만들고 지킴, BTC는 80% 하락 이력이 있어 무작정 보유 안 함",
      ["sizing", "stop", "noavg", "system"],
      ["https://rpc.cfainstitute.org/research/cfa-magazine/2018/why-self-sabotage-is-the-greatest-trading-risk",
       "https://investing.com/news/cryptocurrency-news/legendary-bitcoin-trader-peter-brandt-unveils-his-trading-secrets-3512484"],
      s2l=False),
    P("CryptoCred", "분석가·교육자", "트레이딩 교육자", "교육 자료", "—",
      "포지션 크기 = 자본 × 위험% ÷ 무효화 지점까지 거리, 부분 익절, 본전 손절, 연패 관리", ["sizing", "stop"],
      ["https://docs.google.com/document/d/15c3rN15rkXldY8Te3GDG4NG7noaaoikydOoZQlElwXw/mobilebasic",
       "https://en.rattibha.com/thread/1523184869425131525"], s2l=False),
    P("Glen Goodman", "분석가·교육자", "책 『The Crypto Trader』 저자, 20년 경력", "책 요약 (2차)", "—",
      "추세 추종, 숨 쉴 여유가 있는 손절, 손실은 짧게 수익은 길게", ["trend", "stop"],
      ["https://sobrief-staging.onrender.com/books/the-crypto-trader"], s2l=False),
    P("Scott Melker", "분석가·교육자", "트레이더·방송인", "인터뷰", "—",
      "트레이더 95%는 실패, 거래 시간을 정함, 주말엔 거래 안 함, 물타기 금지, 모의투자부터, 레버리지 주의, 70% BTC 장기·15% 현금·15% 트레이딩",
      ["noavg", "lowlev", "cash", "system", "hold"],
      ["https://cointelegraph.com/magazine/fail-better-scott-melker-defying-odds-with-crypto-trading",
       "https://cointelegraph.com/news/veteran-trader-dont-break-these-11-rules-trading-bitcoin-and-crypto"], s2l=False),
    P("Credible Crypto", "분석가·교육자", "2018년부터 유튜브", "프로필 (저품질 출처)", "—", "엘리어트 파동", ["trend"],
      ["https://viralmango.com/blog/?p=10066"], s2l=False),
    P("il Capo of Crypto", "분석가·교육자", "약세 콜로 유명", "프로필 (저품질 출처)", "신뢰성 논란", "—", [],
      ["https://www.brainbound.blog/il-capo-crypto-guide"], s2l=False),
    P("Bob Loukas", "분석가·교육자", "4년 사이클 분석가", "팟캐스트", "—", "사이클 저점이 리셋, 감정 관리, 부자 될 생각보다 합리적인 위험",
      ["cycle", "emotion"], ["https://rosetta.to/u/intothecryptoverse/collaboration-with-bob-loukas-bitcoin-s-market-cycles"], s2l=False),
    P("Benjamin Cowen", "분석가·교육자", "로그 회귀 위험 지표", "프로필·팟캐스트", "—",
      "위험 지표 0~0.5에서 분할 매수, 0.5~1에서 매도, 사이클이 길어지고 수익은 줄어듦", ["cycle", "dca"],
      ["https://www.datawallet.com/crypto/who-is-ben-cowen"], s2l=False),
    P("PlanB", "분석가·교육자", "Stock-to-Flow 모델(2019)", "팟캐스트", "낙관 편향 비판", "희소성 모델, 장기 보유", ["cycle", "hold"],
      ["https://theinvestorspodcast.com/bitcoin-fundamentals/bitcoin-on-chain-analysis-w-plan-b-willy-woo",
       "https://rosetta.to/u/intothecryptoverse/bitcoin-stock-to-flow-model"], s2l=False),
    P("Willy Woo", "분석가·교육자", "온체인 분석가", "팟캐스트", "—", "실현 시가총액 등 온체인 지표", [],
      ["https://theinvestorspodcast.com/bitcoin-fundamentals/bitcoin-on-chain-analysis-w-plan-b-willy-woo"], s2l=False),
    P("Josh Olszewicz", "분석가·교육자", "일목균형표 크립토 설정", "분석 글·지표 공개", "—",
      "일목 20/60/120/30, 드문 매수 신호 후 보유", ["trend", "system"],
      ["https://cointelegraph.com/news/bitcoin-price-approaching-buy-opportunity-says-crypto-pundit",
       "https://in.tradingview.com/script/3Y0Hdv1l-Ichimoku-Cloud-with-Josh-Olszewicz-Crpyto-Adjusted-Settings"], s2l=False),
    P("Crypto Kaleo", "분석가·교육자", "2017년부터 활동, 순자산 7억 달러 추정 (추정 기사 자체가 투기적이라고 밝힘)", "언론 (추정)", "—",
      "풀타임 트레이더", [], ["https://marketrealist.com/p/crypto-kaleo-net-worth"]),
    P("Inmortal", "분석가·교육자", "2021-11 6.4만 달러를 '최종 보스'(고점)로 지목", "언론", "—", "고점 콜", ["contrarian"],
      ["https://dailyhodl.com/2021/11/04/popular-crypto-strategist-inmortal-identifies-bitcoins-final-boss-gives-altcoin-update"],
      s2l=False),
    P("Trader Mayne", "분석가·교육자", "수백 달러로 BTC를 처음 산 트레이더", "본인 스레드", "—",
      "ICT 개념을 크립토에 적용; 손절 없이 알트 꼭지에 들어간 실수를 인정", ["stop"],
      ["https://en.rattibha.com/thread/1835984038869270909"]),
    P("Larry Williams (변동성 돌파)", "분석가·교육자", "변동성 돌파 전략 고안자; 한국 코인 자동매매에서 가장 흔한 전략", "전략 문서", "—",
      "시가 + k × 전일 변동폭을 넘으면 매수, 그날 종가에 청산 (k≈0.5)", ["system", "trend"],
      ["https://wikidocs.net/129989"], s2l=False),
    P("runnerxbt", "분석가·교육자", "트레이더 인터뷰", "인터뷰", "—", "손실을 받아들이는 마음가짐, 즐길 것", ["emotion"],
      ["https://dev.to/endeo/have-fun-with-it-runnerxbt-on-trading-mentality-and-losses-1h6l"], s2l=False),
    # ---------------------------------------------------------------- 실패·파산
    P("SBF / Alameda", "실패·파산", "2018-01 한국·일본 프리미엄 차익거래로 큰 돈 (규모 논란)", "언론",
      "FTX 붕괴, 사기로 유죄", "차익거래 → 이후 고객 자금 유용", [],
      ["https://beincrypto.com/sam-bankman-fried-explains-arbitrage-method/",
       "https://www.cnbc.com/2022/11/15/how-sam-bankman-frieds-ftx-alameda-empire-vanished-overnight.html"]),
    P("Su Zhu · Kyle Davies (3AC)", "실패·파산", "작은 트레이딩 회사에서 수십억 달러 헤지펀드로", "언론·법원",
      "'슈퍼사이클' 일방 베팅 + 차입, LUNA 노출로 2022 파산", "상승 일방 베팅, 큰 차입", ["highlev", "conviction"],
      ["https://www.bloomberg.com/news/features/2022-07-13/how-crypto-hedge-fund-three-arrows-capital-fell-apart-3ac",
       "https://fortune.com/2022/07/22/three-arrows-capital-disgraced-founders-emerge-5-weeks-hiding-tell-story-crypto-fund-collapse"]),
    P("Nat Eliason", "실패·파산", "크립토로 약 1,000만 달러를 잃은 회고", "본인 글", "손실", "회고 (원문 참조)", [],
      ["https://www.nateliason.com/blog/losing-10-million"], s2l=False),
    P("익명 (20만 달러 손실)", "실패·파산", "크립토 트레이딩으로 20만 달러 손실", "본인 글", "손실", "교훈 (원문 참조)", [],
      ["https://hackernoon.com/how-i-lost-dollar200000-trading-crypto-and-the-lessons-i-learned-5311378p"], s2l=False),
    P("익명 (110만 달러 손실)", "실패·파산", "하락장에서 110만 달러 손실, 무엇을 잘못했나", "본인 회고", "손실", "원문 참조", [],
      ["https://en.bitcoinsistemi.com/bitcoin-trader-who-lost-1-1-million-in-recent-downturn-reveals-what-he-did-wrong/amp"],
      s2l=False),
]

# group statistics (not people): the base rate behind the stories
STATS = [
    ("Hyperliquid에서 수익 낸 트레이더는 14% (1,000만 달러 이상 번 사람 170명)",
     "https://beincrypto.com/hyperliquid-traders-profitability"),
    ("Pump.fun 이용자 99% 이상이 손실이거나 1,000달러 미만 수익, 최근 90일 수익 지갑 6.25% (검색 요약 기준, 코인텔레그래프 보도 인용)",
     "https://dailycoin.com/only-25-wallets-cleared-10k-as-solana-meme-coins-surge/"),
    ("솔라나 밈코인 트레이더 수 81% 감소", "https://www.benzinga.com/content/47393289/solana-trader-count-plummets-81-as-meme-coin-craze-turns-toxic"),
    ("트레이더의 95%는 실패한다 (Scott Melker)", "https://cointelegraph.com/magazine/fail-better-scott-melker-defying-odds-with-crypto-trading"),
]

EXCLUDED = ["qwatio (Hyperliquid, 3일 연속 청산 -1,000만 달러로 알려짐): 원문 링크 확인 실패",
            "米哥 (비트겟 인터뷰, 10년 9,000배 주장): 원문 링크 특정 실패",
            "ETH ICO 6,200달러 → 2만 ETH, ICO 100만 ETH 고래: 원문 링크 특정 실패"]


# ---------------------------------------------------------------- report
def _load(name: str):
    p = BTC / name
    return json.loads(p.read_text()) if p.exists() else None


def _pct(x, nd=1):
    return f"{100 * x:+.{nd}f}%"


def _period_cells(res, keys=("IS", "VAL", "TEST")):
    out = []
    for k in keys:
        st = (res or {}).get("periods", {}).get(k)
        out.append(f"{st['sharpe']:.2f}" if st else "—")
    return out


FILTERS = [("tr_base", "없음 (기본 전략)", "—"),
           ("tr_sma50", "일봉 50일선 위에서만 롱, 아래에서만 숏", "DonAlt·Goodman·Brandt·블록미디어 (추세·상위 시간대)"),
           ("tr_sma100", "일봉 100일선 기준 같은 방식", "〃"),
           ("tr_sma200", "일봉 200일선 기준 같은 방식", "〃"),
           ("tr_adx20", "일봉 ADX 20 미만(횡보)이면 신규 진입 안 함", "Pentoshi·코인 형제 (횡보장 쉼)"),
           ("tr_adx25", "ADX 25 기준", "〃"),
           ("tr_noweekend", "토·일요일(UTC) 신규 진입 안 함", "Scott Melker"),
           ("tr_fng", "공포·탐욕 75 이상이면 롱 금지, 25 이하면 숏 금지", "역발상 (GCR·Dan 등)"),
           ("tr_funding", "펀딩비가 지난 1년 상위 10%면 롱 금지, 하위 10%면 숏 금지", "Dan (과레버리지 반대편)"),
           ("tr_cycle", "반감기 후 0~540일 숏 금지, 540~900일 롱 금지", "Rekt Capital·Bob Loukas (사이클)"),
           ("tr_volsize", "어제 변동성이 1년 중앙값보다 크면 작게, 작으면 크게 (0.5~2배)", "Brandt·CryptoCred (거래당 위험 고정)")]


def results_section() -> list[str]:
    base = _load("portfolio_tr_base.json")
    if not base:
        return ["(검증 결과 파일이 없다: 먼저 연구 스크립트를 돌려야 한다)"]
    b = base["periods"]
    L = ["## 3. 원칙을 비트코인 전략에 직접 시험했다", "",
         "### 3-1. 미리 정한 채택 규칙",
         "결과를 보기 전에 정했다: **같은 위험(2017~2023 하루 변동성 0.4%로 레버리지 재조정)에서 2017~2023과 2024.01~2025.06 "
         "두 기간 모두 샤프가 올라가야** 채택. 최악의 날 -2% 이내, 최대 낙폭 -10% 이내. 2025.07 이후는 보고만 하고 판단에 쓰지 않는다.", "",
         "### 3-2. 원칙 하나씩 (비트코인 전략 12개 규칙에 필터로 추가)", "",
         "| 원칙 (코드로 옮긴 것) | 출처 | 샤프 2017~2023 | 샤프 2024~2025.6 | 샤프 2025.7~ | 최악의 날 | 최대 낙폭 | 판정 |",
         "|---|---|---|---|---|---|---|---|"]
    for tag, what, who in FILTERS:
        r = _load(f"portfolio_{tag}.json")
        if not r:
            continue
        p = r["periods"]
        ok = tag != "tr_base" and p["IS"]["sharpe"] > b["IS"]["sharpe"] and p["VAL"]["sharpe"] > b["VAL"]["sharpe"] \
            and p["ALL"]["worst_day"] >= -0.02 and p["ALL"]["max_drawdown"] >= -0.10
        verdict = "기준" if tag == "tr_base" else ("통과" if ok else "탈락")
        L.append(f"| {what} | {who} | {p['IS']['sharpe']:.2f} | {p['VAL']['sharpe']:.2f} | {p['TEST']['sharpe']:.2f} | "
                 f"{_pct(p['ALL']['worst_day'], 2)} | {_pct(p['ALL']['max_drawdown'])} | {verdict} |")
    L += ["", "추세 필터(50·100·200일선)는 2024년 이후를 좋게 만들었지만 2017~2023을 나쁘게 만들었다(그리고 셋 다 최악의 날이 "
          "-2%를 넘었다). 횡보장 쉬기(ADX), 공포·탐욕, 펀딩비는 두 기간 중 하나 이상에서 나빠졌다. "
          "거래를 걸러 내면 같은 위험을 맞추려고 레버리지가 올라가서, 대부분의 필터가 최악의 날을 -2% 밖으로 밀어냈다.", ""]
    pl = _load("placebo.json")
    if pl:
        L += ["### 3-3. 운이었나? 같은 모양의 가짜 원칙과 비교 (플라시보)",
              "원칙 10개를 시험하면 아무 의미 없는 원칙도 두 기간 모두 좋아질 확률이 대략 4분의 1이다. 그래서 통과한 세 가지를 "
              "같은 모양의 가짜와 비교했다. (이 비교는 첫 결과를 본 뒤 추가한 것이다. 요일·사이클 비교군에는 진짜도 한 칸으로 들어 있다.)", "",
              "| 원칙 | 비교군 | 진짜의 순위 2017~2023 | 진짜의 순위 2024~2025.6 | 비교군 중 두 기간 모두 기본보다 나은 비율 |",
              "|---|---|---|---|---|"]
        import pandas as pd
        wk = pd.DataFrame(pl["weekday"])
        real = wk[wk["drop"] == "Sat+Sun"].iloc[0]
        L.append(f"| 주말 쉬기 | 요일 2개 쉬기 21가지 | {int((wk.IS > real.IS).sum()) + 1}/21 | {int((wk.VAL > real.VAL).sum()) + 1}/21 | "
                 f"{pl['weekday_share_beating_base_in_IS_and_VAL']:.0%} |")
        cy = pd.DataFrame(pl["cycle"])
        real = cy[cy.shift_days == 0].iloc[0]
        L.append(f"| 반감기 사이클 | 반감기 날짜를 30일씩 옮긴 {len(cy)}가지 | {int((cy.IS > real.IS).sum()) + 1}/{len(cy)} | "
                 f"{int((cy.VAL > real.VAL).sum()) + 1}/{len(cy)} | {pl['cycle_share_beating_base_in_IS_and_VAL']:.0%} |")
        vs = pd.DataFrame(pl["volsize"])
        rv = pl["volsize_real"]
        L.append(f"| 변동성 크기 조절 | 같은 배수를 날짜만 섞은 {len(vs)}가지 | {int((vs.IS > rv['IS']).sum()) + 1}/{len(vs) + 1} | "
                 f"{int((vs.VAL > rv['VAL']).sum()) + 1}/{len(vs) + 1} | {pl['volsize_share_beating_base_in_IS_and_VAL']:.0%} |")
        L += ["", "- **변동성 크기 조절**: 진짜가 가짜 40개보다 2017~2023에 모두 앞서고, 2024~2025.6에도 상위권. 가장 믿을 만하다.",
              "- **반감기 사이클**: 진짜 위상이 49개 중 2017~2023 1등, 2024~2025.6 상위권. 진짜 근처(±30~80일)로 옮긴 것도 좋아서 "
              "우연한 한 점은 아니다. 다만 사이클이 2~3번뿐이라 통계적 근거는 약하다. ETF 이후 사이클이 바뀌었다는 주장도 있다.",
              "- **주말 쉬기**: 2017~2023에는 1등이지만 2024~2025.6에는 중간. 가짜와 구별되지 않아 **채택하지 않았다**.", ""]
    L += ["### 3-4. 통과한 것끼리 묶기 (2017~2023 샤프로만 골랐다)", "",
          "| 조합 | 샤프 2017~2023 | 샤프 2024~2025.6 | 샤프 2025.7~ | 연 수익 2017~2023 | 연 수익 2024~2025.6 | 연 수익 2025.7~ | 최악의 날 | 최대 낙폭 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tag, name in (("tr_base", "기본 전략"), ("tr_volsize", "변동성 크기"), ("tr_vs_cycle", "변동성 크기 + 반감기 사이클 (**채택**)"),
                      ("tr_vs_weekend", "변동성 크기 + 주말 쉬기"), ("tr_vs_cycle_weekend", "셋 다")):
        r = _load(f"portfolio_{tag}.json")
        if r:
            p = r["periods"]
            L.append(f"| {name} | " + " | ".join(_period_cells(r)) + " | " +
                     " | ".join(_pct(p[k]["cagr"]) for k in ("IS", "VAL", "TEST")) +
                     f" | {_pct(p['ALL']['worst_day'], 2)} | {_pct(p['ALL']['max_drawdown'])} |")
    L += ["", "셋 다 넣은 것이 2024~2025.6에는 더 좋았지만, 고르는 기준(2017~2023 샤프)대로 '변동성 크기 + 반감기 사이클'을 택했다. "
          "2025.07 이후(판단에 안 쓴 기간)도 기본 전략 -0.34 → +0.21로 나아졌지만, 연 수익은 여전히 0 근처다.", ""]
    cl = _load("classic.json")
    if cl:
        L += ["### 3-5. 많이 쓰는 공개 전략 두 가지 (비트코인, 1배, 같은 비용)", "",
              "**변동성 돌파 (래리 윌리엄스)**: 2017~2023 샤프가 가장 좋은 변형을 골랐다.", "",
              "| 변형 | 샤프 2017~2023 | 샤프 2024~2025.6 | 샤프 2025.7~ | 샤프 2017 이전 | 최대 낙폭 2017~2023 |", "|---|---|---|---|---|---|"]
        want = [(0.5, 0, "long"), (0.5, 5, "long"), ("noise", 0, "long"), (0.5, 0, "both")]
        best = cl["vb_chosen_in_sample"]
        rows = [best] + [r for r in cl["vb"] if (r["k"], r["ma"], r["sides"]) in want]
        for r in rows:
            p = r["periods"]
            side = "롱만" if r["sides"] == "long" else "롱·숏"
            ma = f", 전일 종가 > {r['ma']}일선일 때만" if r["ma"] else ""
            tag = " (**2017~2023 최고**)" if r is best else ""
            L.append(f"| k={r['k']}{ma}, {side}{tag} | " + " | ".join(
                f"{p[k]['sharpe']:.2f}" if k in p else "—" for k in ("IS", "VAL", "TEST", "PRE2017")) +
                f" | {_pct(p['IS']['max_drawdown'])} |")
        L += ["", "**일목균형표**", "", "| 설정 | 샤프 2017~2023 | 샤프 2024~2025.6 | 샤프 2025.7~ | 샤프 2017 이전 |", "|---|---|---|---|---|"]
        for r in cl["ichimoku"]:
            p = r["periods"]
            L.append(f"| {r['tf']} {tuple(r['params'])} | " + " | ".join(
                f"{p[k]['sharpe']:.2f}" if k in p else "—" for k in ("IS", "VAL", "TEST", "PRE2017")) + " |")
        bl = _load("vb_blend.json")
        L += ["", "- 변동성 돌파는 혼자서도 2017~2023·2024~2025.6에 플러스였지만 2025.07 이후 마이너스이고, 1배로 해도 하루 -10% 이상, "
              "최대 낙폭 -27%라서 '하루 손실 최소' 원칙과 맞지 않는다. 롱·숏 양방향은 더 나빴다.",
              "- 일목균형표는 2024~2025.6에 모든 설정이 마이너스 → 탈락."]
        if bl:
            k = "k=0.7 ma=0 w=0.25"
            if k in bl:
                x = bl[k]
                L.append(f"- 변동성 돌파를 지금 전략에 같은 위험으로 25% 섞으면 샤프 2017~2023 {x['IS']['base']:.2f} → {x['IS']['blend']:.2f}, "
                         f"2024~2025.6 {x['VAL']['base']:.2f} → {x['VAL']['blend']:.2f}이지만 2025.07~ {x['TEST']['base']:.2f} → "
                         f"{x['TEST']['blend']:.2f}로 나빠졌다. 이미 전략 안의 돌파 규칙들과 상관이 {x['IS']['corr']:.2f}로 높아 더하는 것이 적고, "
                         "봇에 새 주문 방식(장중 돌파 진입·UTC 자정 청산)을 넣어야 해서 **이번에는 넣지 않았다**.")
        L.append("")
    lv = [(t, _load(f"portfolio_{t}.json")) for t in ("tr_base", "tr_lev5x", "tr_lev10x", "tr_lev10x_nocap")]
    if all(x for _, x in lv):
        L += ["### 3-6. 큰 숫자 이야기의 비밀: 레버리지 (필터를 넣기 전 전략, 레버리지만 바꿈)", "",
              "| 설정 | 연 수익 2017~2023 | 연 수익 2025.7~ | 최악의 날 | 최대 낙폭 (전체) | 최대 낙폭 2025.7~ |", "|---|---|---|---|---|---|"]
        names = {"tr_base": "필터 전 기본 (0.6배)", "tr_lev5x": "5배 (3.0배)", "tr_lev10x": "10배 (6.0배), 손실 한도 유지",
                 "tr_lev10x_nocap": "10배, 손실 한도 끔"}
        for t, r in lv:
            p = r["periods"]
            L.append(f"| {names[t]} | {_pct(p['IS']['cagr'])} | {_pct(p['TEST']['cagr'])} | {_pct(p['ALL']['worst_day'], 1)} | "
                     f"{_pct(p['ALL']['max_drawdown'])} | {_pct(p['TEST']['max_drawdown'])} |")
        L += ["", "레버리지 10배에 손실 한도까지 끄면 2017~2023 연 수익이 세 자릿수가 된다 — SNS에 나오는 숫자가 이렇게 만들어진다. "
              "같은 설정은 하루 -17%, 최고점 대비 -63%를 겪고, 최근 1년 반은 연 -15%다. 이 계산은 청산(강제 청산)을 넣지 않았으므로 "
              "실제로는 더 나쁘다. Wynn·Machi·3AC가 같은 길을 갔다.", ""]
    fin = _load("portfolio_btc_final_traders.json")
    par = _load("parity_traders.json")
    if fin:
        L += ["### 3-7. 봇에 반영한 것",
              f"- `config/rules_strategy.json`에 `\"filters\": [\"cycle\"]`, `\"vol_size\": true`, 레버리지 {fin['leverage']:.2f}배(같은 위험으로 재조정). "
              "위험 설정(하루 손실 한도 1%, 킬 스위치 -2%, 수익 잠금 +3%, 낙폭 브레이크)은 그대로.",
              "- 봇은 매일 00:00 UTC에 바이낸스 일봉(최근 1,000일)으로 연구와 같은 코드(`coinbot/research/filters.py`)를 돌려 "
              "그날 롱·숏 허용과 크기 배수를 정한다. 일봉을 못 받으면 그날 신규 진입을 하지 않는다(10분마다 재시도).",
              "- 다음 반감기(2028년 4월 예상)가 오면 `filters.py`의 날짜 목록에 추가해야 한다. 마지막 반감기가 1,400일 넘게 지나면 봇이 경고한다."]
        if par:
            for w in par["windows"]:
                L.append(f"- 실제 1분봉 재생 {w['start']}부터 {w['days']}일: 연구 거래 {w['total']}건 중 **{w['matched']}건 일치**, "
                         f"연구에 없는 봇 거래 {w['extra']}건, 필터가 막은 거래 {w['blocked_by_filter']}건.")
        L.append("")
    return L


def main() -> None:
    n = len(PEOPLE)
    s2l = sum(p.s2l for p in PEOPLE)
    cnt = Counter(t for p in PEOPLE for t in set(p.tags))
    by_cat = Counter(p.cat for p in PEOPLE)
    L = ["# 코인 투자자 조사: 적은 돈을 큰돈으로 만들었다는 사람들의 원칙, 그리고 실제 검증", "",
         f"조사한 사람·지갑 **{n}명**. 이 중 '적은 돈 → 큰돈'(또는 수백만 달러 이상의 결과) 이야기가 보도된 경우 **{s2l}명**, "
         f"나머지 {n - s2l}명은 결과 숫자는 없지만 원칙이 자주 인용되는 트레이더·분석가·대회 기록·실패 사례다. "
         "**목표였던 '소액 → 거액 100명'은 채우지 못했다** — 출처 링크를 확인할 수 있는 경우만 넣었기 때문이다.", "",
         "## 1. 먼저 결론",
         "1. **큰 숫자 이야기의 대부분은 고레버리지, 밈코인·신규 코인 선점, 사전 정보 의혹, 아주 이른 시기의 장기 보유다.** "
         "그중 상당수는 나중에 크게 잃었다(Wynn, Machi, 10월 관세 트레이더, 3AC, SBF, 일본 두바이 이주자, Murad의 미실현 수익).",
         "2. **오래 살아남은 사람들의 원칙은 놀랄 만큼 비슷하다**: 위험 관리가 먼저, 손절, 낮은 레버리지, 올인 금지, 물타기 금지. "
         "이 원칙들은 이 봇에 이미 들어 있다(하루 손실 한도·킬 스위치·레버리지 0.5배·규칙당 작은 비중).",
         "3. 코드로 옮길 수 있는 원칙 12가지(필터 9, 크기 조절 1, 공개 전략 2)를 비트코인 전략에 시험했고, **2가지를 채택**했다: "
         "변동성에 따라 크기 조절(Brandt·CryptoCred), 반감기 사이클(Rekt Capital·Loukas). 추세 필터·횡보장 쉬기·공포탐욕·펀딩비·일목은 "
         "미리 정한 기준을 통과하지 못했고, 주말 쉬기는 기준은 통과했지만 우연과 구별되지 않아(3-3) 뺐다. 변동성 돌파는 섞어 봤지만 넣지 않았다(3-5).",
         "4. 채택 후에도 최근 성적은 여전히 0 근처다(아래 3-4). **이 조사로 '돈을 잃지 않는 봇'이 되지는 않는다.**", "",
         "## 2. 사람들이 말하는 원칙 (몇 명이 말했나)", "",
         "| 원칙 | 말한 사람 수 | 봇에 있나 |", "|---|---|---|"]
    in_bot = {"risk": "있음 (하루 손실 한도·킬 스위치·낙폭 브레이크)", "stop": "있음 (규칙마다 손절, 매분 확인)",
              "lowlev": "있음 (12개 규칙이 모두 잡아도 0.5배, 변동성 배수로 최대 1배)", "sizing": "있음 (규칙당 자본의 약 1~18%, 변동성 배수 0.5~2배 적용 전)", "noavg": "있음 (같은 규칙·방향은 한 포지션만)",
              "trend": "규칙 안에 일부 (추세 필터는 시험 탈락)", "patience": "시험 탈락 (ADX 필터)", "contrarian": "시험 탈락 (공포탐욕·펀딩비)",
              "cycle": "**채택** (반감기 필터)", "hold": "해당 없음 (단기 매매 봇)", "dca": "해당 없음", "cash": "있음 (평소 대부분 현금)",
              "system": "있음 (전부 자동)", "emotion": "있음 (전부 자동)", "early": "따라 하지 않음 (정보 우위·운)",
              "conviction": "따라 하지 않음", "highlev": "따라 하지 않음 (3-6 참고)"}
    for t, desc in TAGS.items():
        if cnt.get(t):
            L.append(f"| {desc} | {cnt[t]} | {in_bot.get(t, '')} |")
    L += ["", "주의: '고레버리지'와 '초기 진입·정보 우위'는 원칙이라기보다 **큰 숫자를 만든 행동**이다. "
          "같은 행동을 한 사람 중 실패해서 기사가 안 난 사람이 훨씬 많다(아래 통계).", "",
          "### 생존 편향: 기사에 나오지 않는 사람들"]
    for s, u in STATS:
        L.append(f"- {s} ([출처]({u}))")
    L += ["", "성공담은 이긴 사람만 기사가 된다. 위 숫자가 바탕이다: 같은 방법을 쓴 사람 대부분은 잃었다.", ""]
    L += results_section()
    L += ["## 4. 조사한 사람 전체 목록", "",
          "금액은 보도된 그대로이며 여기서 확인하지 않았다. '확인 수준'은 온체인(지갑 공개) > 대회·리더보드 > 언론 취재 > 본인 주장 > 홍보성 순으로 믿을 만하다. "
          "'소액→거액' 열이 ○인 경우가 처음 요청한 '적은 돈을 큰돈으로 만들었다는 사람'이다.", ""]
    k = 0
    for cat in CATS:
        rows = [p for p in PEOPLE if p.cat == cat]
        if not rows:
            continue
        L += [f"### {cat} ({len(rows)}명)", "", "| # | 이름 | 보도된 이야기 | 확인 수준 | 이후 | 원칙 | 소액→거액 | 출처 |",
              "|---|---|---|---|---|---|---|---|"]
        for p in rows:
            k += 1
            links = ", ".join(f"[{i + 1}]({u})" if u.startswith("http") else u for i, u in enumerate(p.urls))
            L.append(f"| {k} | {p.name} | {p.story} | {p.level} | {p.after} | {p.rules} | {'○' if p.s2l else ''} | {links} |")
        L.append("")
    L += ["### 출처를 확인하지 못해 뺀 사람", ""] + [f"- {x}" for x in EXCLUDED] + ["",
          "## 5. 법·광고 주의 (판매·홍보 계획 관련, 법률 자문 아님)",
          "- 이 조사의 숫자(남의 수익)를 봇 홍보에 쓰면 과장 광고가 될 수 있다. 이 봇의 백테스트 숫자와 섞어 쓰지 말 것.",
          "- 유료로 매매 신호·전략을 파는 것은 유사투자자문업 신고 대상일 수 있고, 수익 인증 영상은 표시·광고 규제 대상일 수 있다. "
          "판매 전 전문가 확인이 필요하다(review.md 2-6).", ""]
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT}: {n} people, {s2l} small-to-large stories, {k} rows")


if __name__ == "__main__":
    main()

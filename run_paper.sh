#!/usr/bin/env bash
# 코인원 모의매매(가짜 돈 100만원)를 계속 돌린다. 봇이 죽으면 30초 뒤 다시 켠다(상태는 state/에 남아 이어진다).
# 계좌 시작 시각은 2026-12-09 20:12(한국시간). 봇이 꺼져 있던 시간은 켜질 때 코인원 실제 가격으로 1분씩 다시 돌려 채운다.
# 멈추기: Ctrl+C, 또는 state/STOP 파일(신규 진입 중단) / state/FLATTEN 파일(전부 청산 후 종료).
# 상태 보기: python -m coinbot.live.status
cd "$(dirname "$0")"
mkdir -p state
while true; do
  python -m coinbot.live.rulebot run --exchange coinone --network paper --cash 1000000 \
      --strategy config/rules_strategy_coinone.json --paper-start 2026-12-09T11:12Z >> state/paper.log 2>&1
  [ -f state/FLATTEN ] && break
  sleep 30
done

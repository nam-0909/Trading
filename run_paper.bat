@echo off
rem 코인원 모의매매(가짜 돈 100만원). 창을 닫으면 멈춘다. 상태 보기: python -m coinbot.live.status
rem 계좌 시작 시각은 2026-12-09 20:12(한국시간). 꺼져 있던 시간은 켜질 때 코인원 실제 가격으로 1분씩 다시 돌려 채운다.
cd /d "%~dp0"
if not exist state mkdir state
:loop
python -m coinbot.live.rulebot run --exchange coinone --network paper --cash 1000000 --strategy config/rules_strategy_coinone.json --paper-start 2026-12-09T11:12Z >> state\paper.log 2>&1
if exist state\FLATTEN goto end
timeout /t 30 >nul
goto loop
:end

@echo off
rem 코인원 모의매매(가짜 돈 100만원). 창을 닫으면 멈춘다. 상태 보기: python -m coinbot.live.status
cd /d "%~dp0"
if not exist state mkdir state
:loop
python -m coinbot.live.rulebot run --exchange coinone --network paper --cash 1000000 --strategy config/rules_strategy_coinone.json >> state\paper.log 2>&1
if exist state\FLATTEN goto end
timeout /t 30 >nul
goto loop
:end

@echo off
rem Coinone paper trading (fake 1,000,000 KRW). Closing this window stops it.
rem Status: python -m coinbot.live.status   Account start: 2026-12-09 20:12 KST.
rem Time the PC was off is replayed minute by minute on real Coinone prices when it starts again.
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist requirements.txt (
  echo The bot files are not next to this file.
  echo Extract the whole ZIP first: right-click the ZIP, "Extract All",
  echo then run run_paper.bat inside the extracted folder.
  pause
  exit /b 1
)
if not exist state mkdir state
where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then run this file again.
  pause
  exit /b 1
)
if not exist state\installed.txt (
  echo First run: installing the required packages...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Package install failed. See the messages above.
    pause
    exit /b 1
  )
  echo ok> state\installed.txt
)
echo Paper bot running. Log: state\paper.log   Leave this window open.
:loop
python -m coinbot.live.rulebot run --exchange coinone --network paper --cash 1000000 --strategy config/rules_strategy_coinone.json --paper-start 2026-12-09T11:12Z >> state\paper.log 2>&1
if exist state\FLATTEN goto end
echo.
echo Bot stopped. Last lines of state\paper.log:
powershell -NoProfile -Command "Get-Content -Encoding UTF8 -Tail 8 state\paper.log"
echo Restarting in 30 seconds...
timeout /t 30 >nul
goto loop
:end

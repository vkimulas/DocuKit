@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe benchmark\run.py --output benchmark\results_offline.json
) else (
  python benchmark\run.py --output benchmark\results_offline.json
)
pause

@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if not exist "logs" mkdir "logs"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 src\fetch_snapshots.py >> "logs\daily_snapshots.log" 2>&1
"%PY%" -X utf8 src\predict_today.py >> "logs\daily_snapshots.log" 2>&1

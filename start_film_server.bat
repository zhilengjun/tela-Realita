@echo off
setlocal
chcp 65001 >nul
title Realita Film Workbench
cd /d "%~dp0"

echo.
echo  Realita Film Workbench
echo  URL   : http://127.0.0.1:8787
echo  Stop  : close this window or press Ctrl+C
echo  First run: select all model files in Settings (top right).
echo.

start "" /min powershell -NoProfile -Command "Start-Sleep 2; Start-Process 'http://127.0.0.1:8787'"

python scripts\film_server.py

echo.
echo Server stopped.
pause

@echo off
setlocal
cd /d "%~dp0frontend" || exit /b 1
where npm.cmd >nul 2>&1 || (echo Install Node.js LTS and reopen CMD.& pause & exit /b 1)
if not exist node_modules\vite\bin\vite.js (
  call npm ci --no-audit --no-fund || (pause & exit /b 1)
)
echo Open http://127.0.0.1:5173/research/gameplay or use the port printed by Vite.
call npm run dev -- --host 127.0.0.1
pause

@echo off
setlocal
powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0frontend\research-inference\generate_local_sample.ps1"
set "rc=%errorlevel%"
echo Exit code: %rc%
pause
exit /b %rc%

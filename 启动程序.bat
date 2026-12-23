@echo off
setlocal
cd /d "%~dp0"
if not exist ".runtime\python\python.exe" (
  echo Missing runtime. Extract the complete program folder first.
  pause
  exit /b 1
)
".runtime\python\python.exe" "launch_portable.py" %*
if errorlevel 1 (
  echo Startup failed. Keep this window open to inspect the error.
  pause
)
endlocal

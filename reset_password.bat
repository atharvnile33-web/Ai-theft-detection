@echo off
setlocal
cd /d "%~dp0"
set "VPY=%~dp0venv\Scripts\python.exe"
"%VPY%" -c "import flask" >nul 2>&1
if errorlevel 1 (
  echo The libraries are not installed yet. Double-click run.bat first.
  pause
  exit /b
)
"%VPY%" reset_password.py
pause

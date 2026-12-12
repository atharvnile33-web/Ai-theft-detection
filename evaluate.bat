@echo off
setlocal
cd /d "%~dp0"
title Theft Detection - test on your clips
set "VPY=%~dp0venv\Scripts\python.exe"
"%VPY%" -c "import cv2, ultralytics" >nul 2>&1
if errorlevel 1 (
  echo The libraries are not installed yet. Double-click run.bat first, then run this again.
  pause
  exit /b
)
echo Put normal clips in test_clips\normal and acted theft clips in test_clips\theft
echo.
set /p ITEMS=Use the item check as well? y or n: 
if /i "%ITEMS%"=="y" ("%VPY%" evaluate.py --items) else ("%VPY%" evaluate.py)
echo.
echo The results are in the results folder.
pause

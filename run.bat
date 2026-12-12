@echo off
setlocal
cd /d "%~dp0"
title Theft Detection setup and launcher
set "VPY=%~dp0venv\Scripts\python.exe"
set "CHECK=import cv2, flask, waitress, imageio_ffmpeg, lap, ultralytics"

rem 1. A venv that was copied or moved from another folder does not work. Remove it so a new one is made.
if not exist "%VPY%" goto make_env
"%VPY%" -c "import sys" >nul 2>&1
if not errorlevel 1 goto check_libs
echo The Python environment in this folder is broken, probably because the folder was moved or renamed.
echo Making a new one...
rmdir /s /q venv

:make_env
set PYCMD=
py -3.12 --version >nul 2>&1 && set PYCMD=py -3.12
if not defined PYCMD py -3.11 --version >nul 2>&1 && set PYCMD=py -3.11
if defined PYCMD goto have_python
echo Python 3.11 or 3.12 was not found. Installing Python 3.12 now...
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
echo.
echo Finished. Close this window and double-click run.bat once more.
pause
exit /b

:have_python
echo Creating the Python environment...
%PYCMD% -m venv venv
if exist "%VPY%" goto check_libs
echo Could not create the Python environment. Try moving this folder to a simple path such as D:\theft_detection
pause
exit /b

rem 2. Install the libraries if any of them is missing (checked every time, so a broken install is repaired).
:check_libs
"%VPY%" -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto start_app
echo Installing libraries. The first time this takes several minutes and needs internet...
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements.txt
"%VPY%" -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto start_app
echo.
echo Installation failed. Check the internet connection and run this file again.
echo If it fails again, delete the venv folder and run this file again.
pause
exit /b

:start_app
echo Starting the application. The browser will open by itself.
"%VPY%" app.py
pause

@echo off
rem Starts the theft detection app automatically when you sign in to Windows.
cd /d "%~dp0"
set STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup
(
  echo @echo off
  echo cd /d "%~dp0"
  echo start "Theft Detection" /min cmd /c run.bat
) > "%STARTUP%\TheftDetection.bat"
echo Done. The app will start by itself when you sign in to Windows.
echo Also tick "Start all cameras when the app opens" in the Control panel.
echo To undo this, run remove_autostart.bat
pause

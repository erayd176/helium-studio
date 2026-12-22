@echo off
rem Ctrl+Alt hotkeys for Helium Studio that work while another window has focus. Start the studio first.
title Helium Hotkeys
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Start "Helium Studio.bat" once first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m scripts.hotkeys
pause

@echo off
rem Double-click to start Helium Studio on Windows. The first start sets it up.
title Helium Studio
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1"
if errorlevel 1 pause

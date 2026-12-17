@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. Set up the desktop app using the README instructions.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" desktop_app.py
if errorlevel 1 pause

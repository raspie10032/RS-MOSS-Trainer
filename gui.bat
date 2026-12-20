@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" gui.py %*
) else (
    python gui.py %*
)
if errorlevel 1 pause

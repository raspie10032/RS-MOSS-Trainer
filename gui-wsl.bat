@echo off
setlocal
rem Use the default WSL2 distro and its Linux venv. WSLg is required.
cd /d "%~dp0"
if errorlevel 1 exit /b 1
wsl.exe --cd "%CD%" --exec bash ./gui.sh
if errorlevel 1 pause

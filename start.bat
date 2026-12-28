@echo off
rem Double-click to open Streamflow. The first start sets up a small Python environment.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Setting up, about a minute...
  py -3 -m venv .venv 2>nul || python -m venv .venv || (echo Python 3.11 or newer is needed: https://www.python.org/downloads/ & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt || (echo Setup failed. Check the internet connection and try again. & pause & exit /b 1)
)
".venv\Scripts\python.exe" -m streamflow %*
if errorlevel 1 pause

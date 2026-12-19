@echo off
setlocal
cd /d "%~dp0"
set "CUPY_CACHE_DIR=%~dp0.cuda"
set "PYTHONDONTWRITEBYTECODE=1"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m fastlight3 preview
) else if exist "C:\FastLight\.venv\Scripts\python.exe" (
  "C:\FastLight\.venv\Scripts\python.exe" -m fastlight3 preview
) else (
  echo Run setup.ps1 first to install FastLight's dependencies.
  pause
  exit /b 1
)
if errorlevel 1 pause

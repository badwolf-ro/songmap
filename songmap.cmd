@echo off
rem songmap launcher for Windows - runs songmap.py in this folder's own venv (built by setup.ps1).
setlocal
set "S=%~dp0"
if not exist "%S%.venv\Scripts\python.exe" (
  echo songmap: no venv yet - run "%S%setup.ps1" 1>&2
  exit /b 1
)
set "HF_HUB_DISABLE_TELEMETRY=1"
set "PYTHONWARNINGS=ignore"
set "TRANSFORMERS_VERBOSITY=error"
set "PYTHONUTF8=1"
"%S%.venv\Scripts\python.exe" "%S%songmap.py" %*
exit /b %ERRORLEVEL%

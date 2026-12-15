@echo off
setlocal
set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" if defined VIRTUAL_ENV set "PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=E:\Anaconda\envs\codex\python.exe"
if not exist "%PYTHON%" set "PYTHON=E:\Anaconda\envs\hammer_env\python.exe"
if not exist "%PYTHON%" (
  where python.exe >nul 2>&1
  if errorlevel 1 (
    echo Python not found. See README.md for setup instructions.
    pause
    exit /b 1
  )
  set "PYTHON=python.exe"
)
"%PYTHON%" -X utf8 -B "%~dp0launch.py" %*
if errorlevel 1 (
  echo Unable to open the viewer. Please check the error above.
  pause
  exit /b 1
)

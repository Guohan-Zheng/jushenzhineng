@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONIOENCODING=utf-8"
set "PY=python"
if exist "lerobot_env\Scripts\python.exe" set "PY=lerobot_env\Scripts\python.exe"
"%PY%" "%~dp0visual_servo.py" %*
exit /b %ERRORLEVEL%

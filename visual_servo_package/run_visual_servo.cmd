@echo off
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
python "%~dp0visual_servo.py" %*
exit /b %ERRORLEVEL%

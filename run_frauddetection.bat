@echo off
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
    python -m venv venv || goto :error
    venv\Scripts\python -m pip install -r requirements.txt || goto :error
)
venv\Scripts\python run.py %*
if errorlevel 1 goto :error
exit /b 0

:error
echo Startup failed. See the output above.
pause
exit /b 1

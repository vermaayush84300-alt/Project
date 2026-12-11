@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title HRPredict AI - Windows Launcher

echo.
echo ============================================================
echo              HRPredict AI - Windows Setup
echo ============================================================
echo Project folder: %CD%

echo.
echo [1/4] Finding a supported Python installation...
set "PY_CMD="
where py >nul 2>&1
if not errorlevel 1 (
    py -3.13 --version >nul 2>&1 && set "PY_CMD=py -3.13"
    if not defined PY_CMD py -3.12 --version >nul 2>&1 && set "PY_CMD=py -3.12"
    if not defined PY_CMD py -3.11 --version >nul 2>&1 && set "PY_CMD=py -3.11"
)
if not defined PY_CMD (
    where python >nul 2>&1
    if not errorlevel 1 (
        python -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=python"
    )
)
if not defined PY_CMD (
    echo ERROR: Python 3.11, 3.12 or 3.13 was not found.
    echo Install Python from https://www.python.org/downloads/windows/
    echo Enable "Add Python to PATH" during installation.
    pause
    exit /b 1
)
echo Using: %PY_CMD%

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [2/4] Creating project virtual environment...
    %PY_CMD% -m venv ".venv"
    if errorlevel 1 (
        echo ERROR: Could not create .venv.
        pause
        exit /b 1
    )
) else (
    echo.
    echo [2/4] Using existing .venv environment...
)

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv\Scripts\python.exe was not created.
    pause
    exit /b 1
)
if not exist "requirements.txt" (
    echo ERROR: requirements.txt is missing from %CD%
    echo Extract the complete ZIP and open the folder containing app.py.
    pause
    exit /b 1
)

echo.
echo [3/4] Installing project packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: Could not upgrade pip. Check your internet connection.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --prefer-binary -r "%CD%\requirements.txt"
if errorlevel 1 (
    echo.
    echo ERROR: Package installation failed.
    echo Check internet access, then run this command manually:
    echo .venv\Scripts\python.exe -m pip install --prefer-binary -r requirements.txt
    pause
    exit /b 1
)

echo.
echo [4/4] Checking dataset and starting dashboard...
".venv\Scripts\python.exe" check_setup.py
if errorlevel 1 (
    echo ERROR: Project setup check failed. Read the message above.
    pause
    exit /b 1
)
echo.
echo Dashboard address: http://localhost:8501
echo Keep this terminal open while using HRPredict AI.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo ERROR: Streamlit could not start. Copy the full error above.
    pause
    exit /b 1
)
endlocal

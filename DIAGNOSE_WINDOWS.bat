@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Creating diagnostic_report.txt...
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" check_setup.py > diagnostic_report.txt 2>&1
  ".venv\Scripts\python.exe" -m pip --version >> diagnostic_report.txt 2>&1
  ".venv\Scripts\python.exe" -m pip show streamlit pandas numpy scikit-learn plotly joblib >> diagnostic_report.txt 2>&1
) else (
  python check_setup.py > diagnostic_report.txt 2>&1
  python -m pip --version >> diagnostic_report.txt 2>&1
  python -m pip show streamlit pandas numpy scikit-learn plotly joblib >> diagnostic_report.txt 2>&1
)
echo.
echo Diagnostic report saved to:
echo %CD%\diagnostic_report.txt
echo.
type diagnostic_report.txt
echo.
echo Send diagnostic_report.txt and a screenshot of the full terminal error when asking for help.
pause

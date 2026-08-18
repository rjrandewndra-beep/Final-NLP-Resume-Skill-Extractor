@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found.
    echo First run: py -3.13 -m venv .venv
    echo Then run: .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

".venv\Scripts\python.exe" check_project.py
if errorlevel 1 (
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run src\app.py
endlocal

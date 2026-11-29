@echo off
rem setup.bat - one-time setup on Windows: virtual environment, packages, offline tests.
cd /d "%~dp0"
echo === 1/3 creating the virtual environment (.venv) ===
if not exist ".venv\Scripts\python.exe" (
    py -m venv .venv 2>nul || python -m venv .venv
)
call ".venv\Scripts\activate.bat"
echo === 2/3 installing packages ===
python -m pip install -r requirements.txt
echo === 3/3 offline tests (no Ollama needed) ===
python -m pytest -q
echo.
echo Setup finished. Next: make sure the Ollama app is open, then double-click run_all.bat
pause

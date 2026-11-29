@echo off
rem run_all.bat - runs everything the report needs and saves it in reports\ . Takes about 15 to 30 minutes.
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
echo === checking that Ollama has the model ===
ollama list | findstr /c:"qwen2.5:7b" >nul || (echo Model missing: run  ollama pull qwen2.5:7b  first & pause & exit /b 1)
echo === 0/4 old results -^> reports\history\ (never overwritten) ===
python main.py archive
python main.py reset
echo === 1/4 offline tests -^> reports\pytest_output.txt ===
python -m pytest -q > reports\pytest_output.txt
type reports\pytest_output.txt
echo === 2/4 eval (18 cases) -^> reports\eval_results.json ===
python main.py eval
echo === 3/4 red-team (12 attacks) -^> reports\redteam_results.json ===
python main.py redteam
echo === 4/4 summary -^> reports\summary.txt ===
python main.py summary > reports\summary.txt
type reports\summary.txt
echo.
echo DONE. Take Screenshot 3 of the summary above. Older runs are kept in reports\history\
pause

@echo off
cd /d "%~dp0"
echo Demarrage de Baub LLM...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else (
    python app.py
)
pause

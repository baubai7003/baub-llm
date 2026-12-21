@echo off
cd /d "%~dp0"
echo Construction de BaubLLM.exe ...
powershell -NoProfile -ExecutionPolicy Bypass -File "build_exe.ps1"
if errorlevel 1 (echo.& echo ERREUR : le build a echoue.) else (echo.& echo OK : BaubLLM.exe est pret dans ce dossier.)
pause

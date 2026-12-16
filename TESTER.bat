@echo off
setlocal
title Let'sGo - test video
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if not exist "ml\.venv\.pret" (
    echo Rien n'est installe pour l'instant : lance d'abord LANCER.bat
    goto end
)
"ml\.venv\Scripts\python.exe" "ml\brick.py" web
:end
echo.
pause

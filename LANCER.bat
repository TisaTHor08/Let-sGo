@echo off
setlocal
title Let'sGo - entrainement
cd /d "%~dp0"
set "PATH=%PATH%;%LocalAppData%\Programs\Python\Launcher;%LocalAppData%\Programs\Python\Python312"
set "PYTHONIOENCODING=utf-8"

if exist "ml\.venv\.pret" goto run

py -3.12 -c "" >nul 2>&1 && goto setup
echo Python 3.12 absent, installation...
winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements
py -3.12 -c "" >nul 2>&1 && goto setup
echo.
echo Python 3.12 est introuvable. S'il vient d'etre installe, ferme cette fenetre et relance LANCER.bat.
echo Sinon : https://www.python.org/downloads/release/python-31210/
goto end

:setup
powershell -NoProfile -ExecutionPolicy Bypass -File "ml\setup.ps1"
if errorlevel 1 (
    echo.
    echo L'installation a echoue ou a ete coupee. Relance LANCER.bat pour reessayer.
    goto end
)
type nul > "ml\.venv\.pret"

:run
"ml\.venv\Scripts\python.exe" "ml\brick.py" auto %*

:end
echo.
pause

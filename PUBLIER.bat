@echo off
setlocal
title Let'sGo - publier le modele sur GitHub
cd /d "%~dp0"
set "PATH=%PATH%;%ProgramFiles%\GitHub CLI"
set "PYTHONIOENCODING=utf-8"
if not exist "ml\.venv\.pret" (
    echo Rien n'est installe pour l'instant : lance d'abord LANCER.bat
    goto end
)
where gh >nul 2>&1 || winget install -e --id GitHub.cli --accept-source-agreements --accept-package-agreements
gh auth status >nul 2>&1 && goto publish
echo.
echo Connexion a GitHub : un code va s'afficher, saisis-le sur https://github.com/login/device
gh auth login --hostname github.com --git-protocol https --web
:publish
"ml\.venv\Scripts\python.exe" "ml\brick.py" publish
:end
echo.
pause

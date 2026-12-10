@echo off
chcp 65001 >nul
title Tela Studio
cd /d "%~dp0"

if exist ".env" (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        set "line=%%A"
        if not "%%A"=="" if not "!line:~0,1!"=="#" set "%%A=%%B"
    )
)

if "%TELA_HOST%"=="" set TELA_HOST=127.0.0.1
if "%TELA_PORT%"=="" set TELA_PORT=8788

echo Starting Tela Studio at http://%TELA_HOST%:%TELA_PORT% ...
start "" "http://%TELA_HOST%:%TELA_PORT%"
python "%~dp0server.py"
pause

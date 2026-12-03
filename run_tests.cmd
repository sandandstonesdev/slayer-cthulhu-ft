@echo off
REM Testy konwencji slayer-ft — offline, CPU, ok. 2 s (7 testow).
REM Odpalanie: podwojne klikniecie albo z konsoli. Bez envu cthulhu sprobuje pythona z PATH.
setlocal
cd /d "%~dp0slayer-ft"

set "PY=%USERPROFILE%\miniconda3\envs\cthulhu\python.exe"
if exist "%PY%" goto run
where python >nul 2>nul
if errorlevel 1 (
    echo Brak pythona: ani env cthulhu, ani PATH. Patrz SETUP_WORKSPACE.md.
    goto end
)
set "PY=python"

:run
"%PY%" -X utf8 tests\test_conventions.py
if errorlevel 1 (
    echo.
    echo TESTY NIE PRZESZLY — nie odpalaj notebookow, napraw najpierw.
) else (
    echo.
    echo 7 x OK — mozesz odpalac notebooki.
)

:end
pause

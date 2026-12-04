@echo off
REM Testy konwencji slayer-ft — offline, CPU, ok. 2 s (7 testow). Windows.
REM Odpalanie: podwojne klikniecie albo z konsoli.
REM Nadpisie pythona:   set CTHULHU_PYTHON=D:\envs\cthulhu\python.exe
REM Kolejnosc szukania: CTHULHU_PYTHON -^> env cthulhu w standardowej lokalizacji
REM                     minicondy/anacondy -^> python z PATH.
setlocal
cd /d "%~dp0slayer-ft"

if defined CTHULHU_PYTHON (
    set "PY=%CTHULHU_PYTHON%"
    goto run
)
if exist "%USERPROFILE%\miniconda3\envs\cthulhu\python.exe" (
    set "PY=%USERPROFILE%\miniconda3\envs\cthulhu\python.exe"
    goto run
)
if exist "%USERPROFILE%\anaconda3\envs\cthulhu\python.exe" (
    set "PY=%USERPROFILE%\anaconda3\envs\cthulhu\python.exe"
    goto run
)
where python >nul 2>nul
if errorlevel 1 (
    echo Brak pythona: ustaw CTHULHU_PYTHON albo zainstaluj env cthulhu ^(SETUP_WORKSPACE.md^).
    goto end
)
set "PY=python"

:run
"%PY%" -X utf8 tests\test_conventions.py
if errorlevel 1 (
    echo.
    echo TESTY NIE PRZESZLY — nie odpalaj notebookow ani run_smoke/run_full.
) else (
    echo.
    echo 7 x OK — mozesz odpalac notebooki i skrypty runu.
)

:end
pause

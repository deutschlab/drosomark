@echo off
rem Open the drosomark marking app for one project folder (Windows: double-click it in Explorer;
rem launch_mark.command on macOS and launch_mark.sh on Linux do the same).
rem
rem Copy this file into the project folder and run it there. It:
rem   1. uses the project folder DROSOMARK_DIR, or else the folder this file is in;
rem   2. finds Python: DROSOMARK_PYTHON if set; else the conda environment named by
rem      DROSOMARK_CONDA_ENV; else .venv in the project folder or the folder above it; else the
rem      `python` on PATH;
rem   3. reads the annotator id from ANNOTATOR.txt in the project folder (its first line that
rem      is not blank and does not start with ;), or asks for it;
rem   4. runs `python -m drosomark mark --dir <folder> --annotator <id>`.
setlocal EnableExtensions

set "HERE=%~dp0"
if "%HERE:~-1%"=="\" set "HERE=%HERE:~0,-1%"
set "DIR=%HERE%"
if defined DROSOMARK_DIR set "DIR=%DROSOMARK_DIR%"

if defined DROSOMARK_PYTHON goto use_given
if defined DROSOMARK_CONDA_ENV goto use_conda
if exist "%DIR%\.venv\Scripts\python.exe" goto use_venv
if exist "%DIR%\..\.venv\Scripts\python.exe" goto use_parent_venv
where python >nul 2>nul
if errorlevel 1 (
    set "MSG=no Python found. Set DROSOMARK_PYTHON or DROSOMARK_CONDA_ENV, or make a .venv here."
    goto fail
)
set RUN=python
goto found

:use_given
set RUN="%DROSOMARK_PYTHON%"
goto found

:use_conda
if defined CONDA_EXE goto conda_found
where conda >nul 2>nul
if errorlevel 1 (
    set "MSG=DROSOMARK_CONDA_ENV is set but conda is not found. Set CONDA_EXE to the conda program."
    goto fail
)
set "CONDA_EXE=conda"
:conda_found
set RUN=call "%CONDA_EXE%" run --no-capture-output -n "%DROSOMARK_CONDA_ENV%" python
goto found

:use_venv
set RUN="%DIR%\.venv\Scripts\python.exe"
goto found

:use_parent_venv
set RUN="%DIR%\..\.venv\Scripts\python.exe"
goto found

:found
%RUN% -c "import drosomark" >nul 2>nul
if errorlevel 1 (
    set "MSG=drosomark is not installed for this Python. Install it with: pip install drosomark[app]"
    goto fail
)

set "ID="
if not exist "%DIR%\ANNOTATOR.txt" goto ask
rem `for /f` skips blank lines and lines starting with ; (its default end-of-line mark).
for /f "usebackq tokens=* delims=" %%L in ("%DIR%\ANNOTATOR.txt") do (
    if not defined ID set "ID=%%L"
)
:ask
if not defined ID set /p "ID=Annotator id: "
if not defined ID (
    set "MSG=no annotator id given."
    goto fail
)
rem Trim spaces at both ends, as the other launchers do.
for /f "tokens=* delims= " %%A in ("%ID%") do set "ID=%%A"
:trim
if "%ID:~-1%"==" " (
    set "ID=%ID:~0,-1%"
    goto trim
)

%RUN% -m drosomark mark --dir "%DIR%" --annotator "%ID%"
if errorlevel 1 (
    set "MSG=the marking app stopped with an error."
    goto fail
)
endlocal
exit /b 0

:fail
echo error: %MSG% 1>&2
pause
endlocal
exit /b 1

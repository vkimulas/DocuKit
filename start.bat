@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "STEP=Open project directory"
pushd "%~dp0" || goto :fail_nodir
if not exist "server.py" goto :bad_project
if not exist "requirements.txt" goto :bad_project
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
echo [1/4] Checking Python 3.10+ (64-bit)...
set "STEP=Check existing virtual environment"
if not exist ".venv\Scripts\python.exe" goto :repair
".venv\Scripts\python.exe" -c "import sys,struct; sys.exit(0 if sys.version_info >= (3,10) and struct.calcsize('P') == 8 and sys.prefix != sys.base_prefix else 1)" >nul 2>&1
if errorlevel 1 goto :repair
goto :ready

:repair
if not exist ".venv" goto :find_python
set "STEP=Back up invalid virtual environment"
set "BACKUP=.venv-backup-%RANDOM%-%RANDOM%"
echo Existing environment is missing or invalid. Renaming it to %BACKUP%.
ren ".venv" "%BACKUP%"
if errorlevel 1 goto :fail

:find_python
set "STEP=Find a compatible Python interpreter"
set "PY_EXE="
set "PY_ARG="
rem Optional explicit interpreter path (no surrounding quotes in the variable).
if defined SPECGUARD_PYTHON call :candidate "%SPECGUARD_PYTHON%"
if defined PY_EXE goto :create
rem Try registered Python versions before PATH aliases.
where.exe py.exe >nul 2>&1
if errorlevel 1 goto :paths
for %%V in (3.11 3.12 3.10 3.13 3.14) do call :candidate py.exe -%%V
if defined PY_EXE goto :create
call :candidate py.exe -3
if defined PY_EXE goto :create

:paths
rem Python.org installer and newer Python install manager locations.
for %%V in (311 312 310 313 314) do call :candidate "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
for %%V in (3.11 3.12 3.10 3.13 3.14) do call :candidate "%LOCALAPPDATA%\Python\pythoncore-%%V-64\python.exe"
for %%V in (311 312 310 313 314) do call :candidate "%ProgramFiles%\Python%%V\python.exe"
for %%V in (311 312 310 313 314) do call :candidate "C:\Python%%V\python.exe"
if defined PY_EXE goto :create
for /f "delims=" %%P in ('where.exe python.exe 2^>nul') do call :candidate "%%P"
for /f "delims=" %%P in ('where.exe python3.exe 2^>nul') do call :candidate "%%P"
if defined PY_EXE goto :create
echo No working 64-bit Python 3.10+ was found.
echo Install Python 3.11 or set SPECGUARD_PYTHON to the full path of python.exe.
echo To inspect installed versions, run: py -0p
where.exe python.exe 2>nul
goto :fail

:create
set "STEP=Create virtual environment"
echo Using: "%PY_EXE%" %PY_ARG%
"%PY_EXE%" %PY_ARG% -m venv ".venv"
if errorlevel 1 goto :fail
if not exist ".venv\Scripts\python.exe" goto :fail

:ready
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
set "STEP=Check environment interpreter"
"%VENV_PY%" --version
if errorlevel 1 goto :fail
set "STEP=Create configuration if missing"
if exist ".env" goto :deps
copy ".env.example" ".env" >nul
if errorlevel 1 goto :fail

:deps
echo [2/4] Checking pip and dependencies...
set "STEP=Check pip"
"%VENV_PY%" -m pip --version >nul 2>&1
if not errorlevel 1 goto :imports
"%VENV_PY%" -m ensurepip --upgrade
if errorlevel 1 goto :fail

:imports
set "STEP=Check dependencies"
"%VENV_PY%" -c "import fastapi,uvicorn,httpx,pydantic,pypdf,docx,dotenv,numpy,reportlab,multipart,openai,streamlit,pytest" >nul 2>&1
if not errorlevel 1 goto :server_check
set "STEP=Install dependencies"
"%VENV_PY%" -m pip install -r "requirements.txt"
if errorlevel 1 goto :fail
set "STEP=Verify installed dependencies"
"%VENV_PY%" -c "import fastapi,uvicorn,httpx,pydantic,pypdf,docx,dotenv,numpy,reportlab,multipart,openai,streamlit,pytest"
if errorlevel 1 goto :fail

:server_check
echo [3/4] Checking server import...
set "STEP=Import server"
"%VENV_PY%" -c "import server"
if errorlevel 1 goto :fail

echo [4/4] Starting DocuKit...
echo Open http://127.0.0.1:8000 in your browser.
set "STEP=Run web server (check traceback or port 8000)"
"%VENV_PY%" -m uvicorn server:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto :fail
popd
exit /b 0

:bad_project
set "STEP=Locate server.py and requirements.txt"
echo Extract the complete ZIP before running start.bat.
goto :fail

:candidate
if defined PY_EXE exit /b 0
if "%~1"=="" exit /b 0
if /i "%~1"=="py.exe" goto :candidate_check
if /i "%~1"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" exit /b 0
if /i "%~1"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python3.exe" exit /b 0
if not exist "%~1" exit /b 0
:candidate_check
"%~1" %2 -c "import sys,struct,venv,ensurepip; sys.exit(0 if sys.version_info >= (3,10) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 exit /b 0
set "PY_EXE=%~1"
set "PY_ARG=%2"
exit /b 0

:fail
echo.
echo Startup failed at: %STEP%
echo Review the error above. Existing .env and project data are not deleted.
popd
pause
exit /b 1

:fail_nodir
echo Cannot open the project directory. Extract the ZIP to a local folder.
pause
exit /b 1

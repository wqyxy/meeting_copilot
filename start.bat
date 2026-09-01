@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [Meeting Copilot] Python environment is missing.
  where uv >nul 2>nul || (
    echo Please install uv from https://docs.astral.sh/uv/ and run start.bat again.
    pause
    exit /b 1
  )
  uv --cache-dir .uv-cache venv .venv --python 3.11 || goto :error
  uv --cache-dir .uv-cache pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :error
)

if not exist "meetings" mkdir "meetings"
if not exist ".env" copy /y ".env.example" ".env" >nul

".venv\Scripts\python.exe" main.py
exit /b %errorlevel%

:error
echo.
echo [Meeting Copilot] Setup failed. See the error above.
pause
exit /b 1

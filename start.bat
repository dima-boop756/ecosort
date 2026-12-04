@echo off
setlocal
pushd "%~dp0" || exit /b 1
set PYTHONUTF8=1
if not defined ECOSORT_PORT set ECOSORT_PORT=8000
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
if not exist ".venv\.ecosort-ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
  type nul > ".venv\.ecosort-ready"
)
if not exist "frontend\dist\index.html" (
  pushd frontend
  call npm ci
  if errorlevel 1 (popd & goto failed)
  call npm run build
  if errorlevel 1 (popd & goto failed)
  popd
)
echo EcoSort at http://127.0.0.1:%ECOSORT_PORT%/
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port %ECOSORT_PORT%
set "ECOSORT_EXIT=%errorlevel%"
popd
exit /b %ECOSORT_EXIT%

:failed
popd
exit /b 1

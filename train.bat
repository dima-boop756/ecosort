@echo off
setlocal
pushd "%~dp0" || exit /b 1
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
if not exist ".venv\.ecosort-ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
  type nul > ".venv\.ecosort-ready"
)
if "%~1"=="" (
  ".venv\Scripts\python.exe" -m ml.download || goto failed
) else (
  ".venv\Scripts\python.exe" -m ml.download --zip "%~1" || goto failed
)
set "RESULTS=results"
set "MODEL_DIR=models"
if exist "results\selection.json" (
  for /f %%T in ('.venv\Scripts\python.exe -c "import time; print(time.time_ns())"') do (
    set "RESULTS=reproductions\%%T\results"
    set "MODEL_DIR=reproductions\%%T\models"
  )
)
".venv\Scripts\python.exe" -m ml.prepare --results "%RESULTS%" || goto failed
".venv\Scripts\python.exe" -m ml.report --results "%RESULTS%" || goto failed
".venv\Scripts\python.exe" -m ml.train --results "%RESULTS%" --models "%MODEL_DIR%" select || goto failed
".venv\Scripts\python.exe" -m ml.train --results "%RESULTS%" --models "%MODEL_DIR%" evaluate || goto failed
".venv\Scripts\python.exe" -m ml.robustness --results "%RESULTS%" --models "%MODEL_DIR%" || goto failed
echo Research results: %RESULTS%
echo Model: %MODEL_DIR%\ecosort.joblib
popd
exit /b 0

:failed
popd
exit /b 1

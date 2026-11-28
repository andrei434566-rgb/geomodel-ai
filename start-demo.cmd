@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Create the Python environment using the setup commands in README.md.
    pause
    popd
    exit /b 1
)
".venv\Scripts\python.exe" geomodel.py demo
if errorlevel 1 (
    pause
    popd
    exit /b 1
)
start "" "output\demo\preview.html"
popd

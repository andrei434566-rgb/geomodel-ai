@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "GEOMODEL_CPU=training\.venv-cpu\Scripts\python.exe"

if exist "%GEOMODEL_CPU%" (
    "%GEOMODEL_CPU%" -u -X utf8 -c "import site; site.addsitedir(r'.venv\Lib\site-packages'); from app import main; main()" %*
) else (
    ".venv\Scripts\python.exe" -u -X utf8 app.py %*
)
if errorlevel 1 pause
popd

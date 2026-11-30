@echo off
title SchoolSaathi
cd /d "%~dp0"
echo.
echo [1/3] Checking Python...
python --version >nul 2>&1
if errorlevel 1 goto nopython
python -c "import sys; sys.exit(0 if sys.version_info[:2]>=(3,11) else 1)"
if errorlevel 1 goto oldpython
if exist .venv goto haveenv
echo Creating a private Python environment, please wait...
python -m venv .venv
:haveenv
call .venv\Scripts\activate.bat
echo.
echo [2/3] Installing libraries. The first time takes 2 to 5 minutes and shows many lines.
pip install -r requirements.txt
if errorlevel 1 goto installfail
pip install shap
if errorlevel 1 echo SHAP could not be installed. The site still works without it.
echo.
echo [3/3] Starting SchoolSaathi. The first start trains the models and takes about a minute.
echo When you see the words "Uvicorn running", open http://127.0.0.1:8000 in Chrome or Edge.
echo Keep this window open while you use the site.
echo.
uvicorn server.main:app --host 127.0.0.1 --port 8000
echo.
echo The server stopped. Scroll up to read any error message.
pause
exit /b 0
:nopython
echo.
echo Python was not found. Install Python 3.11 or newer from python.org.
echo On the first installer screen, tick "Add python.exe to PATH", then run this file again.
pause
exit /b 1
:oldpython
echo.
echo Your Python is older than 3.11. Install Python 3.11 or newer from python.org and run this file again.
pause
exit /b 1
:installfail
echo.
echo Installing the libraries failed. Check your internet connection and run this file again.
pause
exit /b 1

@echo off
rem Double-click for the demo page with the Cl, Cd and Cm table. Needs XFOIL. Keep this window open.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First use: making a private Python environment in the folder .venv and installing the packages.
  echo This needs internet and can take 15 minutes. It happens only once.
  echo It can stand still for several minutes near the end. Please leave this window open.
  python -m venv .venv || goto nopython
)
if not exist ".venv\installed.txt" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
  echo done> ".venv\installed.txt"
)
cd src
"..\.venv\Scripts\python.exe" airfoil_table.py %*
pause
exit /b
:nopython
echo Python was not found. Install Python 3.10 or newer from python.org and tick "Add python.exe to PATH".
pause
exit /b 1
:failed
echo The packages could not be installed. Check the internet connection and the message above.
pause
exit /b 1

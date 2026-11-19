@echo off
rem Starts the AI Text Analyzer (API + built web app) on http://127.0.0.1:5000
setlocal
cd /d "%~dp0backend"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. Follow the "Run it" steps in README.md first.
  exit /b 1
)
if not exist "..\frontend\dist\index.html" (
  echo The web app is not built yet. Run "npm install" then "npm run build" in the frontend folder.
)
start "" http://127.0.0.1:5000
".venv\Scripts\python.exe" run.py

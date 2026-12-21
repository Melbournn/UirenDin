@echo off
rem Start the UirenDin bot on this computer: Docker, the book database (Qdrant), then the bot.
cd /d "%~dp0"
set PYTHONUTF8=1

docker info >nul 2>&1
if errorlevel 1 (
    echo Starting Docker Desktop...
    start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
)
set tries=0
:wait_docker
docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
set /a tries+=1
if %tries% geq 60 (
    echo Docker did not start in 3 minutes. Open Docker Desktop and run this file again.
    pause
    exit /b 1
)
ping -n 4 127.0.0.1 >nul
goto wait_docker
:docker_ready

docker start uirendin-qdrant >nul
if errorlevel 1 (
    echo The book database uirendin-qdrant could not be started.
    pause
    exit /b 1
)
set tries=0
:wait_qdrant
curl.exe -sf http://localhost:6333/readyz >nul 2>&1
if not errorlevel 1 goto qdrant_ready
set /a tries+=1
if %tries% geq 30 (
    echo The book database did not answer in 1 minute.
    pause
    exit /b 1
)
ping -n 3 127.0.0.1 >nul
goto wait_qdrant
:qdrant_ready

echo The bot is running. Close this window or press Ctrl+C to stop it.
".venv\Scripts\python.exe" bot.py
echo The bot has stopped.
pause

@echo off
rem SICAS control panel launcher: starts Docker Desktop and Ollama if they are not running, then opens the panel.
cd /d "%~dp0"
title SICAS control panel

where python >nul 2>nul || (echo Python was not found on PATH. Install Python 3.10+ and try again. & pause & exit /b 1)

rem --- Docker Desktop (needed for the isolated sandbox) ---
docker info >nul 2>nul
if errorlevel 1 (
  echo Starting Docker Desktop, this can take a minute...
  if exist "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe" (
    start "" "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe"
  ) else if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" (
    start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
  ) else (
    echo Docker Desktop not found. Offline demo still works; real runs need Docker.
    goto ollama
  )
  for /l %%i in (1,1,30) do (
    docker info >nul 2>nul && goto ollama
    timeout /t 6 /nobreak >nul
  )
  echo Docker did not start in time. Start it by hand, then use "Re-check now" in the panel.
)

:ollama
rem --- Ollama (needed for the local Qwen models) ---
where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama not found on PATH. Local models are unavailable; Gemini or Claude runs still work.
  goto panel
)
ollama list >nul 2>nul
if errorlevel 1 (
  echo Starting Ollama...
  start "" /min ollama serve
  timeout /t 5 /nobreak >nul
)

:panel
echo Opening the control panel at http://127.0.0.1:8765  (close this window to stop it)
python ui\server.py
pause

@echo off
title Comfy NodesAndShards
cd /d "%~dp0"

rem Find a usable Python: system 'python', then the 'py' launcher.
where python >nul 2>&1 && ( set "PY=python" ) || ( where py >nul 2>&1 && set "PY=py" )

if not defined PY (
    echo No Python found on PATH.
    echo Install Python, or run this with ComfyUI's Python, e.g.:
    echo     "C:\path\to\ComfyUI\python_embeded\python.exe" comfy_nodes_and_shards.py
    echo.
    pause
    exit /b 1
)

%PY% comfy_nodes_and_shards.py
echo.
pause

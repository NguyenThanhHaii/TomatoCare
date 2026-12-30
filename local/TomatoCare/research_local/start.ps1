$ErrorActionPreference="Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8="1"
$env:PYTHONDONTWRITEBYTECODE="1"
& ..\tc09_local\venv\Scripts\python.exe -B -m uvicorn research_local.server:app --host 127.0.0.1 --port 8014 --workers 1 --no-access-log --no-proxy-headers

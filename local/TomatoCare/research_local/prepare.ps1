$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = '..\tc09_local\venv\Scripts\python.exe'
$env:PYTHONUTF8='1'
& $py -B research_local/artifacts.py
if($LASTEXITCODE){throw 'Weight verification failed'}
& $py -B research_local/build_lab.py
if($LASTEXITCODE){throw 'Snapshot validation failed'}
if(!(Test-Path frontend/node_modules/vite)){npm.cmd --prefix frontend ci --no-audit --no-fund}
node research_local/build.mjs
if($LASTEXITCODE){throw 'Lab UI build failed'}

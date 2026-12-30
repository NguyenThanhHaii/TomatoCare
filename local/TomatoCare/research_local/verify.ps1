param([int]$ProductPort=8012)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
& ..\tc09_local\venv\Scripts\python.exe -B -m research_local.verify_pixels
if($LASTEXITCODE){throw "Preparation check failed"}
& ..\.appenv\Scripts\python.exe -B research_local/verify.py $ProductPort
if($LASTEXITCODE){throw 'Parity check failed'}
node research_local/ui-test.mjs
if($LASTEXITCODE){throw 'UI test failed'}

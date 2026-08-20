[CmdletBinding()]
param(
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw 'The project environment is missing. Run .\scripts\setup-python.ps1 first.'
}

Write-Host "FAFB Walking Lab: http://127.0.0.1:$Port"
& $python -m uvicorn flybrain.api:app `
    --app-dir (Join-Path $repoRoot 'src') `
    --host 127.0.0.1 `
    --port $Port `
    --no-access-log

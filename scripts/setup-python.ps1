[CmdletBinding()]
param(
    [string]$DataRoot = 'D:\fruit-fly-data',
    [string]$VenvPath = ''
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $VenvPath) { $VenvPath = Join-Path $repoRoot '.venv' }
$flyGymSource = Join-Path $DataRoot 'flygym\source'
$bundledPython = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'

if (Test-Path $bundledPython) {
    $python = $bundledPython
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $python = (Get-Command python).Source
} else {
    throw 'Python 3.14.6 was not found. Install it from python.org and rerun this script.'
}
$pythonVersion = (& $python -c 'import platform; print(platform.python_version())').Trim()
if ($pythonVersion -ne '3.14.6') {
    throw "This lock was verified with Python 3.14.6; found $pythonVersion at $python."
}

if (-not (Test-Path (Join-Path $VenvPath 'Scripts\python.exe'))) {
    & $python -m venv $VenvPath
}
$venvPython = Join-Path $VenvPath 'Scripts\python.exe'
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r (Join-Path $repoRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'The base scientific Python dependencies failed to install.' }
& $venvPython -m pip install --editable $flyGymSource
if ($LASTEXITCODE -ne 0) { throw 'FlyGym failed to install.' }

Write-Host "Python environment ready: $VenvPath"
Write-Host "Run smoke checks with: $venvPython scripts\run_smoke.py"
Write-Host "For faster Brian2 execution, run from the Visual Studio Developer Command Prompt and select Brian2 C++ standalone mode."

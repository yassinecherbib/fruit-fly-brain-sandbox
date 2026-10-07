[CmdletBinding()]
param(
    [string]$DataRoot = 'D:\fruit-fly-data',
    [string]$VenvPath = '',
    [string]$WheelCache = '',
    [switch]$NoRepair
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $VenvPath) { $VenvPath = Join-Path $repoRoot '.venv' }
$flyGymSource = Join-Path $DataRoot 'flygym\source'
$requiredVersion = '3.14.6'

function Get-PythonVersion([string]$Candidate) {
    if (-not $Candidate -or -not (Test-Path -LiteralPath $Candidate)) { return '' }
    try { return (& $Candidate -c 'import platform; print(platform.python_version())' 2>$null).Trim() }
    catch { return '' }
}

function Find-RequiredPython {
    $candidates = @()
    if ($env:FLYBRAIN_PYTHON314) { $candidates += $env:FLYBRAIN_PYTHON314 }
    $candidates += (Join-Path $repoRoot '.python-3.14.6\python.exe')
    $candidates += (Join-Path ([Environment]::GetFolderPath('UserProfile')) '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe')
    $candidates += (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Python\pythoncore-3.14-64\python.exe')
    $command = Get-Command python -ErrorAction SilentlyContinue
    if ($command) { $candidates += $command.Source }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if ((Get-PythonVersion $candidate) -eq $requiredVersion) { return $candidate }
    }
    return ''
}

function Test-Venv([string]$PythonExe, [string]$ExpectedBasePython) {
    if (-not (Test-Path -LiteralPath $PythonExe)) { return $false }
    $configPath = Join-Path (Split-Path -Parent (Split-Path -Parent $PythonExe)) 'pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $configPath)) { return $false }
    $expectedHome = [IO.Path]::GetFullPath((Split-Path -Parent $ExpectedBasePython)).TrimEnd('\')
    $configuredHome = ''
    foreach ($line in (Get-Content -LiteralPath $configPath)) {
        if ($line -match '^home\s*=\s*(.+)$') { $configuredHome = $Matches[1].Trim(); break }
    }
    if (-not $configuredHome) { return $false }
    try { $configuredHome = [IO.Path]::GetFullPath($configuredHome).TrimEnd('\') }
    catch { return $false }
    if (-not $configuredHome.Equals($expectedHome, [StringComparison]::OrdinalIgnoreCase)) { return $false }
    try { return ((& $PythonExe -c 'import platform; print(platform.python_version())' 2>$null).Trim() -eq $requiredVersion) }
    catch { return $false }
}

$python = Find-RequiredPython
if (-not $python) {
    throw 'Python 3.14.6 was not found. Install it from python.org or set FLYBRAIN_PYTHON314 to its python.exe path.'
}

function Find-PythonDevelopmentRoot([string]$RuntimePython) {
    $candidates = @()
    if ($env:FLYBRAIN_PYTHON314_DEV_ROOT) { $candidates += $env:FLYBRAIN_PYTHON314_DEV_ROOT }
    $candidates += (Split-Path -Parent $RuntimePython)
    $candidates += (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Python\pythoncore-3.14-64')
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (
            $candidate -and
            (Test-Path -LiteralPath (Join-Path $candidate 'Include\Python.h')) -and
            (Test-Path -LiteralPath (Join-Path $candidate 'libs\python314.lib'))
        ) { return [IO.Path]::GetFullPath($candidate) }
    }
    return ''
}

$developmentRoot = Find-PythonDevelopmentRoot $python
if (-not $developmentRoot) {
    throw 'Python 3.14.6 development headers and python314.lib are required. Install the python.org development files or set FLYBRAIN_PYTHON314_DEV_ROOT.'
}

$venvPython = Join-Path $VenvPath 'Scripts\python.exe'
if (-not (Test-Venv $venvPython $python)) {
    if ((Test-Path -LiteralPath $VenvPath) -and $NoRepair) {
        throw "The existing environment is unusable: $VenvPath. Rerun without -NoRepair to rebuild it."
    }
    if (Test-Path -LiteralPath $VenvPath) {
        $resolvedRoot = [IO.Path]::GetFullPath($repoRoot).TrimEnd('\')
        $resolvedVenv = [IO.Path]::GetFullPath($VenvPath).TrimEnd('\')
        if (-not $resolvedVenv.StartsWith($resolvedRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove an environment outside the repository: $resolvedVenv"
        }
        Remove-Item -LiteralPath $resolvedVenv -Recurse -Force
    }
    & $python -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) {
        # The verified embeddable distribution intentionally omits ensurepip;
        # virtualenv is pre-seeded into that portable interpreter instead.
        & $python -m virtualenv $VenvPath
        if ($LASTEXITCODE -ne 0) { throw 'Python failed to create the base virtual environment.' }
    }
}

# The official embeddable runtime does not contain development files and
# virtualenv does not redirect sysconfig to them. Copy the verified matching
# headers/import library into the environment used by Brian2 Cython.
$venvInclude = Join-Path $VenvPath 'Include'
$venvLibs = Join-Path $VenvPath 'libs'
New-Item -ItemType Directory -Force -Path $venvInclude, $venvLibs | Out-Null
Copy-Item -Path (Join-Path $developmentRoot 'Include\*') -Destination $venvInclude -Recurse -Force
Copy-Item -Path (Join-Path $developmentRoot 'libs\*') -Destination $venvLibs -Recurse -Force
if (-not (Test-Path -LiteralPath (Join-Path $venvInclude 'Python.h'))) { throw 'Python.h copy verification failed.' }
if (-not (Test-Path -LiteralPath (Join-Path $venvLibs 'python314.lib'))) { throw 'python314.lib copy verification failed.' }

$pipSourceArgs = @()
if ($WheelCache) {
    $resolvedWheelCache = [IO.Path]::GetFullPath($WheelCache)
    if (-not (Test-Path -LiteralPath $resolvedWheelCache)) { throw "Wheel cache does not exist: $resolvedWheelCache" }
    $pipSourceArgs = @('--no-index', '--find-links', $resolvedWheelCache)
} else {
    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
}
& $venvPython -m pip install @pipSourceArgs -r (Join-Path $repoRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'The base scientific Python dependencies failed to install.' }
if (-not (Test-Path -LiteralPath $flyGymSource)) { throw "Pinned FlyGym source is missing: $flyGymSource. Run scripts\bootstrap.ps1 first." }
& $venvPython -m pip install @pipSourceArgs --no-build-isolation --editable $flyGymSource
if ($LASTEXITCODE -ne 0) { throw 'FlyGym failed to install.' }
& $venvPython -m pip install @pipSourceArgs --no-build-isolation --no-deps --editable $repoRoot
if ($LASTEXITCODE -ne 0) { throw 'The FAFB application package failed to install.' }
& $venvPython (Join-Path $repoRoot 'scripts\verify_setup.py')
if ($LASTEXITCODE -ne 0) { throw 'Dataset hash and schema verification failed.' }
& $venvPython (Join-Path $repoRoot 'scripts\write_environment_manifest.py') --environment base
if ($LASTEXITCODE -ne 0) { throw 'Environment verification manifest generation failed.' }

Write-Host "Python environment ready: $VenvPath"
Write-Host "Run smoke checks with: $venvPython scripts\run_smoke.py"

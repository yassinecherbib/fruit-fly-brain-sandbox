[CmdletBinding()]
param([switch]$NoRepair)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root '.venv-genn'
$pythonExe = Join-Path $venv 'Scripts\python.exe'
$requiredPrefix = '3.12.'

function Invoke-Native([string]$FilePath, [string[]]$ArgumentList) {
    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) { throw "$FilePath failed with exit code $LASTEXITCODE" }
}

function Get-PythonVersion([string]$Candidate) {
    if (-not $Candidate -or -not (Test-Path -LiteralPath $Candidate)) { return '' }
    try { return (& $Candidate -c 'import platform; print(platform.python_version())' 2>$null).Trim() }
    catch { return '' }
}

function Find-Python312 {
    $candidates = @()
    if ($env:FLYBRAIN_PYTHON312) { $candidates += $env:FLYBRAIN_PYTHON312 }
    $candidates += (Join-Path ([Environment]::GetFolderPath('UserProfile')) '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe')
    $candidates += (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Python\pythoncore-3.12-64\python.exe')
    try { $candidates += (& py -3.12 -c 'import sys; print(sys.executable)' 2>$null).Trim() } catch {}
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if ((Get-PythonVersion $candidate).StartsWith($requiredPrefix)) { return $candidate }
    }
    return ''
}

function Test-GennVenv([string]$ExpectedBasePython) {
    if (-not (Test-Path -LiteralPath $pythonExe)) { return $false }
    $configPath = Join-Path $venv 'pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $configPath)) { return $false }
    $configuredHome = ''
    foreach ($line in (Get-Content -LiteralPath $configPath)) {
        if ($line -match '^home\s*=\s*(.+)$') { $configuredHome = $Matches[1].Trim(); break }
    }
    if (-not $configuredHome) { return $false }
    $expectedHome = [IO.Path]::GetFullPath((Split-Path -Parent $ExpectedBasePython)).TrimEnd('\')
    try { $configuredHome = [IO.Path]::GetFullPath($configuredHome).TrimEnd('\') } catch { return $false }
    return (
        $configuredHome.Equals($expectedHome, [StringComparison]::OrdinalIgnoreCase) -and
        (Get-PythonVersion $pythonExe).StartsWith($requiredPrefix)
    )
}

function Test-GennPackages {
    try {
        & $pythonExe -c "import importlib.metadata as m; assert m.version('pygenn') == '5.4.0'; assert m.version('brian2') == '2.10.1'" 2>$null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

$python312 = Find-Python312
if (-not $python312) { throw 'Python 3.12 could not be located. Set FLYBRAIN_PYTHON312 to a supported python.exe.' }
if (-not (Test-GennVenv $python312)) {
    if ((Test-Path -LiteralPath $venv) -and $NoRepair) { throw "The existing PyGeNN environment is unusable: $venv" }
    if (Test-Path -LiteralPath $venv) {
        $resolvedRoot = [IO.Path]::GetFullPath($root).TrimEnd('\')
        $resolvedVenv = [IO.Path]::GetFullPath($venv).TrimEnd('\')
        if (-not $resolvedVenv.StartsWith($resolvedRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove an environment outside the repository: $resolvedVenv"
        }
        Remove-Item -LiteralPath $resolvedVenv -Recurse -Force
    }
    Invoke-Native $python312 @('-m', 'venv', $venv)
}

$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path -LiteralPath $vswhere) {
    $vsRoot = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
    if ($vsRoot) {
        $msbuildDir = Join-Path $vsRoot 'MSBuild\Current\Bin'
        if (Test-Path -LiteralPath (Join-Path $msbuildDir 'MSBuild.exe')) { $env:Path = "$msbuildDir;$env:Path" }
    }
}

if (-not (Test-GennPackages)) {
    Invoke-Native $pythonExe @('-m', 'pip', 'install', '--upgrade', 'pip')
    Invoke-Native $pythonExe @('-m', 'pip', 'install', 'https://github.com/genn-team/genn/archive/refs/tags/5.4.0.zip', 'brian2==2.10.1', 'numpy==2.5.2', 'pandas==2.3.3', 'pyarrow==22.0.0', 'pytest==9.1.1', 'psutil==7.2.2')
}
Invoke-Native $pythonExe @((Join-Path $root 'scripts\run_genn_smoke.py'))
Invoke-Native $pythonExe @((Join-Path $root 'scripts\write_environment_manifest.py'), '--environment', 'genn')
Write-Host "PyGeNN environment ready: $pythonExe"

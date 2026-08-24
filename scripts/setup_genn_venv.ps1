$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv-genn"
$pythonExe = Join-Path $venv "Scripts\python.exe"
function Invoke-Native([string]$FilePath, [string[]]$ArgumentList) {
    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) { throw "$FilePath failed with exit code $LASTEXITCODE" }
}
try { $python312 = (& py -3.12 -c "import sys; print(sys.executable)").Trim() } catch { $python312 = "" }
if (-not $python312 -or -not (Test-Path -LiteralPath $python312)) {
    try { Invoke-Native "py" @("install", "3.12") }
    catch { Invoke-Native "winget" @("install", "--exact", "--id", "Python.Python.3.12", "--scope", "user", "--accept-package-agreements", "--accept-source-agreements") }
    $python312 = (& py -3.12 -c "import sys; print(sys.executable)").Trim()
}
if (-not $python312 -or -not (Test-Path -LiteralPath $python312)) { throw "Python 3.12 could not be located after installation." }
$parent = Split-Path -Parent $venv
if (-not (Test-Path -LiteralPath $parent)) { throw "Expected project parent does not exist: $parent" }
if (-not (Test-Path -LiteralPath $pythonExe)) { Invoke-Native $python312 @("-m", "venv", $venv) }
$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path -LiteralPath $vswhere) {
    $vsRoot = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
    if ($vsRoot) {
        $msbuildDir = Join-Path $vsRoot "MSBuild\Current\Bin"
        if (Test-Path -LiteralPath (Join-Path $msbuildDir "MSBuild.exe")) { $env:Path = "$msbuildDir;$env:Path" }
    }
}
Invoke-Native $pythonExe @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Native $pythonExe @("-m", "pip", "install", "https://github.com/genn-team/genn/archive/refs/tags/5.4.0.zip", "brian2>=2.10,<2.11", "numpy", "pandas", "pyarrow", "pytest")
Write-Host "PyGeNN environment ready: $pythonExe"

[CmdletBinding()]
param(
    [string]$DataRoot = 'D:\fruit-fly-data',
    [string[]]$CodexProducts = @('consolidated_cell_types', 'connections_princeton'),
    [switch]$SkipCodex
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$modelRoot = Join-Path $DataRoot 'flywire\FAFB_v783\model-ready'
$annotationRoot = Join-Path $DataRoot 'flywire\FAFB_v783\codex-annotations'
$manifestRoot = Join-Path $DataRoot 'flywire\FAFB_v783\manifests'
$flyGymRoot = Join-Path $DataRoot 'flygym'
$runsRoot = Join-Path $DataRoot 'runs'
$vendorRoot = Join-Path $repoRoot 'vendor'

foreach ($path in @($modelRoot, $annotationRoot, $manifestRoot, $flyGymRoot, $runsRoot, $vendorRoot)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

function Get-FileAndRecord([string]$Url, [string]$Destination, [string]$Id, [string]$Role) {
    if (-not (Test-Path $Destination)) {
        Write-Host "Downloading $Id"
        Invoke-WebRequest -Uri $Url -OutFile $Destination
    } else {
        Write-Host "Keeping existing $Id"
    }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Destination).Hash.ToLowerInvariant()
    [pscustomobject]@{ id=$Id; role=$Role; url=$Url; path=$Destination; bytes=(Get-Item $Destination).Length; sha256=$hash; retrieved_utc=(Get-Date).ToUniversalTime().ToString('o') }
}

$records = @()
$records += Get-FileAndRecord `
    'https://raw.githubusercontent.com/eonsystemspbc/fly-brain/main/data/2025_Completeness_783.csv' `
    (Join-Path $modelRoot 'Completeness_783.csv') 'completeness_783' 'model-neuron-metadata'
$records += Get-FileAndRecord `
    'https://raw.githubusercontent.com/eonsystemspbc/fly-brain/main/data/2025_Connectivity_783.parquet' `
    (Join-Path $modelRoot 'Connectivity_783.parquet') 'connectivity_783' 'model-weighted-connectivity'

function Get-PinnedClone([string]$Url, [string]$Destination, [string]$Commit) {
    if (-not (Test-Path (Join-Path $Destination '.git'))) {
        git clone --no-checkout $Url $Destination
        if ($LASTEXITCODE -ne 0) { throw "Could not clone $Url" }
        git -C $Destination fetch --depth 1 origin $Commit
        git -C $Destination checkout --detach $Commit
    } else {
        Write-Host "Keeping existing clone $Destination"
    }
    $actual = (git -C $Destination rev-parse HEAD).Trim()
    if ($actual -ne $Commit) {
        throw "Pinned source mismatch at $Destination. Expected $Commit, found $actual."
    }
}

$flyGymCommit = '38c8ec61034cd59bc5ba0de20688d4a3c0000d60'
$brainModelCommit = '91bdd1e7dcf193f3e7ca5a8933497fcef63b7960'
Get-PinnedClone 'https://github.com/NeLy-EPFL/flygym.git' (Join-Path $flyGymRoot 'source') $flyGymCommit
Get-PinnedClone 'https://github.com/philshiu/Drosophila_brain_model.git' (Join-Path $vendorRoot 'Drosophila_brain_model') $brainModelCommit

$sourceRecord = [pscustomobject]@{
    flygym_commit = (git -C (Join-Path $flyGymRoot 'source') rev-parse HEAD).Trim()
    brain_model_commit = (git -C (Join-Path $vendorRoot 'Drosophila_brain_model') rev-parse HEAD).Trim()
    retrieved_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$sourceRecord | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $manifestRoot 'source_versions.json')

if (-not $SkipCodex) {
    foreach ($product in $CodexProducts) {
        $url = "https://codex.flywire.ai/api/download_resource?data_product=$product&dataset=fafb"
        $destination = Join-Path $annotationRoot "$product.csv.gz"
        try {
            $records += Get-FileAndRecord $url $destination $product 'codex-annotation'
        } catch {
            Write-Warning "Codex product '$product' was not downloaded. Sign in to Codex if the static portal requires authentication, then rerun with -CodexProducts $product."
        }
    }
    $records += Get-FileAndRecord `
        'https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv' `
        (Join-Path $annotationRoot 'Supplemental_file1_neuron_annotations.tsv') `
        'fafb783_neuron_annotations' 'official-neuron-side-and-class-annotations'
}

$records | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $manifestRoot 'retrieved_artifacts.json')
Write-Host "Bootstrap complete. Run: python scripts\verify_setup.py; python scripts\run_smoke.py"

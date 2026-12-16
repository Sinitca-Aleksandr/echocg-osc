<#
.SYNOPSIS
The full pipeline of one model: index -> stage 1 (autoencoder) -> stage 2 (latent projection) -> stage 3 (joint).

.DESCRIPTION
Runs the four echocg commands of the plan in order and stops at the first failure. Every
command reads configs/base.yaml plus the same --set overrides, so the stages share the
persistent clip cache (cache_dir), the sampling parameters and the seeds; finished runs are
skipped by echocg itself (a finished run of another configuration is an error, never a skip).

- echocg index        : DICOM index of the local mirror (skip with -SkipIndex)
- echocg train        : stage 1, the autoencoder               -> runs/<Name>
- echocg train-embed  : stage 2, the projection on the frozen backbone -> runs/<Name>-latent
- echocg train-embed  : stage 3, the whole encoder under OneCycleLR   -> runs/<Name>-joint
- export-embeddings   : L2 embeddings of the joint run (val split; the notebook calls it
                        again for the CAMEO test split)

.EXAMPLE
.\scripts\run_pipeline.ps1 -Name full-d4
.\scripts\run_pipeline.ps1 -Name full-d4-mv -Backbone mobilevit_s -CacheDir D:/persistent-cache
.\scripts\run_pipeline.ps1 -Name smoke -SkipIndex -Smoke    # tiny 2-epoch check of the chain
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Name,
    [string]$Config = 'configs/base.yaml',
    [string]$Device = 'cuda',
    [string]$Backbone,
    [ValidateSet('D1', 'D2', 'D3')] [string]$Decoder,
    [string]$CacheDir,
    [string[]]$ExtraSets,     # extra --set overrides, e.g. -ExtraSets max_val_clips=64,final_full_eval=true
    [switch]$SkipIndex,
    [switch]$Smoke
)

$ErrorActionPreference = 'Continue'  # native commands may write warnings (e.g. corrupt DICOM
# files during the index scan); on PowerShell 5.1 'Stop' would turn every stderr line into a
# terminating NativeCommandError. Failures are caught through $LASTEXITCODE below instead.
$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
    if (-not (Test-Path -LiteralPath '.venv')) { throw 'Run "uv sync --python 3.11" first (see README.md).' }

    # NOTE: PowerShell variables are case-insensitive: never name this $sets with a param $Sets
    $overrides = @()
    if ($Backbone) { $overrides += "backbone=$Backbone" }
    if ($Decoder) { $overrides += "decoder=$Decoder" }
    if ($CacheDir) { $overrides += "cache_dir=$CacheDir" }
    if ($ExtraSets) { $overrides += $ExtraSets }
    if ($Smoke) {
        # a fast end-to-end check of the whole chain (not comparable to a real run)
        $overrides += @(
            'max_epochs=2', 'warmup_epochs=0',
            'lr_steps=1', 'patience=1', 'max_step_epochs=2',
            'embed.joint_epochs=1', 'embed.classes_per_batch=2', 'embed.samples_per_class=2'
        )
    }
    $setArgs = @()
    foreach ($s in $overrides) { $setArgs += @('--set', $s) }

    if (-not $SkipIndex) {
        Write-Host '[index]'
        uv run echocg index
        if ($LASTEXITCODE -ne 0) { throw 'index failed' }
    }

    Write-Host "[stage 1] $Name"
    uv run echocg train --config $Config --name $Name --device $Device @setArgs
    if ($LASTEXITCODE -ne 0) { throw "stage 1 failed: $Name" }

    Write-Host "[stage 2] $Name-latent"
    uv run echocg train-embed --run $Name --stage latent --config $Config --device $Device @setArgs
    if ($LASTEXITCODE -ne 0) { throw "stage 2 failed: $Name-latent" }

    Write-Host "[stage 3] $Name-joint"
    uv run echocg train-embed --run $Name --stage joint --config $Config --device $Device @setArgs
    if ($LASTEXITCODE -ne 0) { throw "stage 3 failed: $Name-joint" }

    Write-Host "[export] runs/$Name-joint (val)"
    uv run echocg export-embeddings "runs/$Name-joint" val --processes 8 --config $Config @setArgs
    if ($LASTEXITCODE -ne 0) { throw 'export failed' }

    Write-Host ''
    Write-Host 'Done. Next: the few-shot / open-set notebook (notebooks/vae_l2_fewshot_openset.ipynb).'
    Write-Host 'It exports the L2 embeddings of this run for the MIMIC val and CAMEO test splits'
    Write-Host '(runs/<name>-joint/embeddings with manifest.json) and reads the baseline runs from:'
    Write-Host "  RUNS = {`"l2`": `"runs/$Name-joint`", `"ae`": `"runs/$Name`", `"baseline`": `"runs/<full-d3-...>`"}"
} finally { Pop-Location }

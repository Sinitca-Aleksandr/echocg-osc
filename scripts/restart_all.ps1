<#
.SYNOPSIS
Overnight restart of the whole training plan: all four encoders, all three stages, one command.

.DESCRIPTION
Archives the finished stage-1/2/3 run directories of the four backbone pipelines (the
notebooks address them by name, so the NEW runs reuse the old names), then trains each
pipeline front to back: stage 1 (autoencoder) -> stage 2 (latent) -> stage 3 (joint).

Restart settings (on top of configs/base.yaml):

- stage 1 and stage 2 (latent) run their LR chain from lr=0.001, as the first full runs did
  (base.yaml still carries 1e-4); stage 3 (joint) is driven by its OneCycleLR peak instead.
- RandCoarseDropoutd on the encoder input is ON by default (stage-1 code; no flag). The
  train.log of every stage-1 run confirms it ("train augmentation: ... RandCoarseDropoutd").
- ArcFace in the moderate mode, stages 2-3: embed.arcface_margin=0.3,
  embed.arcface_scale=32, embed.arcface_weight=0.5 (loss = triplet + 0.5 * ArcFace).
- embed.exclude_classes=[subcostal,suprasternal] (stages 2-3): the merged-label MIMIC
  classes do not get triplet prototypes -- a subcostal/suprasternal clip mixes several
  true views, so batch-hard mining over them is incorrect. Stage 1 keeps them (masked
  reconstruction does not depend on the view label).
- Stage 3 (joint): embed.max_lr=0.00001 (fixed OneCycleLR peak).
- patience=10 (LR-chain convergence steps, stages 1-2; stage 3 runs a fixed-length
  OneCycleLR and ignores it).
- max_val_clips=512: per-epoch validation over a seeded 512-clip subset of the val split
  (2 048 windows) instead of all 5 696 clips (22 784 windows) -- the full-split validation
  cost more than the training epoch itself. The subset is fixed by the seed, so every epoch
  validates on the same 512 clips; final_eval-style full-split passes are unaffected.
- cache_num=16384 (the stage-1 RAM pool). NOTE: the pool holds whole clips, about 4 MB each,
  so plan ~64 GB of RAM for it; with less, drop the override or shrink it.

Everything else (LR chain, seeds, masks, batch size) comes from configs/base.yaml. The
persistent clip cache is untouched (the restart settings act after the cache boundary), so
no clip is decoded twice.

Run names (the notebook mapping): resnet18 -> ae-full, mobilenetv4_conv_s -> ae-mobilenetv4,
efficientnet_b0 -> ae-efficientnet-b0, mobilevit_s -> ae-mobilevit-s; stages get the
-latent / -joint suffixes. A finished run of the same name is an error, hence the archive
step. Every command gets --force: an interrupted leftover is discarded, a run never stalls
the night.

Failures do not stop the sweep: a broken pipeline is reported and the next encoder starts.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\restart_all.ps1
powershell -ExecutionPolicy Bypass -File scripts\restart_all.ps1 -DryRun   # print, do nothing
powershell -ExecutionPolicy Bypass -File scripts\restart_all.ps1 -NoArchive
#>
[CmdletBinding()]
param(
    [string]$Config = 'configs/base.yaml',
    [string]$Device = 'cuda',
    [string]$CacheDir,
    [string[]]$ExtraSets,     # extra --set overrides for EVERY stage
    [switch]$NoArchive,       # keep the old run directories in place (a same-name finished run is refused)
    [switch]$DryRun           # print the commands instead of running them
)

$ErrorActionPreference = 'Continue'  # native commands write warnings (PowerShell 5.1 turns
# stderr into NativeCommandError under 'Stop'); failures are caught through $LASTEXITCODE.

$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$transcript = "runs/restart-all-$stamp.log"
if (-not $DryRun) { Start-Transcript -Path $transcript -Force | Out-Null }
$failures = @()

try {
    if (-not (Test-Path -LiteralPath '.venv')) { throw 'Run "uv sync --python 3.11" first (see README.md).' }

    # the notebook pipeline mapping: backbone -> stage-1 run name (stages get -latent / -joint)
    $pipelines = [ordered]@{
        'resnet18'           = 'ae-full'
        'mobilenetv4_conv_s' = 'ae-mobilenetv4'
        'efficientnet_b0'    = 'ae-efficientnet-b0'
        'mobilevit_s'        = 'ae-mobilevit-s'
    }

    # the restart settings per stage (RandCoarseDropoutd is on by default in stage 1's code)
    $arcface = @('embed.arcface_margin=0.3', 'embed.arcface_scale=32', 'embed.arcface_weight=0.5')
    $mergedClasses = 'embed.exclude_classes=[subcostal,suprasternal]'
    $settings = @{
        'stage1' = @('lr=0.001', 'patience=10', 'cache_num=16384', 'max_val_clips=512')
        'stage2' = @('lr=0.001', 'patience=10', 'max_val_clips=512', $mergedClasses) + $arcface
        'stage3' = @('patience=10', 'max_val_clips=512', 'embed.max_lr=0.00001', $mergedClasses) + $arcface
    }
    if ($CacheDir) { $settings['stage1'] += "cache_dir=$CacheDir" }
    if ($ExtraSets) {
        foreach ($stage in @('stage1', 'stage2', 'stage3')) { $settings[$stage] += $ExtraSets }
    }

    function Get-SetArgs([string[]]$Sets) {
        $out = @()
        foreach ($s in $Sets) { $out += @('--set', $s) }
        $out
    }

    function Invoke-Echocg([string[]]$EchocgArgs) {
        if ($DryRun) {
            Write-Host ('DRY  uv run echocg ' + ($EchocgArgs -join ' '))
            $global:LASTEXITCODE = 0  # a dry run always "succeeds"
            return
        }
        uv run echocg @EchocgArgs
    }

    # archive the old runs (they are COMPLETE with other settings: a same-name rerun is refused)
    $oldRuns = @()
    foreach ($name in $pipelines.Values) { $oldRuns += $name, "$name-latent", "$name-joint" }
    if ($NoArchive) {
        Write-Warning '-NoArchive: old run directories stay in place; echocg refuses a finished run of the same name'
    } else {
        $archive = "runs/archive-$stamp"
        Write-Host "[archive] old runs -> $archive"
        if (-not $DryRun) { New-Item -ItemType Directory -Path $archive -Force | Out-Null }
        foreach ($run in $oldRuns) {
            if (Test-Path -LiteralPath "runs/$run") {
                if ($DryRun) { Write-Host "DRY  Move-Item runs/$run -> $archive/" }
                else { Move-Item -LiteralPath "runs/$run" -Destination $archive }
            }
        }
    }

    foreach ($backbone in $pipelines.Keys) {
        $name = $pipelines[$backbone]
        Write-Host ''
        Write-Host "=== [$backbone] stage 1: autoencoder -> runs/$name ===" -ForegroundColor Cyan
        $args1 = @('train', '--config', $Config, '--name', $name, '--backbone', $backbone,
            '--device', $Device, '--force') + (Get-SetArgs $settings['stage1'])
        Invoke-Echocg $args1
        if ($LASTEXITCODE -ne 0) {
            $failures += "stage 1 failed: $name ($backbone)"
            Write-Warning "stage 1 of $name failed - skipping its embedding stages"
            continue
        }

        Write-Host "=== [$backbone] stage 2: latent -> runs/$name-latent ===" -ForegroundColor Cyan
        $args2 = @('train-embed', '--run', $name, '--stage', 'latent', '--config', $Config,
            '--device', $Device, '--force') + (Get-SetArgs $settings['stage2'])
        Invoke-Echocg $args2
        if ($LASTEXITCODE -ne 0) {
            $failures += "stage 2 failed: $name-latent ($backbone)"
            Write-Warning "stage 2 of $name failed - skipping its joint stage"
            continue
        }

        Write-Host "=== [$backbone] stage 3: joint -> runs/$name-joint ===" -ForegroundColor Cyan
        $args3 = @('train-embed', '--run', $name, '--stage', 'joint', '--config', $Config,
            '--device', $Device, '--force') + (Get-SetArgs $settings['stage3'])
        Invoke-Echocg $args3
        if ($LASTEXITCODE -ne 0) { $failures += "stage 3 failed: $name-joint ($backbone)" }
    }

    Write-Host ''
    if ($failures.Count -eq 0) { Write-Host 'Restart finished: 4 pipelines x 3 stages, no failures.' -ForegroundColor Green }
    else {
        Write-Warning "Restart finished with $($failures.Count) failure(s):"
        foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    }
    Write-Host 'Next: the few-shot / open-set notebook reads runs/<name>-joint checkpoints by name.'
}
finally {
    if (-not $DryRun) { Stop-Transcript | Out-Null }
    Pop-Location
}

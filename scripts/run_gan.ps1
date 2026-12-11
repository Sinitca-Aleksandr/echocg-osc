<#
.SYNOPSIS
Stages 0, 2, 4 and 5 of the GAN cycle task (echocg gan-pool / echocg train-gan).

.DESCRIPTION
Pool    stage 0: rebuild the DICOM index (a full SHA-256 pass), audit the cine timing, freeze the pool
Fast    stage 2: gan-fast-512 (chain sampling, few-shot on) and gan-fast-512-buffer (buffer, no few-shot)
Pilot   stage 4: gan-pilot-mnv4-lam<lambda> for every -Lambdas value (2 048 clips, 3 700 steps)
Full    stage 5: gan-full-mnv4-lam<lambda>, gan-full-mnv4-lam0, gan-full-mvit-lam<lambda>, gan-full-mvit-lam0

A run with a COMPLETE marker is skipped ([skip]); the runs of one invocation go one after another
and the script stops at the first non-zero exit code (continue with -Resume). -CacheNum,
-ReplaceRate, -StepsFade and -StepsStab override the schedule of the Pilot and Full stages (the
coverage gate of the task): a value that differs from its default adds the matching --set.
-LambdaL1 weights the auxiliary L1 term between the encoder input and the generator output
(gan.lambda_l1) in the Pilot and Full stages; 0, the default, leaves the objective of the task.
-ClipNonMse caps the adversarial and cycle terms at a loss value (gan.clip_non_mse), so that the
reconstruction terms dominate first; 0, the default, leaves them alone.
-BalanceGrads bounds the gradient of the adversarial and cycle terms towards the embedding at
kappa times the reconstruction gradient (gan.balance_grads), the gradient form of "reconstruction
dominant"; 0, the default, leaves them alone.
-Tag names a variant of the objective: its runs are gan-pilot-<tag>-mnv4-lam<lambda> and
gan-full-<tag>-mnv4-lam<lambda> (e.g. -Tag l1), so a variant never overwrites the runs of the task.
-Lambdas lists the lambda_cyc values of the Pilot stage, comma-separated in the invariant form
(default "0,0.1,1,10"); completed runs are skipped, so an interrupted pilot is completed by
running the same command again.

.EXAMPLE
.\scripts\run_gan.ps1 -Stage Pool
.\scripts\run_gan.ps1 -Stage Fast
.\scripts\run_gan.ps1 -Stage Pilot -Sampling buffer
.\scripts\run_gan.ps1 -Stage Full -LambdaCyc 1 -Sampling buffer -CacheNum 14336 -ReplaceRate 0.05
.\scripts\run_gan.ps1 -Stage Pilot -Lambdas 1,0.1 -LambdaL1 1 -Tag l1
#>
[CmdletBinding()]
param(
    [ValidateSet('Pool', 'Fast', 'Pilot', 'Full')] [string]$Stage = 'Fast',
    [string]$Config = 'configs/gan.yaml',
    [string]$Device = 'cuda',
    [ValidateSet('chain', 'buffer')] [string]$Sampling = 'chain',
    [double]$LambdaCyc = 1,
    [double]$LambdaL1 = 0,
    [double]$ClipNonMse = 0,
    [double]$BalanceGrads = 0,
    [string]$Tag = '',
    [string]$Lambdas = '0,0.1,1,10',
    [int]$CacheNum = 10240,
    [double]$ReplaceRate = 0.025,
    [int]$StepsFade = 4000,
    [int]$StepsStab = 7000,
    [switch]$Resume,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
    if (-not (Test-Path -LiteralPath '.venv')) { throw 'Run "uv sync" first (see README.md).' }

    # PowerShell writes 0,025 under a ru-RU culture: the overrides go out in the invariant form.
    function Format-Number([double]$Value) {
        return $Value.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
    }

    function Invoke-Echocg([string]$Label, [string[]]$Arguments) {
        Write-Host "[$Label] uv $($Arguments -join ' ')"
        if ($DryRun) { return }
        uv @Arguments
        if ($LASTEXITCODE -ne 0) { throw "$Label failed (exit code $LASTEXITCODE)" }
    }

    function Invoke-Gan([string]$Name, [string[]]$Sets) {
        # COMPLETE is written after the last segment; last.pt exists after every record, so it
        # cannot tell a finished run from an interrupted one.
        if (Test-Path -LiteralPath "runs/$Name/COMPLETE") {
            Write-Host "[skip] $Name already trained"
            return
        }
        $arguments = @('run', 'echocg', 'train-gan', '--config', $Config, '--name', $Name, '--device', $Device)
        if ($Resume) { $arguments += '--resume' }
        foreach ($set in $Sets) { $arguments += @('--set', $set) }
        Invoke-Echocg "gan $Name" $arguments
    }

    # ---- Stage Pool: index, timing audit, pool ---------------------------------------------
    if ($Stage -eq 'Pool') {
        $root = $env:DATASET_MIMIC_IV_ECHO_PATH
        if (-not $root -and (Test-Path -LiteralPath '.env')) {
            # the process environment wins over .env, as in the Python settings
            $line = Get-Content -LiteralPath '.env' |
                Where-Object { $_ -match '^\s*DATASET_MIMIC_IV_ECHO_PATH\s*=' } | Select-Object -Last 1
            if ($line) { $root = ($line -split '=', 2)[1].Trim() }
        }
        if ($root -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $root) 'sync.ffs_lock'))) {
            throw "a mirror is still writing into $(Split-Path -Parent $root) (sync.ffs_lock): wait for it to finish before the index is rebuilt"
        }
        Write-Host "[pool] data root: $root"
        Invoke-Echocg 'pool' @('run', 'echocg', 'gan-pool', '--config', $Config, '--set', 'refresh_index=true')
        return
    }

    $objective = @()
    $stagePrefix = if ($Tag) { "gan-pilot-$Tag" } else { "gan-pilot" }
    $fullPrefix = if ($Tag) { "gan-full-$Tag" } else { "gan-full" }
    if ($LambdaL1 -ne 0) { $objective += "gan.lambda_l1=$(Format-Number $LambdaL1)" }
    if ($ClipNonMse -ne 0) { $objective += "gan.clip_non_mse=$(Format-Number $ClipNonMse)" }
    if ($BalanceGrads -ne 0) { $objective += "gan.balance_grads=$(Format-Number $BalanceGrads)" }
    $schedule = @()
    if ($CacheNum -ne 10240) { $schedule += "cache_num=$CacheNum" }
    if ($ReplaceRate -ne 0.025) { $schedule += "replace_rate=$(Format-Number $ReplaceRate)" }
    if ($StepsFade -ne 4000) { $schedule += "gan.steps_fade=$StepsFade" }
    if ($StepsStab -ne 7000) { $schedule += "gan.steps_stab=$StepsStab" }

    # ---- Stage Fast: the two sampling profiles ---------------------------------------------
    if ($Stage -eq 'Fast') {
        $short = @('max_train_clips=512', 'gan.steps_fade=20', 'gan.steps_stab=40', 'gan.val_every=20')
        Invoke-Gan 'gan-fast-512' ($short + @('gan.sampling=chain'))
        Invoke-Gan 'gan-fast-512-buffer' ($short + @('gan.sampling=buffer', 'gan.val_fewshot=false'))
    }

    # ---- Stage Pilot: lambda_cyc on 2 048 clips --------------------------------------------
    if ($Stage -eq 'Pilot') {
        $pilot = @('max_train_clips=2048', 'gan.steps_fade=300', 'gan.steps_stab=500', "gan.sampling=$Sampling") + $objective
        $lambdaList = $Lambdas.Split(',') | ForEach-Object {
            [double]::Parse($_.Trim(), [Globalization.CultureInfo]::InvariantCulture)
        }
        foreach ($lambda in $lambdaList) {
            $value = Format-Number $lambda
            Invoke-Gan "$stagePrefix-mnv4-lam$value" ($pilot + @("gan.lambda_cycle=$value"))
        }
    }

    # ---- Stage Full: the four full runs ----------------------------------------------------
    if ($Stage -eq 'Full') {
        $common = @("gan.sampling=$Sampling") + $schedule + $objective
        $value = Format-Number $LambdaCyc
        Invoke-Gan "$fullPrefix-mnv4-lam$value" (@('backbone=mobilenetv4_conv_s', "gan.lambda_cycle=$value") + $common)
        Invoke-Gan "$fullPrefix-mnv4-lam0" (@('backbone=mobilenetv4_conv_s', 'gan.lambda_cycle=0') + $common)
        Invoke-Gan "$fullPrefix-mvit-lam$value" (@('backbone=mobilevit_s', "gan.lambda_cycle=$value") + $common)
        Invoke-Gan "$fullPrefix-mvit-lam0" (@('backbone=mobilevit_s', 'gan.lambda_cycle=0') + $common)
    }
}
finally {
    Pop-Location
}

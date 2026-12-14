<#
.SYNOPSIS
Stages 0, 2, 4 and 5 of the GAN cycle task (echocg gan-pool / echocg train-gan).

.DESCRIPTION
Pool    stage 0: audit the cine timing and freeze the pool (-RefreshIndex rebuilds the DICOM index first: a full SHA-256 pass; -Force replaces a frozen pool, the previous lists are kept under gan-pool-history/)
Fill    the clip store: the decoded clips of the frozen pool in path order under data/clip-store (about 4 MB per clip)
Fast    stage 2: gan-fast-512 (chain sampling, few-shot on) and gan-fast-512-buffer (buffer, no few-shot)
Pilot   stage 4: gan-pilot-mnv4-lam<lambda> for every -Lambdas value (2 048 clips, 3 700 steps)
Full    stage 5: gan-full-mnv4-lam<lambda>, gan-full-mnv4-lam0, gan-full-mvit-lam<lambda>, gan-full-mvit-lam0

A run that finished with the requested configuration is skipped ([skip]); echocg compares the
stored config.yaml of the run with the request, so a run of the same name trained with another
sampling, schedule or objective is an error, not a skip. An interrupted run is never discarded
on one's own: continue it with -Resume (--resume goes to a run whose checkpoints/last.pt
exists), or discard it with -Force. The runs of one invocation go one after another and the
script stops at the first non-zero exit code. -CacheNum, -ReplaceRate, -StepsFade and
-StepsStab override the schedule of the Pilot and Full stages (the coverage gate of the task):
a value that differs from its default adds the matching --set.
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
(default "0,0.1,1,10"); finished runs are skipped, interrupted ones are continued with -Resume.
-LrPeak, -LrWarmup, -LrDecay and -LrD set the learning-rate schedule of the Pilot and Full
stages: the generator rises from gan.lr_generator to -LrPeak over the first -LrWarmup steps of
every level (0 = it starts at the peak) and settles to gan.lr_generator over its stabilisation
(-LrDecay none|cosine|linear); the discriminator runs at -LrD.
-GanLoss hinge (or bce) sets the adversarial loss (gan.gan_loss) of the Pilot and Full stages;
-Upsample nearest|bilinear how a fade-in doubles the image of the previous level
(gan.upsample_previous); -FreezeSteps N keeps the generator's blocks of the previous levels
frozen for the first N steps of every level, its fade-in and beyond it (gan.freeze_old_steps);
-ClipG clips the generator's gradient at that norm (gan.grad_clip_g). Unspoken, all four
stay off.
-BatchClips N and -Frames N set the composition of a training step (gan.batch_clips,
gan.frames_per_clip): N clips of N cycle frames each; fewer than nine frames only with the cycle
loss off.

.EXAMPLE
.\scripts\run_gan.ps1 -Stage Pool
.\scripts\run_gan.ps1 -Stage Fast
.\scripts\run_gan.ps1 -Stage Pilot -Sampling buffer
.\scripts\run_gan.ps1 -Stage Full -LambdaCyc 1 -Sampling buffer -CacheNum 14336 -ReplaceRate 0.05
.\scripts\run_gan.ps1 -Stage Pilot -Lambdas 1,0.1 -LambdaL1 1 -Tag l1
#>
[CmdletBinding()]
param(
    [ValidateSet('Pool', 'Fill', 'Fast', 'Pilot', 'Full')] [string]$Stage = 'Fast',
    [string]$Config = 'configs/gan.yaml',
    [string]$Device = 'cuda',
    [ValidateSet('chain', 'buffer')] [string]$Sampling = 'buffer',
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
    [double]$LrPeak = 0,
    [int]$LrWarmup = 0,
    [ValidateSet('none', 'cosine', 'linear')] [string]$LrDecay = 'none',
    [double]$LrD = 2.0e-4,
    [ValidateSet('none', 'bce', 'hinge')] [string]$GanLoss = 'none',
    [ValidateSet('none', 'nearest', 'bilinear')] [string]$Upsample = 'none',
    [int]$FreezeSteps = 0,
    [double]$ClipG = 0,
    [int]$BatchClips = 16,
    [ValidateRange(1, 9)] [int]$Frames = 9,
    [switch]$Resume,
    [switch]$Force,
    [switch]$RefreshIndex,
    [switch]$Store,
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
        # A finished run is skipped by echocg itself, and only when its stored configuration
        # equals the request: the name alone does not tell a chain run from a buffer run.
        # --resume goes only to a run that has something to resume from.
        $arguments = @('run', 'echocg', 'train-gan', '--config', $Config, '--name', $Name, '--device', $Device)
        if ($Resume -and (Test-Path -LiteralPath "runs/$Name/checkpoints/last.pt")) { $arguments += '--resume' }
        if ($Force) { $arguments += '--force' }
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
        # the index is rebuilt only on request: a refresh overwrites the cached index and the
        # checksum verdicts, the record of the pool a finished run trained on
        $pool = @('run', 'echocg', 'gan-pool', '--config', $Config)
        if ($RefreshIndex) { $pool += @('--set', 'refresh_index=true') }
        if ($Force) { $pool += '--force' }
        Invoke-Echocg 'pool' $pool
        return
    }

    # ---- Stage Fill: the clip store ahead of the runs ----------------------------------------
    if ($Stage -eq 'Fill') {
        # the clips of the frozen pool, in path order, one process per core: the caches of the
        # runs to come (-Store) read the store instead of the dataset disk
        $cores = [Environment]::ProcessorCount
        Invoke-Echocg 'clip-store' @('run', 'echocg', 'clip-store', '--config', $Config, '--processes', $cores, '--set', 'clip_store_dir=data/clip-store')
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
    # -Store: the Pilot and Full runs read their clips from data/clip-store (Stage Fill fills it)
    if ($Store) { $schedule += 'clip_store_dir=data/clip-store' }
    # the learning-rate schedule of the generator: every level rises from gan.lr_generator to
    # -LrPeak over its first -LrWarmup steps and settles back over its stabilisation (-LrDecay);
    # -LrD is the discriminator's rate
    $optimiser = @()
    if ($LrPeak -gt 0) { $optimiser += "gan.lr_generator_peak=$(Format-Number $LrPeak)" }
    if ($LrWarmup -gt 0) { $optimiser += "gan.lr_warmup=$LrWarmup" }
    if ($LrDecay -ne 'none') { $optimiser += "gan.lr_decay=$LrDecay" }
    if ($LrD -ne 2.0e-4) { $optimiser += "gan.lr_discriminator=$(Format-Number $LrD)" }
    # a resolution change: the hinge loss, a smooth doubling of the previous image, the old
    # blocks of the generator frozen at the start of a fade-in, the generator's gradient clipped
    $transition = @()
    if ($GanLoss -ne 'none') { $transition += "gan.gan_loss=$GanLoss" }
    if ($Upsample -ne 'none') { $transition += "gan.upsample_previous=$Upsample" }
    if ($FreezeSteps -gt 0) { $transition += "gan.freeze_old_steps=$FreezeSteps" }
    if ($ClipG -gt 0) { $transition += "gan.grad_clip_g=$(Format-Number $ClipG)" }
    # the composition of a training step
    if ($BatchClips -ne 16) { $transition += "gan.batch_clips=$BatchClips" }
    if ($Frames -ne 9) { $transition += "gan.frames_per_clip=$Frames" }

    # ---- Stage Fast: the two sampling profiles ---------------------------------------------
    if ($Stage -eq 'Fast') {
        $short = @('max_train_clips=512', 'gan.steps_fade=20', 'gan.steps_stab=40', 'gan.val_every=20')
        Invoke-Gan 'gan-fast-512' ($short + @('gan.sampling=chain'))
        Invoke-Gan 'gan-fast-512-buffer' ($short + @('gan.sampling=buffer', 'gan.val_fewshot=false'))
    }

    # ---- Stage Pilot: lambda_cyc on 2 048 clips --------------------------------------------
    if ($Stage -eq 'Pilot') {
        # the schedule switches of the Full stage apply here too; unspoken, the pilot keeps its own
        $pilot = @('max_train_clips=2048', 'gan.steps_fade=300', 'gan.steps_stab=500', "gan.sampling=$Sampling") +
            $schedule + $optimiser + $transition + $objective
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
        $common = @("gan.sampling=$Sampling") + $schedule + $optimiser + $transition + $objective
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

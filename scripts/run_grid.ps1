<#
.SYNOPSIS
Training grid of block 1 (regime a, plain VAE).

.DESCRIPTION
Stage A  beta sweep       : resnet18 x D2 x beta in {1e-4, 1e-3, 1e-2}
Stage B  decoder selection: resnet18 x D1/D2/D3 at the chosen beta
Stage C  backbones        : resnet18, mobilenetv4_conv_s, efficientnet_b0, mobilevit_s at the chosen decoder

Every run uses the full budget (-Epochs), seed 0 and therefore the same seeded shuffle of the
training pool. Decisions between stages are made by the authors from the validation metrics
(lightest decoder whose reconstructions preserve the view-defining anatomy); pass them with
-BetaFinal / -DecoderFinal, or let the script take the lowest validation ELBO of the stage.

.EXAMPLE
.\scripts\run_grid.ps1 -Stage A
.\scripts\run_grid.ps1 -Stage B -BetaFinal 0.001
.\scripts\run_grid.ps1 -Stage C -BetaFinal 0.001 -DecoderFinal D2
.\scripts\run_grid.ps1 -Stage All
#>
[CmdletBinding()]
param(
    [ValidateSet('A', 'B', 'C', 'All')] [string]$Stage = 'All',
    [string]$Config = 'configs/base.yaml',
    [string]$Device = 'cuda',
    [double[]]$Betas = @(1e-4, 1e-3, 1e-2),
    [string]$Decoders = 'D1,D2,D3',
    [string]$Backbones = 'resnet18,mobilenetv4_conv_s,efficientnet_b0,mobilevit_s',
    [double]$BetaFinal = 0.001,
    [ValidateSet('D1', 'D2', 'D3')] [string]$DecoderFinal = 'D2',
    [int]$Epochs = 50,
    [int]$Seed = 0
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
    if (-not (Test-Path -LiteralPath '.venv')) { throw 'Run "uv sync --python 3.11" first (see README.md).' }

    function Invoke-Train([string]$Backbone, [string]$Decoder, [double]$Beta) {
        $name = "$Backbone-$Decoder-beta$Beta-seed$Seed"
        # A finished run is skipped by echocg itself, and only when its stored configuration
        # equals the request: the name alone does not tell a 2-epoch smoke from a full run.
        Write-Host "[train] $name"
        uv run echocg train --config $Config --backbone $Backbone --decoder $Decoder --beta $Beta `
            --max-epochs $Epochs --seed $Seed --device $Device --name $name
        if ($LASTEXITCODE -ne 0) { throw "training failed: $name" }
        return $name
    }

    function Get-BestMetrics([string]$Name) {
        # Best epoch = minimum validation ELBO (the criterion of best.pt).
        $lines = Get-Content -LiteralPath "runs/$Name/metrics.jsonl" | ForEach-Object { $_ | ConvertFrom-Json }
        return ($lines | Sort-Object {[double]$_.val_elbo} | Select-Object -First 1)
    }

    function Format-Row([string]$Name, $m) {
        return [pscustomobject]@{
            run = $Name; backbone = ($Name -split '-')[0]; decoder = ($Name -split '-')[1]
            beta = (($Name -split 'beta')[1] -split '-')[0]; best_epoch = $m.epoch
            val_l1 = $m.val_l1; val_ssim = $m.val_ssim; val_kl = $m.val_kl; val_elbo = $m.val_elbo
            val_active_dims = $m.val_active_dims; val_proto_acc = $m.val_proto_acc
        }
    }

    # ---- Stage A: beta sweep ----------------------------------------------------------------
    if ($Stage -in @('A', 'All')) {
        $rows = foreach ($beta in $Betas) {
            $name = Invoke-Train 'resnet18' 'D2' $beta
            Format-Row $name (Get-BestMetrics $name)
        }
        $table = $rows | Sort-Object val_elbo
        $table | Format-Table -AutoSize
        New-Item -ItemType Directory -Force -Path 'artifacts/paper/tables' | Out-Null
        $table | Export-Csv -NoTypeInformation -Encoding UTF8 'artifacts/paper/tables/beta_sweep.csv'
        if ($Stage -eq 'All') { $BetaFinal = [double]($table | Select-Object -First 1).beta }
    }

    # ---- Stage B: decoder selection ---------------------------------------------------------
    if ($Stage -in @('B', 'All')) {
        $rows = foreach ($decoder in $Decoders.Split(',')) {
            $name = Invoke-Train 'resnet18' $decoder $BetaFinal
            Format-Row $name (Get-BestMetrics $name)
        }
        $table = $rows | Sort-Object val_elbo
        $table | Format-Table -AutoSize
        New-Item -ItemType Directory -Force -Path 'artifacts/paper/tables' | Out-Null
        $table | Export-Csv -NoTypeInformation -Encoding UTF8 'artifacts/paper/tables/decoder_selection.csv'
        # the trainer's grids show real frames under study ids: they stay under the ignored
        # runs/, never in the tracked tree
        $grids = 'runs/decoder_selection'
        New-Item -ItemType Directory -Force -Path $grids | Out-Null
        foreach ($decoder in $Decoders.Split(',')) {
            $name = "resnet18-$decoder-beta$BetaFinal-seed$Seed"
            $best = (Get-BestMetrics $name).epoch
            Copy-Item -Force "runs/$name/recon/best_epoch$('{0:D3}' -f $best).png" "$grids/$decoder.png"
        }
        Write-Host "reconstruction grids (real frames, local only): $grids"
        if ($Stage -eq 'All') { $DecoderFinal = ($table | Select-Object -First 1).decoder }
    }

    # ---- Stage C: backbones -----------------------------------------------------------------
    if ($Stage -in @('C', 'All')) {
        $rows = foreach ($backbone in $Backbones.Split(',')) {
            $name = Invoke-Train $backbone $DecoderFinal $BetaFinal
            Format-Row $name (Get-BestMetrics $name)
        }
        $table = $rows | Sort-Object val_elbo
        $table | Format-Table -AutoSize
        New-Item -ItemType Directory -Force -Path 'artifacts/paper/tables' | Out-Null
        $table | Export-Csv -NoTypeInformation -Encoding UTF8 'artifacts/paper/tables/backbone_selection.csv'
    }
}
finally {
    Pop-Location
}

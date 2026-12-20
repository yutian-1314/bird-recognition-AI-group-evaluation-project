param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,
    [string]$Python = "python",
    [switch]$WithTestLabels
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & $Python -m src.audit_data --data-root $DataRoot --output-dir results
    & $Python -m src.prepare_data --data-root $DataRoot --splits-dir splits --seed 42
    foreach ($Seed in @(42, 1, 2)) {
        & $Python -m src.train_baseline --config configs/baseline_resnet18.yaml `
            --data-root $DataRoot --splits-dir splits --seed $Seed
    }
    & $Python -m src.analyze_baseline --logs-dir logs --output-dir results
    $FinalArgs = @("--checkpoint", "ckpt/resnet18_seed42_best.pt", "--data-root", $DataRoot,
        "--splits-dir", "splits", "--config", "configs/baseline_resnet18.yaml", "--output-dir", "results")
    if ($WithTestLabels) { $FinalArgs += "--with-labels" }
    & $Python -m src.final_eval @FinalArgs
}
finally {
    Pop-Location
}

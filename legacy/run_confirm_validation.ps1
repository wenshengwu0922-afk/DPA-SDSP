param(
    [string]$Root = "D:\c++\DDQN_Final_test",
    [int]$Threads = 8,
    [int]$Budget = 20000
)

$ErrorActionPreference = "Stop"
$Val = Join-Path $Root "results\DP_minus010\validation"
$Stage2 = Join-Path $Root "results\DP_minus010\tuning\gaddqn_stage2"

New-Item -ItemType Directory -Force -Path $Val | Out-Null

# confirm 會用相對路徑讀 Stage-2 ranked CSV，因此複製到 validation 工作目錄。
Copy-Item (Join-Path $Stage2 "gaddqn_grid3_A7_B20000_FULL_ranked.csv") `
          (Join-Path $Val "gaddqn_grid3_A7_B20000_FULL_ranked.csv") -Force
Copy-Item (Join-Path $Stage2 "gaddqn_grid3_A7_B20000_RANDOM_ranked.csv") `
          (Join-Path $Val "gaddqn_grid3_A7_B20000_RANDOM_ranked.csv") -Force

# Build latest source.
cmake --build (Join-Path $Root "build") --config Release `
      --target deskfan_state_ablation_v2 --parallel 4
if ($LASTEXITCODE -ne 0) { throw "Build failed." }

$Exe = Get-ChildItem (Join-Path $Root "build") -Recurse `
       -Filter "deskfan_state_ablation_v2.exe" |
       Sort-Object LastWriteTime -Descending |
       Select-Object -First 1

if (-not $Exe) { throw "deskfan_state_ablation_v2.exe not found." }

Push-Location $Val
try {
    & $Exe.FullName confirm valid $Threads $Budget
    if ($LASTEXITCODE -ne 0) { throw "confirm validation failed." }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Validation finished."
Write-Host "Upload these two files for the next decision:"
Write-Host "  $Val\confirm_B${Budget}_runs.csv"
Write-Host "  $Val\confirm_B${Budget}_summary.csv"

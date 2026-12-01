# GA+DDQN 7s2a : P1 GA full factorial / P2 L27 DDQN / P3 ablation (desk fan, NFE 10000)
#   P1, P2 : tuning seeds 1001-1010      P3 : abl30 seeds 3001-3030, 13 configs
# Run from D:\c++\DDQN_Final_test. Every step is resumable: rerun the same step.
#   .\run_tune_7s2a.ps1 -Step p1    then a1, p2, a2, p3, a3
param([Parameter(Mandatory=$true)][ValidateSet("p1","a1","p2","a2","p3","a3")][string]$Step,
      [int]$Threads = 8)
$ErrorActionPreference = "Stop"
$Exe = ".\build\Release"
$Py  = ".\analyze tool"
$Out = "results\DP_minus010\tune_7s2a"
$Abl = "results\DP_minus010\ablation_7s2a_final"
$P1  = "$Out\tune7s2a_p1_B10000"
$P2  = "$Out\tune7s2a_p2_B10000"
$P3  = "$Abl\gaddqn_ablation7s2a_abl30_core13_B10000"

switch ($Step) {
  "p1" { & "$Exe\deskfan_tune_7s2a.exe" p1 $Threads 10000 $Out }                        # 1680 cfg x 10 seeds
  "a1" { python "$Py\analyze_tune_7s2a.py" "${P1}_runs.csv" }                           # -> ${P1}_ranked.csv
  "p2" { & "$Exe\deskfan_tune_7s2a.exe" p2 "${P1}_ranked.csv" $Threads 10000 $Out }     # 27 rows x 10 seeds
  "a2" { python "$Py\analyze_tune_7s2a.py" "${P2}_runs.csv" }                           # -> ${P2}_ranked.csv
  "p3" { & "$Exe\final_ablation_7s2a.exe" "${P2}_ranked.csv" abl30 $Threads 10000 $Abl core13 }  # 13 cfg x 30 seeds
  "a3" { python "$Py\analyze_ablation_7s2a.py" "${P3}_runs.csv" --ref FULL7_DDQN }
}
if ($LASTEXITCODE -ne 0) { Write-Host "exit code $LASTEXITCODE (2 = some configs incomplete: rerun the same step)" }

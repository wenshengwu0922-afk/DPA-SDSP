# GA+DDQN (7 state features / 2 actions) parameter tuning, Case 3 (desk fan), NFE 10000, seeds 1001-1010
#   p1 : Stage 1, GA full factorial (1,680 configurations)      a1 : -> ranked.csv, anova.csv (Table 9)
#   p2 : Stage 2, L27 orthogonal array, reward_mode 1 (Table 7)  a2 : -> ranked.csv
# Build this folder first (cmake -S . -B build), then run from this folder:
#   .\run_tune_7s2a.ps1 -Step p1    then a1, p2, a2
# Every run step is resumable: rerun the same step.
param([Parameter(Mandatory=$true)][ValidateSet("p1","a1","p2","a2")][string]$Step,
      [int]$Threads = 8)
$ErrorActionPreference = "Stop"
$Exe = ".\build\Release"
$Py  = ".\analyze_tool"
$Out = "output"
$P1  = "$Out\tune7s2a_p1_B10000"
$P2  = "$Out\tune7s2a_p2_B10000_rm1"

switch ($Step) {
  "p1" { & "$Exe\deskfan_tune_7s2a.exe" p1 $Threads 10000 $Out }                        # 1680 cfg x 10 seeds
  "a1" { python "$Py\analyze_tune_7s2a.py" "${P1}_runs.csv" }                           # -> ${P1}_ranked.csv, ${P1}_anova.csv
  "p2" { & "$Exe\deskfan_tune_7s2a.exe" p2 "${P1}_ranked.csv" $Threads 10000 $Out 1 }   # 27 rows x 10 seeds, reward_mode 1
  "a2" { python "$Py\analyze_tune_7s2a.py" "${P2}_runs.csv" }                           # -> ${P2}_ranked.csv
}
if ($LASTEXITCODE -ne 0) { Write-Host "exit code $LASTEXITCODE (2 = some configs incomplete: rerun the same step)" }

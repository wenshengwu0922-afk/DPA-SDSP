param([int]$Threads = 8, [int]$Budget = 10000)
$ErrorActionPreference = "Stop"
Set-Location "D:\c++\DDQN_Final_test"
$IC = [Globalization.CultureInfo]::InvariantCulture

$Exe  = ".\build\Release\deskfan_tune_7s2a.exe"
$Py   = ".\analyze tool\analyze_tune_7s2a.py"
$Out  = "results\DP_minus010\tune_7s2a"
$Pre  = "$Out\tune7s2a_p1_B$Budget"
$Runs = "${Pre}_runs.csv"
$Des  = "${Pre}_design.csv"
$Log  = "${Pre}_console.log"
$Err  = "${Pre}_stderr.log"
$BKS  = 373.789922

function Stop-Run($msg, $proc) {
    Write-Host "[STOP] $msg" -ForegroundColor Red
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    [W.P]::SetThreadExecutionState(([uint32]2147483648)) | Out-Null
    exit 1
}
function Read-Csv($path) { Get-Content $path | Where-Object { $_ -notmatch '^#' } | ConvertFrom-Csv }
function Num($s) { [double]::Parse($s, $IC) }
function Levels($rows, $col) {
    ($rows | ForEach-Object { Num $_.$col } | Sort-Object -Unique | ForEach-Object { $_.ToString($IC) }) -join ','
}
function Count-Lines($path) {
    if (-not (Test-Path $path)) { return 0 }
    $n = 0; Get-Content $path -ReadCount 2000 | ForEach-Object { $n += $_.Count }; return $n
}

if (-not ("W.P" -as [type])) {
    Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
}

# ---------------------------------------------------------------- 0. pre-checks
Write-Host "== 0. pre-checks ==" -ForegroundColor Cyan
if (-not (Test-Path $Exe)) { Stop-Run "$Exe not found - build first" $null }
if ((Get-Item ".\deskfan_tune_7s2a.cpp").LastWriteTime -gt (Get-Item $Exe).LastWriteTime) {
    Stop-Run "deskfan_tune_7s2a.cpp is newer than the exe - rebuild first" $null }
foreach ($h in "ga_ddqn_core.hpp", "ga_ddqn_7s2a_core.hpp", "deskfan_data.h", "deskfan_decoder.hpp") {
    if ((Get-Item $h).LastWriteTime -gt (Get-Item $Exe).LastWriteTime) { Stop-Run "$h is newer than the exe - rebuild first" $null }
}
if (-not (Test-Path $Py)) { Stop-Run "$Py not found" $null }
python -c "import pandas, scipy, statsmodels, matplotlib"
if ($LASTEXITCODE -ne 0) { Stop-Run "python packages missing (pandas scipy statsmodels matplotlib)" $null }
if ((Select-String -Path "deskfan_data.h" -Pattern 'R_TIER.*-0\.10' -Quiet) -ne $true) {
    Stop-Run "deskfan_data.h: R_TIER DP is not -0.10" $null }
$cpu = [int]$env:NUMBER_OF_PROCESSORS
if ($Threads -gt $cpu) { Stop-Run "Threads=$Threads > logical CPUs=$cpu" $null }
$free = (Get-PSDrive D).Free / 1GB
if ($free -lt 2) { Stop-Run ("only {0:N1} GB free on D:" -f $free) $null }
$before = [math]::Max(0, (Count-Lines $Runs) - 1)
Write-Host ("exe {0:yyyy-MM-dd HH:mm} | CPUs {1} | threads {2} | free D: {3:N1} GB | existing runs {4}/16800" -f `
    (Get-Item $Exe).LastWriteTime, $cpu, $Threads, $free, $before)

try {
# ---------------------------------------------------------------- 1. start
Write-Host "`n== 1. start exe ==" -ForegroundColor Cyan
New-Item -ItemType Directory -Force $Out | Out-Null
[W.P]::SetThreadExecutionState(([uint32]2147483649)) | Out-Null
$p = Start-Process -FilePath $Exe -ArgumentList @("p1", "$Threads", "$Budget", $Out) `
        -NoNewWindow -PassThru -RedirectStandardOutput $Log -RedirectStandardError $Err
$null = $p.Handle
$t = 0
while (-not $p.HasExited -and -not ((Test-Path $Log) -and (Select-String -Path $Log -Pattern '^GA\+DDQN 7s2a tuning' -Quiet))) {
    Start-Sleep 1; if (++$t -gt 120) { Stop-Run "exe did not start within 120 s" $p }
}
if ($p.HasExited) { $p.WaitForExit(); if ($p.ExitCode -ne 0) { Get-Content $Err; Stop-Run "exe exited early (code $($p.ExitCode))" $null } }
Get-Content $Log -TotalCount 3

# ---------------------------------------------------------------- 2. design check
Write-Host "`n== 2. design check ==" -ForegroundColor Cyan
$d = Read-Csv $Des
$exp = [ordered]@{
    pc = '0.5,0.6,0.7,0.8,0.9,1'; pm = '0.05,0.1,0.2,0.3,0.5,0.7,0.9'; tour_k = '2,3,4,5'
    delta_s = '1,2,3,5,8'; dedupe = '0,1'
    gamma = '0.5'; lr = '0.001'; batch = '32'; replay = '5000'; target_sync = '500'; hidden = '64'
    eps0 = '1'; eps_min = '0.05'; eps_horizon = '100'; kappa = '0.1'; p_ls = '1'; reward_mode = '0'
}
$bad = 0
if ($d.Count -ne 1680) { Write-Host "configs = $($d.Count) (expected 1680)" -ForegroundColor Red; $bad++ }
foreach ($k in $exp.Keys) {
    $got = Levels $d $k
    $ok = ($got -eq $exp[$k])
    if (-not $ok) { $bad++ }
    Write-Host ("  {0,-12} {1,-32} {2}" -f $k, $got, $(if ($ok) { "OK" } else { "expected " + $exp[$k] })) `
        -ForegroundColor $(if ($ok) { "Gray" } else { "Red" })
}
if ((@($d | Select-Object -ExpandProperty ConfigKey -Unique)).Count -ne $d.Count) { Write-Host "duplicate ConfigKey" -ForegroundColor Red; $bad++ }
if ($bad) { Stop-Run "design check failed ($bad problems)" $p }
Write-Host "design OK: 1680 configs, GA levels complete, DDQN fixed" -ForegroundColor Green

# ---------------------------------------------------------------- 3. first-runs check
Write-Host "`n== 3. first runs check (waiting for 5 new runs) ==" -ForegroundColor Cyan
$need = $before + 5
if ($before -lt 16800) {
    $t = 0
    while ((Count-Lines $Runs) - 1 -lt $need -and -not $p.HasExited) {
        Start-Sleep 5; if (($t += 5) -gt 900) { Stop-Run "no 5 runs within 15 min" $p }
    }
    $r = @(Read-Csv $Runs | Select-Object -Last 5)
    foreach ($x in $r) {
        $ok = ($x.Phase -eq 'p1') -and ([int]$x.Decodes -eq $Budget) -and (([long]$x.UsedA1 + [long]$x.UsedA2) -gt 0) `
              -and ((Num $x.BestF) -gt 0) -and ([int]$x.kStar -ge 1)
        Write-Host ("  row {0,4} seed {1}  F={2:N4} k*={3,2} Decodes={4} A1={5} A2={6}  {7}" -f `
            $x.Row, $x.Seed, (Num $x.BestF), $x.kStar, $x.Decodes, $x.UsedA1, $x.UsedA2, $(if ($ok) { "OK" } else { "BAD" })) `
            -ForegroundColor $(if ($ok) { "Gray" } else { "Red" })
        if (-not $ok) { Stop-Run "first runs look wrong" $p }
        if ((Num $x.BestF) -gt $BKS + 1e-6) { Write-Host "  NOTE: F above BKS $BKS" -ForegroundColor Yellow }
    }
    Write-Host "first runs OK" -ForegroundColor Green
}

# ---------------------------------------------------------------- 4. progress
Write-Host "`n== 4. running (progress every 60 s; Ctrl+C stops, rerun to resume) ==" -ForegroundColor Cyan
while (-not $p.HasExited) {
    Start-Sleep 60
    $last = Get-Content $Log -Tail 1
    Write-Host ("{0:HH:mm}  {1}" -f (Get-Date), $last)
}
$p.WaitForExit()
$code = $p.ExitCode
} finally {
    [W.P]::SetThreadExecutionState(([uint32]2147483648)) | Out-Null
}

# ---------------------------------------------------------------- 5. finish + analysis
Write-Host "`n== 5. finished (exit code $code) ==" -ForegroundColor Cyan
Get-Content $Log -Tail 5
$errN = @(Select-String -Path $Err -Pattern '\[ERROR\]').Count
if ($errN) { Write-Host "$errN run errors - see $Err" -ForegroundColor Yellow }
if ($code -eq 2) { Write-Host "some configs incomplete -> run .\run_p1.ps1 again" -ForegroundColor Yellow; exit 2 }
if ($code -ne 0) { Get-Content $Err -Tail 20; exit $code }

$maxF = (Read-Csv $Runs | ForEach-Object { Num $_.BestF } | Measure-Object -Maximum).Maximum
$bksArg = @()
if ($maxF -gt $BKS + 1e-6) {
    Write-Host ("new best F = {0:N6} > BKS {1} -> analysis uses the new value" -f $maxF, $BKS) -ForegroundColor Yellow
    $bksArg = @("--bks", $maxF.ToString("R", $IC))
}
python $Py $Runs @bksArg
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n== Rank 1 (feeds Phase 2) ==" -ForegroundColor Green
Read-Csv "${Pre}_ranked.csv" | Select-Object -First 5 |
    Format-Table Rank, Mean, STD, FailLT371, T2Hits, MeanConvCall, pc, pm, tour_k, delta_s, dedupe -AutoSize
Write-Host "report : ${Pre}_report.md"
Write-Host "next   : .\run_tune_7s2a.ps1 -Step p2   (after checking the report)"

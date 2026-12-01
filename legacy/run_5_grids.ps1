param(
    [int]$Threads = 8,
    [int]$BuildJobs = 4,
    [string]$TorchPath = "D:/libtorch_cuda",
    [ValidateSet("all","gaddqn","qlpso","qlga","dmaco","mboql")]
    [string[]]$Methods = @("all")
)

$ErrorActionPreference = "Stop"

# This script should be placed in the project root beside CMakeLists.txt.
$Root = $PSScriptRoot
if (-not $Root) { $Root = (Get-Location).Path }

if (-not (Test-Path -LiteralPath (Join-Path $Root "CMakeLists.txt"))) {
    throw "CMakeLists.txt not found. Put this script in D:\c++\DDQN_Final_test and run it there."
}

$BuildDir  = Join-Path $Root "build"
$ResultRoot = Join-Path $Root "results\DP_minus010\tuning"

if ($Methods -contains "all") {
    $Methods = @("gaddqn","qlpso","qlga","dmaco","mboql")
}

$TargetMap = @{
    gaddqn = "deskfan_ga_ddqn_grid"
    qlpso  = "deskfan_qlpso_grid"
    qlga   = "deskfan_qlga_grid"
    dmaco  = "deskfan_dmaco_grid"
    mboql  = "deskfan_mboql_grid"
}

# ------------------------------------------------------------------
# 1. Configure CMake if this is a fresh folder with no build directory.
# ------------------------------------------------------------------
if (-not (Test-Path -LiteralPath (Join-Path $BuildDir "CMakeCache.txt"))) {
    Write-Host "`n=== CMake configure ===" -ForegroundColor Cyan

    $cfgArgs = @(
        "-S", $Root,
        "-B", $BuildDir,
        "-DCMAKE_PREFIX_PATH=$TorchPath",
        "-DCMAKE_BUILD_TYPE=Release"
    )

    & cmake @cfgArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configure failed."
    }
}

# ------------------------------------------------------------------
# 2. Build only the requested grid executables.
# ------------------------------------------------------------------
$targets = @($Methods | ForEach-Object { $TargetMap[$_] } | Select-Object -Unique)

Write-Host "`n=== Build grid programs ===" -ForegroundColor Cyan
$buildArgs = @(
    "--build", $BuildDir,
    "--config", "Release",
    "--parallel", $BuildJobs,
    "--target"
) + $targets

& cmake @buildArgs
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed."
}

function Find-Exe([string]$Target) {
    $exe = Get-ChildItem -LiteralPath $BuildDir -Recurse -File -Filter "$Target.exe" |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1

    if (-not $exe) {
        throw "Cannot find $Target.exe under $BuildDir"
    }
    return $exe.FullName
}

function Run-Grid(
    [string]$Method,
    [string]$Target,
    [string[]]$Arguments
) {
    $out = Join-Path $ResultRoot $Method
    New-Item -ItemType Directory -Force -Path $out | Out-Null

    $exe = Find-Exe $Target

    Write-Host "`n============================================================" -ForegroundColor Green
    Write-Host "METHOD : $Method" -ForegroundColor Green
    Write-Host "EXE    : $exe"
    Write-Host "OUT    : $out"
    Write-Host "ARGS   : $($Arguments -join ' ')"
    Write-Host "============================================================" -ForegroundColor Green

    Push-Location $out
    try {
        & $exe @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "$Target exited with code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}

# ------------------------------------------------------------------
# 3. Run the five tuning grids.
#
# Important:
# GA+DDQN here is Stage 1 ("all", 40k NFE).
# After its winner is selected and tunedBaseA7() is updated,
# run the separate DDQN7 20k stage before ablation/formal experiments.
# ------------------------------------------------------------------

foreach ($m in $Methods) {
    switch ($m) {
        "gaddqn" {
            # 800 random configs + 4 anchors, 10 tuning seeds, NFE=40000
            Run-Grid "gaddqn" $TargetMap[$m] @("800", "$Threads", "full", "all", "40000")
        }
        "qlpso" {
            # 2500 selected configs, 10 tuning seeds, NFE=40000
            Run-Grid "qlpso" $TargetMap[$m] @("$Threads")
        }
        "qlga" {
            # 1296 full-factorial configs, 10 tuning seeds, NFE=40000
            Run-Grid "qlga" $TargetMap[$m] @("$Threads")
        }
        "dmaco" {
            # 768 full-factorial configs, 10 tuning seeds, NFE=40000
            Run-Grid "dmaco" $TargetMap[$m] @("$Threads")
        }
        "mboql" {
            # 2022 configs, 10 tuning seeds, NFE=40000
            Run-Grid "mboql" $TargetMap[$m] @("$Threads")
        }
    }
}

Write-Host "`nAll requested grids finished." -ForegroundColor Green
Write-Host "Results: $ResultRoot"

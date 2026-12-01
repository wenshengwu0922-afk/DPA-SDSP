# CMake builds EVERY top-level *.cpp. Move sources not needed for the 7s2a pipeline to archive\old_src.
# Default = preview only. Add -Apply to move.
param([switch]$Apply)
$keep = @("deskfan_tune_7s2a.cpp","final_ablation_7s2a.cpp","deskfan_model_value.cpp",
          "deskfan_qlpso_tuned_rank1.cpp","deskfan_qlga_tuned_rank1.cpp",
          "deskfan_dmaco_tuned_rank1.cpp","deskfan_mboql_tuned_rank1.cpp")
$dst = "archive\old_src"
if ($Apply) { New-Item -ItemType Directory -Force $dst | Out-Null }
Get-ChildItem -File | Where-Object { $_.Name -like "*.cpp" -or $_.Name -like "*.bak_*" } | ForEach-Object {
  if ($keep -contains $_.Name) { "KEEP  $($_.Name)" }
  else {
    "MOVE  $($_.Name)  ($($_.Length) bytes)"
    if ($Apply) { Move-Item -LiteralPath $_.FullName -Destination $dst }
  }
}
if (-not $Apply) { "`nPreview only. Run again with -Apply to move." }

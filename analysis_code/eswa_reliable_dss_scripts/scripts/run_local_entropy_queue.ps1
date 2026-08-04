$ErrorActionPreference = "Continue"

$Python = "python"
$Script = "D:\paper4\code_eswa_reliable_dss\scripts\eval_entropy_risk.py"
$CodeRoot = "D:\paper4\code_shared"
$DataRoot = "D:\liuf\data\processed"
$OutputRoot = "D:\paper4\experiments\eswa_reliable_dss"
$LogRoot = Join-Path $OutputRoot "_local_logs"

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

$Jobs = @(
  @{
    Name = "ablation_C_site20_entropy_risk"
    FoldSite = 20
    Checkpoint = "D:\paper4\experiments\flagship_dg\ablation_C_site20_p0fix_fast\checkpoints\best_model.pth"
  },
  @{
    Name = "ablation_C_site18_entropy_risk"
    FoldSite = 18
    Checkpoint = "D:\paper4\experiments\flagship_dg\ablation_C_site18_p0fix_fast\checkpoints\best_model.pth"
  },
  @{
    Name = "ablation_C_site1_entropy_risk"
    FoldSite = 1
    Checkpoint = "D:\paper4\experiments\flagship_dg\ablation_C_site1_p0fix_fast\checkpoints\best_model.pth"
  }
)

foreach ($Job in $Jobs) {
  $OutDir = Join-Path $OutputRoot $Job.Name
  $Summary = Join-Path $OutDir "entropy_risk_summary.json"
  $Log = Join-Path $LogRoot "$($Job.Name).log"

  if (Test-Path $Summary) {
    "[$(Get-Date -Format s)] SKIP $($Job.Name): summary exists at $Summary" | Tee-Object -FilePath $Log -Append
    continue
  }

  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
  "[$(Get-Date -Format s)] START $($Job.Name)" | Tee-Object -FilePath $Log -Append

  & $Python $Script `
    --code-root $CodeRoot `
    --checkpoint $Job.Checkpoint `
    --data-root $DataRoot `
    --fold-site $Job.FoldSite `
    --output-dir $OutDir `
    --batch-size 1 `
    --max-threshold-cases 128 `
    --skip-hd95 2>&1 | Tee-Object -FilePath $Log -Append

  if ($LASTEXITCODE -ne 0) {
    "[$(Get-Date -Format s)] FAILED $($Job.Name) exit=$LASTEXITCODE" | Tee-Object -FilePath $Log -Append
    exit $LASTEXITCODE
  }

  "[$(Get-Date -Format s)] DONE $($Job.Name)" | Tee-Object -FilePath $Log -Append
}

"[$(Get-Date -Format s)] ALL DONE" | Tee-Object -FilePath (Join-Path $LogRoot "queue_done.log") -Append

# Frozen confirmatory extension (rerun3): idempotent, auto-recovering orchestration.
# Train Site 13 -> 6 -> 5 (100 epochs each, source-only selection on 16/21),
# then run the frozen evaluation for each site, then the cross-site summary.
#
# Robustness design:
#  - Each Python step runs as a DETACHED process (own hidden console, output
#    redirected straight to files), so closure of the orchestrator console
#    does not stop an in-progress step.
#  - Before launching a step, the orchestrator checks for an already-running
#    process for the same site and waits for it instead of launching a second
#    one (keeps the single-GPU serial constraint).
#  - Completed stages are detected from their output files and skipped, so
#    relaunching this script at any time safely resumes the pipeline.
#  - Partial run directories from interrupted trainings are renamed aside as
#    provenance; a restarted training begins again from epoch 0 with the same
#    frozen seed and deterministic sampler. No partial run is resumed/reused.
# Target-site outcomes are NOT read between folds; only training metadata
# (epochs_run, checkpoint existence) and output-file existence are checked.
$ErrorActionPreference = 'Stop'

$proj = 'D:\paper4\A Reliable Intelligent Decision-Support System_mri_segmentation_20260721\02_editorial_decisions_and_revision\plos_rejection_revision_20260721'
Set-Location $proj
$py = 'C:\Programs\Python\Python312\python.exe'
$logDir = Join-Path $proj 'experiment_outputs\confirmatory_extension_logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir 'orchestrator_status.json'
$sites = @(13, 6, 5)

function Write-Status([string]$stage, [string]$detail) {
    @{ stage = $stage; detail = $detail; time = (Get-Date).ToString('s') } |
        ConvertTo-Json | Set-Content -Path $statusPath -Encoding UTF8
}

function Get-StepProc([string]$scriptName, [int]$site) {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and
                       $_.CommandLine.Contains($scriptName) -and
                       $_.CommandLine -match "--fold-site\s+$site\b" -and
                       $_.CommandLine.Contains('rerun3') }
}

function Test-TrainingDone([string]$run) {
    $s = Join-Path $run 'summary.json'
    if (-not (Test-Path $s)) { return $false }
    try { $j = Get-Content $s -Raw -Encoding UTF8 | ConvertFrom-Json } catch { return $false }
    return ($j.epochs_run -eq 100 -and (Test-Path (Join-Path $run 'checkpoints\best_model.pth')))
}

function Wait-Training([int]$site, [string]$run) {
    $existing = Get-StepProc 'train_r1_unet.py' $site
    if ($existing) {
        Write-Status "training_site_${site}_reattached" "waiting for pid $($existing.ProcessId)"
        while (Get-StepProc 'train_r1_unet.py' $site) { Start-Sleep -Seconds 60 }
    } else {
        if (Test-Path $run) {
            $aside = "${run}_partial_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
            Rename-Item $run $aside
        }
        $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $log = Join-Path $logDir "site${site}_train_rerun3_${stamp}.log"
        $err = Join-Path $logDir "site${site}_train_rerun3_${stamp}.err.log"
        $argStr = "-u `"$proj\experiments\train_r1_unet.py`" --fold-site $site --val-sites 16,21 --seed 20260722 --output-dir `"$run`""
        Write-Status "training_site_${site}" "pid launching; log $log"
        $p = Start-Process -FilePath $py -ArgumentList $argStr -WorkingDirectory $proj `
              -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $err -PassThru
        $p.WaitForExit()
        # ExitCode can be $null here due to a Start-Process handle quirk even
        # when the step succeeded; only a real non-zero code fails the step.
        # Actual completion is always verified from the output files below.
        if ($null -ne $p.ExitCode -and $p.ExitCode -ne 0) {
            Write-Status 'FAILED' "site $site training exit code $($p.ExitCode); see $err"
            exit 1
        }
    }
    if (-not (Test-TrainingDone $run)) {
        Write-Status 'INTERRUPTED' "site $site training ended without complete outputs; scheduler restart will retry from epoch 0"
        exit 2
    }
    Write-Status "training_site_${site}_done" 'epochs_run=100'
}

function Wait-Eval([int]$site, [string]$run, [string]$outDir) {
    $existing = Get-StepProc 'run_frozen_confirmatory_eval.py' $site
    if ($existing) {
        Write-Status "eval_site_${site}_reattached" "waiting for pid $($existing.ProcessId)"
        while (Get-StepProc 'run_frozen_confirmatory_eval.py' $site) { Start-Sleep -Seconds 60 }
    } else {
        New-Item -ItemType Directory -Force -Path $outDir | Out-Null
        $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $log = Join-Path $logDir "site${site}_eval_rerun3_${stamp}.log"
        $err = Join-Path $logDir "site${site}_eval_rerun3_${stamp}.err.log"
        $argStr = "-u `"$proj\experiments\run_frozen_confirmatory_eval.py`" --fold-site $site --checkpoint-path `"$run\checkpoints\best_model.pth`" --output-dir `"$outDir`""
        Write-Status "eval_site_${site}" "pid launching; log $log"
        $p = Start-Process -FilePath $py -ArgumentList $argStr -WorkingDirectory $proj `
              -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $err -PassThru
        $p.WaitForExit()
        if ($null -ne $p.ExitCode -and $p.ExitCode -ne 0) {
            Write-Status 'FAILED' "site $site eval exit code $($p.ExitCode); see $err"
            exit 1
        }
    }
    if (-not (Test-Path (Join-Path $outDir 'frozen_per_case.csv')) -or
        -not (Test-Path (Join-Path $outDir 'frozen_summary.json'))) {
        Write-Status 'INTERRUPTED' "site $site eval ended without complete outputs; scheduler restart will retry"
        exit 2
    }
    Write-Status "eval_site_${site}_done" ''
}

Write-Status 'started' 'rerun3 orchestration (idempotent; train 13,6,5 -> eval -> summarize)'

foreach ($site in $sites) {
    $run = "D:\paper4\experiments\revision_r1\r1_unet_site${site}_srcsel_confirm_s20260722_rerun3"
    if (Test-TrainingDone $run) { Write-Status "training_site_${site}_done" 'already complete, skipped' }
    else { Wait-Training $site $run }
}

# Frozen evaluation only after ALL three trainings are complete.
foreach ($site in $sites) {
    $run = "D:\paper4\experiments\revision_r1\r1_unet_site${site}_srcsel_confirm_s20260722_rerun3"
    $outDir = Join-Path $proj "experiment_outputs\confirmatory_extension\site$site"
    if ((Test-Path (Join-Path $outDir 'frozen_per_case.csv')) -and (Test-Path (Join-Path $outDir 'frozen_summary.json'))) {
        Write-Status "eval_site_${site}_done" 'already complete, skipped'
    } else { Wait-Eval $site $run $outDir }
}

Write-Status 'summarizing' ''
& $py -u (Join-Path $proj 'experiments\summarize_confirmatory_extension.py') |
    Out-File -FilePath (Join-Path $logDir 'summarize_rerun3.log') -Encoding utf8
if ($LASTEXITCODE -ne 0) { Write-Status 'FAILED' "summarize exit code $LASTEXITCODE"; exit 1 }
Write-Status 'DONE' 'all three sites trained, evaluated, and summarized'

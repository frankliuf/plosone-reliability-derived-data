# Confirmatory extension execution log

The frozen protocol is specified in `CONFIRMATORY_EXTENSION_FREEZE_20260901.md`.

## Interrupted first execution

- Start: 2026-09-01 16:54 (Asia/Tokyo).
- Site: 13 only.
- Status: external background-process termination after epoch 18; the log has
  no Python exception and no target-site inference or performance output was
  generated.
- Decision: do not use this partial run, checkpoint, or validation trajectory
  for any analysis.

## Replacement execution

- Start: 2026-09-01.
- Run suffix: `rerun1`.
- Configuration: unchanged from the frozen protocol (site order 13, 6, 5;
  source-validation Sites 16/21; seed 20260722; 100 epochs; all frozen
  outcomes).
- Provenance: outputs are kept in separately named directories so the partial
  run remains auditable but cannot be mistaken for the completed extension.

## Second interrupted execution

- Start: 2026-09-01 23:02 (Asia/Tokyo).
- Site: 13 only.
- Status: host-process termination after approximately 1-2 epochs; the log has
  no Python exception and no target-site inference or performance output was
  generated. The system log shows no reboot; the PowerShell host window was
  closed or its process tree was terminated.
- Decision: do not use this partial run, checkpoint, or validation trajectory
  for any analysis.

## Third interrupted execution

- Start: 2026-09-01 23:55 (Asia/Tokyo), run suffix `rerun2`, launched via
  Windows Task Scheduler task `RADS_Confirmatory_Extension_rerun2`.
- Site: 13 only.
- Status: terminated after 6 epochs (last checkpoint write 00:41:25,
  2026-09-02). Task Scheduler last result 0xC000013A
  (STATUS_CONTROL_C_EXIT): the host console was closed or the process tree
  received Ctrl+C/Ctrl+Close. No reboot, sleep, or logoff event was recorded;
  the timing coincides with monitor power-off (00:44) and a session unlock
  (00:51), i.e. interactive-session activity. No Python exception and no
  target-site inference or performance output was generated.
- Decision: do not use this partial run, checkpoint, or validation trajectory
  for any analysis.

## Fourth execution (detached, auto-recovering)

- Start: 2026-09-02.
- Run suffix: `rerun3`.
- Configuration: unchanged from the frozen protocol (site order 13, 6, 5;
  source-validation Sites 16/21; seed 20260722; 100 epochs; all frozen
  outcomes).
- Execution method: an idempotent orchestrating script
  (`experiments/orchestrate_confirmatory_rerun3.ps1`) launched via Task
  Scheduler with restart-on-failure. Each Python step runs as a detached
  process with its own hidden console and file-redirected output, so closure
  of the orchestrator console does not stop an in-progress step. Before
  starting any step, the orchestrator checks for an already-running training
  process for the same site and waits instead of launching a second one;
  partial run directories from interrupted attempts are renamed aside as
  provenance. A training that restarts after an external kill starts again
  from epoch 0 with the same frozen seed and configuration, which follows the
  deterministic sampler from initialization; no partial run is ever resumed
  or reused.
- Target-site outcomes are not read between folds; only training-metadata
  checks (epochs_run, checkpoint existence, protocol JSON) are performed.
- Reporting commitment (unchanged): all three sites will be reported
  regardless of direction or significance; manuscript conclusions and claims
  are fixed by the pre-outcome freeze and will not be revised in response to
  the Site 13/6/5 outcomes.

### Progress notes (rerun3)

- 2026-09-02 14:46: Site 13 training completed all 100 epochs
  (best source-validation Dice 0.8650 at epoch 91; `summary.json`
  epochs_run=100; RUN_PROTOCOL fold_site=13, validation_sites=[16,21],
  seed=20260722, train_cases=1151, val_cases=65). No target-site output was
  read.
- 2026-09-02 14:46: the orchestrator exited with a spurious failure because
  `Start-Process` returned a null ExitCode for the successfully finished
  training process; the scheduled task did not auto-restart. The orchestrator
  was patched to treat a null ExitCode as inconclusive and to rely only on
  output-file completion checks, then was restarted at 16:30. Site 13 was
  detected as complete and skipped; Site 6 training started at 16:30:37.
- 2026-09-03 05:06: Site 6 training completed all 100 epochs
  (best source-validation Dice 0.8668 at epoch 98; `summary.json`
  epochs_run=100; checkpoint and RUN_PROTOCOL present). The orchestrator
  detected completion, proceeded automatically, and Site 5 training started
  at 05:06:21. No target-site output was read.
- 2026-09-03 17:44: Site 5 training completed all 100 epochs (checkpoint
  and RUN_PROTOCOL present). The three frozen evaluations then ran
  sequentially (Site 13 from 17:53, Site 6 from 18:08, Site 5 from 18:22),
  and the cross-site summary completed at 18:35. All three sites are
  present in `experiment_outputs/confirmatory_extension/` with n=35/34/22;
  each `frozen_summary.json` records source-validation Sites [16,21],
  source_case_count=65, the frozen risk_k1 definition, and the checkpoint
  SHA256 of the corresponding rerun3 run. No sentinel event occurred on any
  extension site. All three sites are reported in the manuscript and
  response letter regardless of direction.

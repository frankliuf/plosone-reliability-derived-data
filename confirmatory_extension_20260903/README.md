# Confirmatory extension data release (2026-09-03)

This subtree releases the prospectively frozen confirmatory extension
that accompanies the BMC revision of the manuscript:

> Reliability-aware multi-center brain tumor MRI segmentation with
> entropy-based review prioritization

## What this is

Three previously untouched FeTS target sites (13, 6, and 5) were
selected before any outcome inspection, solely by public case count,
under the frozen eligible-site rule in
`CONFIRMATORY_EXTENSION_FREEZE_20260901.md`. For each site, a plain 3D
U-Net was trained for 100 epochs with source-only checkpoint selection
on Sites 16/21 (seed 20260722), and the complete frozen protocol
(source-derived Q33/Q66, `risk_k1`, empty-prediction sentinel,
sentinel-first 20% review policy, all prelisted endpoints) was applied
exactly once. All three sites are reported regardless of direction.

## Contents

- `CONFIRMATORY_EXTENSION_FREEZE_20260901.md` (+ `.sha256`): the
  pre-outcome protocol and site-selection freeze.
- `CONFIRMATORY_EXTENSION_RUNLOG_20260901.md`: complete execution
  history, including the interrupted attempts, their disposal as
  provenance-only partial runs, and the final `rerun3` execution.
- `run_protocols/`: per-site `RUN_PROTOCOL.json` (recorded at training
  start) and `training_summary.json` (epochs_run, best epoch, best
  source-validation Dice) for the completed `rerun3` runs.
- `results/site{13,6,5}/`: `frozen_per_case.csv` and
  `frozen_summary.json` produced by the frozen evaluation. Each
  `frozen_summary.json` records the source-validation sites (16/21),
  source case count (65), the frozen risk definition, and the SHA256 of
  the training checkpoint used for that site.
- `summary/`: the generated cross-site summary
  (`confirmatory_site_summary.csv`, `confirmatory_endpoint_summary.csv`,
  `confirmatory_extension_summary.md`).
- `analysis_code/`: `train_r1_unet.py`,
  `run_frozen_confirmatory_eval.py`, `summarize_confirmatory_extension.py`,
  and the idempotent orchestrating script
  `orchestrate_confirmatory_rerun3.ps1` referenced by the run log.
- `MANIFEST_SHA256.txt`: SHA256 checksums for every file in this
  subtree.

## Interpretation boundary (unchanged from the freeze)

This extension provides prospectively frozen center-level replication.
It does not make the earlier Sites 1, 18, or 20 confirmatory; no empty
prediction occurred on any of the three sites, so the sentinel component
remains without independent validation; and it does not establish
clinical safety or full 23-site generalizability.

## Exclusions

Consistent with the rest of this archive: no MRI volumes, no label
volumes, no model weights, and no voxel-level predictions are included.
Checkpoint identity is recorded as SHA256 hashes only.

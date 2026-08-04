# R1 revision data release (2026-07-23)

> **Update 2026-07-25 (sentinel round):** adds the empty-prediction
> sentinel and unified statistics. Key changes: empty predictions now
> carry `risk_score = NaN` and are force-flagged by the sentinel
> (four Site 18 cases, incl. FeTS2022_01628); the composite
> sentinel-first review policy uses a fixed budget with the actual
> review fraction; continuous statistics are computed on scorable
> (non-sentinel) cases (Site 18: r = 0.687 after excluding 4 sentinel
> cases; previously 0.549 with them included). See
> `derived_data/unified/` and `statistical_outputs/U1/U2`.

This subtree adds the leak-free (R1) results to the public derived-data
package. It accompanies the manuscript

> Reliability-aware multi-center brain tumor MRI segmentation with
> entropy-based review prioritization

## What is new relative to the 2026-06-05 release

| Area | 2026-06-05 (archived) | 2026-07-23 (R1) |
|---|---|---|
| Model selection | validation Dice on the target site | source-site validation (Sites 16+21), target used once |
| Backbone | PFGD/Mode C variants + archived UNet | plain 3D UNet (17.2M), patch-trained |
| Risk aggregation | top-5% entropy | neighborhood mean, selected on source-validation |
| Effect of selection bias | not reported | measured: 1.3-1.8 Dice points (Section 5.2) |

The archived 2026-06-05 results remain available in the parent folder
and are cited in the manuscript as historical exploratory evidence with
the checkpoint-selection caveat above.

## Contents

- `derived_data/r1_entropy_risk/site{1,18,20}/` — per-case entropy-risk
  CSV/JSON, summaries, risk thresholds, calibration, run manifests.
- `derived_data/r1_sweeps/` — aggregation-fraction sweeps for the three
  target sites and for the source-validation sites (16/21) of each fold;
  includes per-case GT/predicted region volumes.
- `derived_data/r1_tta/site{1,18}/` — eight-pass flip-TTA per-case scores.
- `training/fold{1,18,20}/` — training protocol, per-epoch metrics,
  summaries of the R1 runs.
- `statistical_outputs/` — all statistical tables (T1-T11, R1, V1 voxel
  controls, V2 absolute failure endpoints, T10 TTA comparisons).
- `analysis_code/` — every script used to produce these outputs.

Voxel-level entropy/error arrays (voxels_site*.npz, ~900 MB) are not
hosted here for size reasons; they are exactly reproducible from the
checkpoints with `analysis_code/run_voxel_localization_eval.py`.

## Provenance

All scripts record code root, checkpoint, data root, seeds, and library
versions in `RUN_MANIFEST.json` / `RUN_PROTOCOL.json`. Verification:
`analysis_code/verify_eval_pipeline.py` (5-gate pre-run checks; see the
verification report in the manuscript repository).

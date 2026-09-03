# R1.2 BMC submission data release (2026-08-07)

This directory is the synchronized derived-data and analysis-code
payload for the manuscript:

> Reliability-aware multi-center brain tumor MRI segmentation with
> entropy-based review prioritization

## Evidence boundary

- The primary model is a plain 3D UNet with source-only checkpoint
  selection on FeTS Sites 16 and 21.
- Sites 1, 18, and 20 are representative held-out evaluation sites.
- Site 4 is a post-freeze confirmation fold and had no role in checkpoint
  selection, aggregation-rule selection, sentinel definition, or
  threshold estimation.
- Archived target-selected models are retained only as explicitly
  caveated exploratory evidence.

## Frozen reliability protocol

- Continuous risk is `risk_k1`: mean normalized predictive entropy in
  the predicted-tumor neighborhood with dilation 2.
- Fold-specific Q33/Q66 thresholds are derived only from source-validation
  Sites 16 and 21.
- Fully empty predictions have `risk_score = NaN` and are force-flagged
  by the sentinel.
- The composite simulated-review policy uses
  `M = ceil(0.20 * N)`, sentinels first, followed by the highest-risk
  scorable cases.

## Contents

- `derived_data/r1_entropy_risk/site{1,18,20,4}/`: per-case entropy-risk
  outputs, calibration summaries, and run manifests.
- `derived_data/r1_sweeps/`: target-site aggregation sweeps and
  source-validation sweeps for Sites 16/21 in each fold.
- `derived_data/thresholds_frozen/`: authoritative fold-specific source
  thresholds and provenance.
- `derived_data/unified/`: one per-case table per evaluation site plus a
  hash-based merge report.
- `training/fold{1,18,20,4}/`: training protocols, epoch metrics, and run
  summaries. Checkpoints are identified by SHA-256 in the provenance
  files but are not duplicated in this deposit.
- `statistical_outputs/`: manuscript and sensitivity-analysis tables,
  including U1--U5 for Sites 1/18/20/4. U3 contains TP/FP/FN/TN and
  exact 95% Clopper--Pearson intervals for sensitivity, specificity,
  PPV, and NPV.
- `analysis_code/`: scripts and protocol tests used to construct and
  audit the release.

Large voxel-level arrays (`voxels_site*.npz`) are omitted for size. The
included manifests and analysis scripts document how to reproduce them
from the identified checkpoints and governed FeTS inputs.

## Key BMC closeout corrections

- Site 18 risk strata use 378 scorable cases; four empty-prediction
  sentinels are reported separately and never assigned to the low-risk
  group.
- Site 4 is included in the unified outputs and anti-leakage tests.
- Review-policy output includes complete operating characteristics and
  exact confidence intervals, not Fisher's exact test alone.

## Public repository status

This directory is the release payload for version `R1.2.0-bmc`. The
authors elected to cite the public GitHub project repository without a
Zenodo DOI. Before manuscript submission, synchronize this complete
directory with:

https://github.com/frankliuf/brain-mri-reliability-review

The public copy must include the Site 4 confirmation fold, corrected
Site 18 sentinel-separated summaries, authoritative source-derived
thresholds, U1--U5 outputs, protocol tests, README, and checksum
manifest.

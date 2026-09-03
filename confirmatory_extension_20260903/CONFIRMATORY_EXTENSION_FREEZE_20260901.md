# Confirmatory held-out-site extension freeze

Date: 2026-09-01 (Asia/Tokyo)
Status: FROZEN BEFORE TRAINING OR TARGET-SITE PERFORMANCE INSPECTION

## Purpose

This addendum responds to peer-review concerns about center-level replication.
It prospectively defines an extension of the fully frozen source-selected U-Net
and post-hoc review-prioritization protocol to three previously untouched FeTS
target sites.

## Target-site selection rule

Eligible sites were FeTS sites that:

1. had no target-site model, per-case prediction output, or reliability result
   in the project at the time of this freeze;
2. were not source-development Sites 16 or 21; and
3. were not previously evaluated Sites 1, 18, 20, or 4.

Eligible sites were ranked only by publicly recorded case count. The three
largest were selected before any target performance was generated:

- Site 13: 35 cases
- Site 6: 34 cases
- Site 5: 22 cases

No segmentation, entropy, calibration, or review-policy result from these sites
was inspected when selecting them.

## Frozen training and evaluation protocol

- Architecture: plain 3D U-Net, 4 input channels and 4 output classes,
  base filters 32.
- Training: 100 epochs; 128 x 128 x 128 patches; 50% tumor-centered sampling;
  250 steps/epoch; batch size 2; mixed precision.
- Objective: 0.5 soft Dice + 0.5 cross-entropy.
- Optimizer: Adam, learning rate 1e-4, weight decay 1e-5.
- Seed: 20260722.
- Checkpoint selection: best mean class-index Dice on source-validation Sites
  16 and 21 only. The target site is excluded from training and checkpoint
  selection and is loaded once for final inference.
- Risk: mean normalized predictive entropy in the predicted whole-tumor
  neighborhood dilated by two voxels.
- Empty-prediction sentinel: predicted whole-tumor volume equal to zero.
- Review policy: sentinels first, then highest continuous risks to a total
  budget of ceil(0.20 x N), with overflow reported if applicable.
- Descriptive thresholds: fold-specific Q33/Q66 estimated from source-validation
  Sites 16 and 21 only.
- Continuous associations exclude sentinel cases; policy endpoints include all
  cases.

## Frozen outcomes and reporting

- Segmentation: WT, TC, ET and nested-region mean Dice.
- Continuous ranking: Pearson and Spearman association with class-index error;
  cross-metric Spearman association with nested-region error; AUC for the
  site-relative lowest quintile.
- Policy: lowest-quintile capture, complete confusion matrix, sensitivity,
  specificity, PPV and NPV with exact 95% intervals.
- Post-hoc sensitivity endpoints retained without re-selection: nested-region
  Dice below 0.60, TC/ET Dice below 0.60, and false-negative volume at least
  5 mL.
- All three sites will be reported regardless of direction or significance.

## Interpretation boundary

This extension provides prospectively frozen center-level replication for the
current revision. It does not make the earlier Sites 1, 18, or 20 confirmatory,
does not independently validate the sentinel unless an empty prediction occurs,
and does not establish clinical safety or full 23-site generalizability.

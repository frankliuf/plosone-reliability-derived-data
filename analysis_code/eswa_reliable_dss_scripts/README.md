# ESWA Reliable DSS Code

This is the independent code entry point for the ESWA work line.

It does not own model training code. Training checkpoints still come from the appropriate execution work line, currently:

- Paper 1 checkpoint source: `C:\liuf\experiments\flagship_dg\ablation_A_site1_20260524_2359`

This directory owns only ESWA-specific post-processing and decision-support evaluation code.

## Local Layout

- Code entry: `D:\paper4\code_eswa_reliable_dss`
- Shared implementation dependency: `D:\paper4\code_shared`
- ESWA local experiment output: `D:\paper4\experiments\eswa_reliable_dss`

## Server Layout

Recommended:

- Code entry: `C:\liuf\code\eswa_reliable_dss`
- Shared implementation dependency: `C:\liuf\code\code_shared`
- ESWA experiment output: `C:\liuf\experiments\eswa_reliable_dss`

## Scripts

### `scripts/eval_entropy_risk.py`

Evaluates normalized predictive entropy as a risk signal:

- voxel uncertainty: normalized softmax entropy
- case risk: top 5% entropy in predicted tumor neighborhood
- risk thresholds: Q33/Q66 estimated from non-held-out source cases
- expert-review policy: top 20% highest-risk target cases

This script requires `--code-root` so it can import the shared model/data code explicitly.

## Do Not Mix

Do not save ESWA post-processing outputs under:

- `experiments/flagship_dg`
- `papers/paper1_dtcwt_bottleneck`
- `papers/paper2_uncertainty_tta`

Instead, save outputs under:

- `experiments/eswa_reliable_dss` locally
- `C:\liuf\experiments\eswa_reliable_dss` on the server

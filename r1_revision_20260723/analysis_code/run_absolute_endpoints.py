#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fix 3 (expert review R3-1): prespecified absolute segmentation-failure criteria.

Endpoints (prespecified, non-clinical wording):
  A) region mean Dice < T, T in {0.60, 0.65, 0.70, 0.75}
  B) false-negative volume >= V mL, V in {1, 2, 5, 10}  (1 voxel = 1 mm^3,
     verified in preprocess.py TARGET_SPACING)

For each endpoint and site: prevalence, top-20% review policy
sensitivity / specificity / PPV / NPV (review flag as the test, failure as
the condition), and Fisher exact p. Site-relative lowest-quintile endpoint
retained for comparison.

Output: statistical_outputs_extended/V2_absolute_failure_endpoints.csv
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
REV = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721"
OUT = REV / "statistical_outputs_extended"
SITES = (1, 18, 20)
DICE_THRESHOLDS = (0.60, 0.65, 0.70, 0.75)
FN_ML_THRESHOLDS = (1, 2, 5, 10)


def policy_metrics(df, is_fail):
    n = len(df)
    k = max(1, int(math.ceil(n * 0.20)))
    flagged = pd.Series(False, index=df.index)
    flagged.loc[df["risk_k20"].nlargest(k).index] = True
    tp = int((flagged & is_fail).sum())
    fp = int((flagged & ~is_fail).sum())
    fn = int((~flagged & is_fail).sum())
    tn = int((~flagged & ~is_fail).sum())
    sens = tp / (tp + fn) if tp + fn else math.nan
    spec = tn / (tn + fp) if tn + fp else math.nan
    ppv = tp / (tp + fp) if tp + fp else math.nan
    npv = tn / (tn + fn) if tn + fn else math.nan
    fisher_p = float(stats.fisher_exact([[tp, fp], [fn, tn]])[1]) if min(tp, fp, fn, tn) >= 0 else math.nan
    return {"failures": tp + fn, "prevalence": (tp + fn) / n,
            "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "fisher_p": fisher_p}


def main() -> None:
    rows = []
    for site in SITES:
        df = pd.read_csv(REV / "experiment_outputs" / f"R1_UNet_site{site}_eval" / "entropy_risk_per_case.csv")
        thr = df["dice_mean"].quantile(0.20)
        m = policy_metrics(df, df["dice_mean"] <= thr)
        rows.append({"site": site, "endpoint": f"site-relative lowest-quintile (Dice<={thr:.3f})", **m})
        for t in DICE_THRESHOLDS:
            m = policy_metrics(df, df["dice_nested_mean"] < t)
            rows.append({"site": site, "endpoint": f"region Dice < {t:.2f}", **m})
        for v in FN_ML_THRESHOLDS:
            m = policy_metrics(df, df["fn_voxels"] >= v * 1000)
            rows.append({"site": site, "endpoint": f"FN volume >= {v} mL", **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "V2_absolute_failure_endpoints.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

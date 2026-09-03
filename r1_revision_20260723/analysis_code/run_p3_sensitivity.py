#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
P3: unified sensitivity analyses on the frozen protocol (no re-selection).

1. Review-policy confusion matrix with exact Clopper–Pearson 95% CIs
   (positive = lowest-quintile primary endpoint; region Dice < 0.60 as
   post-hoc sensitivity endpoint). Fisher exact kept as secondary.
2. Cross-metric sensitivity: Spearman risk vs 1 - nested Dice with
   bootstrap 95% CI; capture of the NESTED-defined lowest quintile by the
   fixed risk ranking/budget (no re-selection).
3. Prediction-volume sensitivity: near-empty cases (0 < pred_vol < 1000 vx)
   per site — count, risk ranks, and whether the continuous risk signal
   catches them; sentinel covers fully-empty only (documented gap).

Outputs: statistical_outputs_extended/U3_confusion_matrix.csv,
         U4_cross_metric_sensitivity.csv, U5_pred_volume_sensitivity.csv
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "statistical_outputs"
SITES = (1, 18, 20, 4)
RNG = np.random.default_rng(20260802)
B = 5000


def cp_ci(k: int, n: int) -> tuple[float, float]:
    ci = stats.binomtest(int(k), int(n)).proportion_ci(method="exact")
    return float(ci.low), float(ci.high)


def confusion(df: pd.DataFrame, site: int, endpoint: str, is_fail: np.ndarray) -> dict:
    review = df["review_flag"].to_numpy(dtype=bool)
    tp = int((review & is_fail).sum())
    fp = int((review & ~is_fail).sum())
    fn = int((~review & is_fail).sum())
    tn = int((~review & ~is_fail).sum())
    sens, sens_ci = (tp / (tp + fn), cp_ci(tp, tp + fn)) if tp + fn else (math.nan, (math.nan, math.nan))
    spec, spec_ci = (tn / (tn + fp), cp_ci(tn, tn + fp)) if tn + fp else (math.nan, (math.nan, math.nan))
    ppv, ppv_ci = (tp / (tp + fp), cp_ci(tp, tp + fp)) if tp + fp else (math.nan, (math.nan, math.nan))
    npv, npv_ci = (tn / (tn + fn), cp_ci(tn, tn + fn)) if tn + fn else (math.nan, (math.nan, math.nan))
    fisher_p = float(stats.fisher_exact([[tp, fp], [fn, tn]])[1])
    return {"site": site, "endpoint": endpoint, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": sens, "sens_ci": f"[{sens_ci[0]:.3f}, {sens_ci[1]:.3f}]",
            "specificity": spec, "spec_ci": f"[{spec_ci[0]:.3f}, {spec_ci[1]:.3f}]",
            "ppv": ppv, "ppv_ci": f"[{ppv_ci[0]:.3f}, {ppv_ci[1]:.3f}]",
            "npv": npv, "npv_ci": f"[{npv_ci[0]:.3f}, {npv_ci[1]:.3f}]",
            "review_fraction": float(review.mean()), "fisher_p": fisher_p}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cm_rows, xmetric_rows, vol_rows = [], [], []
    for site in SITES:
        df = pd.read_csv(PKG / "derived_data" / "unified" / f"unified_per_case_site{site}.csv")
        # 1) confusion matrix
        thr20 = df["dice_mean"].quantile(0.20)
        cm_rows.append(confusion(df, site, f"lowest-quintile class-index Dice (primary)", (df["dice_mean"] <= thr20).to_numpy()))
        cm_rows.append(confusion(df, site, "region Dice < 0.60 (post-hoc sensitivity)", (df["dice_nested_mean"] < 0.60).to_numpy()))

        # 2) cross-metric: risk vs 1 - nested Dice (scorables only)
        mask = np.isfinite(df["risk_score"].to_numpy(dtype=float)) & (~df["sentinel_flag"].to_numpy(dtype=bool))
        risk = df["risk_score"].to_numpy(dtype=float)[mask]
        err_nested = 1.0 - df["dice_nested_mean"].to_numpy(dtype=float)[mask]
        rho, p = stats.spearmanr(risk, err_nested)
        n = len(risk)
        boot = [stats.spearmanr(risk[i], err_nested[i])[0] for i in RNG.integers(0, n, (B, n))]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        # nested-defined lowest quintile, FIXED ranking/budget
        thr_nested = df["dice_nested_mean"].quantile(0.20)
        cm2 = confusion(df, site, "lowest-quintile NESTED Dice (fixed ranking)", (df["dice_nested_mean"] <= thr_nested).to_numpy())
        xmetric_rows.append({"site": site, "spearman_risk_vs_1_minus_nested": rho,
                             "spearman_p": p, "ci": f"[{lo:.3f}, {hi:.3f}]",
                             "n_scorable": n,
                             "nested_quintile_capture": cm2["sensitivity"],
                             "capture_fisher_p": cm2["fisher_p"]})

        # 3) pred-volume sensitivity
        near = df[(df["pred_tumor_volume"] > 0) & (df["pred_tumor_volume"] < 1000)]
        for _, r in near.iterrows():
            vol_rows.append({"site": site, "case_id": r["case_id"],
                             "pred_vol": int(r["pred_tumor_volume"]),
                             "gt_vol": int(r["gt_tumor_volume"]),
                             "risk_rank": r["risk_rank"], "review_flag": bool(r["review_flag"]),
                             "note": "caught by continuous risk" if r["review_flag"] else "MISSED (sentinel gap: tau=0)"})
        vol_rows.append({"site": site, "case_id": "--summary--",
                         "pred_vol": int((df["pred_tumor_volume"] == 0).sum()),
                         "gt_vol": "", "risk_rank": "",
                         "review_flag": int((df["pred_tumor_volume"] == 0).sum()),
                         "note": f"empty preds (sentinel-covered); near-empty(1-999vx): {len(near)}"})

    pd.DataFrame(cm_rows).to_csv(OUT / "U3_confusion_matrix.csv", index=False)
    pd.DataFrame(xmetric_rows).to_csv(OUT / "U4_cross_metric_sensitivity.csv", index=False)
    pd.DataFrame(vol_rows).to_csv(OUT / "U5_pred_volume_sensitivity.csv", index=False)
    print(pd.DataFrame(cm_rows).to_string(index=False))
    print(pd.DataFrame(xmetric_rows).to_string(index=False))
    print(pd.DataFrame(vol_rows).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phase 1.1 analysis (R1 edition): single-pass entropy risk vs 8-pass flip-TTA
risk on the leak-free R1 UNet (T10).

Output: statistical_outputs_extended/T10_tta_comparison.csv (+ printed table).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
REV = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721"
OUT = REV / "statistical_outputs_extended"
SITES = (1, 18)


def auc_score(scores, is_positive):
    ranks = stats.rankdata(scores)
    n_pos = int(is_positive.sum())
    n_neg = len(scores) - n_pos
    return float((ranks[is_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def coverage(df, score_col, k=0.20):
    n = len(df)
    k_n = max(1, int(math.ceil(n * k)))
    flagged = set(df.sort_values(score_col, ascending=False)["case_id"].head(k_n))
    thr = df["dice_mean"].quantile(0.20)
    fails = set(df.loc[df["dice_mean"] <= thr, "case_id"])
    return len(flagged & fails) / len(fails)


def row_for(df, site, label, score_col, seconds_col=None):
    score = df[score_col].to_numpy()
    err = 1.0 - df["dice_mean"].to_numpy()
    r, p = stats.pearsonr(score, err)
    rho, sp = stats.spearmanr(score, err)
    is_fail = (df["dice_mean"] <= df["dice_mean"].quantile(0.20)).to_numpy()
    sec = float(df[seconds_col].median()) if seconds_col else math.nan
    return {"site": site, "score": label, "n": len(df),
            "pearson_r": float(r), "pearson_p": float(p), "spearman_rho": float(rho),
            "auc_bottom20": auc_score(score, is_fail),
            "top20_coverage": coverage(df, score_col),
            "median_seconds_per_case": sec}


def main() -> None:
    rows = []
    for site in SITES:
        single = pd.read_csv(REV / "experiment_outputs" / f"R1_UNet_site{site}_eval" / "entropy_risk_per_case.csv")
        tta = pd.read_csv(REV / "experiment_outputs" / f"R1_UNet_site{site}_tta" / "tta_uncertainty_per_case.csv")
        rows.append(row_for(single, site, "single-pass k=5%", "risk_score", "seconds"))
        rows.append(row_for(single, site, "single-pass k=20% (primary)", "risk_k20", "seconds"))
        m = tta.merge(single[["case_id", "dice_mean"]], on="case_id")
        rows.append(row_for(m, site, "TTA-8x k=5%", "risk_tta_k05", "tta_seconds"))
        rows.append(row_for(m, site, "TTA-8x k=20%", "risk_tta_k20", "tta_seconds"))
        single_med = float(single["seconds"].median())
        tta_med = float(m["tta_seconds"].median())
        rows.append({"site": site, "score": "cost ratio TTA/single", "n": len(m),
                     "pearson_r": math.nan, "pearson_p": math.nan, "spearman_rho": math.nan,
                     "auc_bottom20": math.nan, "top20_coverage": math.nan,
                     "median_seconds_per_case": tta_med / max(single_med, 1e-9)})
        rows.append({"site": site, "score": "TTA mean-pred Dice vs single (delta)",
                     "n": len(m),
                     "pearson_r": float(m["tta_dice_mean"].mean() - m["dice_mean"].mean()),
                     "pearson_p": math.nan, "spearman_rho": math.nan,
                     "auc_bottom20": math.nan, "top20_coverage": math.nan,
                     "median_seconds_per_case": math.nan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "T10_tta_comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

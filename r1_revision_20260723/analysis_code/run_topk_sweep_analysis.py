#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analysis for the top-k aggregation sweep (hypothesis test H1).

Reads topk_sweep_per_case.csv for each swept site and computes, per
aggregation fraction k: Pearson r (risk vs 1-Dice), AUC for identifying the
lowest-Dice 20% cases, and top-20% review coverage. Writes
T8_topk_aggregation_sweep.csv.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
REV_OUT = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "experiment_outputs"
OUT = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "statistical_outputs_extended"

SITES = {1: "topk_sweep_site1", 18: "topk_sweep_site18"}
K_COLS = ["risk_k0.01", "risk_k0.025", "risk_k0.05", "risk_k0.1", "risk_k0.2", "risk_k1",
          "entropy_mean_volume"]


def auc_score(scores: np.ndarray, is_positive: np.ndarray) -> float:
    ranks = stats.rankdata(scores)
    n_pos = int(is_positive.sum())
    n_neg = len(scores) - n_pos
    return float((ranks[is_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    rows = []
    for site, folder in SITES.items():
        df = pd.read_csv(REV_OUT / folder / "topk_sweep_per_case.csv")
        err = (1.0 - df["dice_mean"]).to_numpy()
        is_fail = (df["dice_mean"] <= df["dice_mean"].quantile(0.20)).to_numpy()
        for col in K_COLS:
            score = df[col].to_numpy()
            r, p = stats.pearsonr(score, err)
            rho, _ = stats.spearmanr(score, err)
            auc = auc_score(score, is_fail)
            k_n = max(1, int(math.ceil(len(df) * 0.20)))
            flagged = set(df.sort_values(col, ascending=False)["case_id"].head(k_n))
            failures = set(df.loc[is_fail, "case_id"])
            cov = len(flagged & failures) / len(failures)
            rows.append({"site": site, "score": col.replace("risk_k", "top-"),
                         "pearson_r": float(r), "pearson_p": float(p),
                         "spearman_rho": float(rho), "auc_bottom20": auc,
                         "top20_coverage": cov})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "T8_topk_aggregation_sweep.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

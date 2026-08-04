#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R1 (leak-free retrain) statistics + old-vs-new comparison.

Produces, under statistical_outputs_extended/:
  R1_T1_segmentation.csv          — nested metrics for the R1 UNet runs
  R1_T3_risk_analysis.csv         — risk-error stats at k=5% and k=20%
  R1_T6_old_vs_new.csv            — R1 (leak-free) vs archived (leaked) deltas
  R1_summary.md                   — narrative summary with the key conclusions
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

R1_RUNS = {1: "R1_UNet_site1_eval", 18: "R1_UNet_site18_eval", 20: "R1_UNet_site20_eval"}
OLD_C = {1: "C_site1_revision", 18: "C_site18_revision", 20: "C_site20_revision"}
OLD_UNET18 = "UNet_site18_revision"


def auc(scores, is_pos):
    ranks = stats.rankdata(scores)
    n_pos = int(is_pos.sum())
    n_neg = len(scores) - n_pos
    return float((ranks[is_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def coverage(df, col, k=0.20):
    n = len(df)
    k_n = max(1, int(math.ceil(n * k)))
    flagged = set(df.sort_values(col, ascending=False)["case_id"].head(k_n))
    thr = df["dice_mean"].quantile(0.20)
    fails = set(df.loc[df["dice_mean"] <= thr, "case_id"])
    cov = len(flagged & fails) / len(fails)
    table = [[len(flagged & fails), len(fails) - len(flagged & fails)],
             [k_n - len(flagged & fails), n - k_n - (len(fails) - len(flagged & fails))]]
    return cov, float(stats.fisher_exact(table)[1])


def risk_row(df, site, model, col):
    r, p = stats.pearsonr(df[col], 1 - df["dice_mean"])
    rho, sp = stats.spearmanr(df[col], 1 - df["dice_mean"])
    is_fail = (df["dice_mean"] <= df["dice_mean"].quantile(0.20)).to_numpy()
    cov, fp = coverage(df, col)
    return {"site": site, "model": model, "score": col, "n": len(df),
            "pearson_r": r, "pearson_p": p, "spearman_rho": rho,
            "auc_bottom20": auc(df[col].to_numpy(), is_fail),
            "top20_coverage": cov, "fisher_p": fp}


def main() -> None:
    t1, t3, t6 = [], [], []
    lines = ["# R1 (leak-free) vs archived (leaked) summary", ""]

    for site in (1, 18, 20):
        df = pd.read_csv(REV / "experiment_outputs" / R1_RUNS[site] / "entropy_risk_per_case.csv")
        old = pd.read_csv(REV / "experiment_outputs" / OLD_C[site] / "entropy_risk_per_case.csv")
        t1.append({"site": site, "n": len(df),
                   "WT Dice": f"{df['dice_WT'].mean():.4f} ± {df['dice_WT'].std(ddof=1):.4f}",
                   "TC Dice": f"{df['dice_TC'].mean():.4f} ± {df['dice_TC'].std(ddof=1):.4f}",
                   "ET Dice": f"{df['dice_ET'].mean():.4f} ± {df['dice_ET'].std(ddof=1):.4f}",
                   "Region Dice": f"{df['dice_nested_mean'].mean():.4f} ± {df['dice_nested_mean'].std(ddof=1):.4f}",
                   "class-index Dice": f"{df['dice_mean'].mean():.4f} ± {df['dice_mean'].std(ddof=1):.4f}"})
        for col in ("risk_score", "risk_k20"):
            t3.append(risk_row(df, site, "R1_UNet", col))
        # old-vs-new deltas on shared protocol values
        d_nested = df["dice_nested_mean"].mean() - old["dice_nested_mean"].mean()
        t6.append({"site": site, "metric": "nested region Dice (mean)",
                   "R1_leakfree": df["dice_nested_mean"].mean(),
                   "archived_leaked_ModeC": old["dice_nested_mean"].mean(),
                   "delta": d_nested})
        r_new = stats.pearsonr(df["risk_k20"], 1 - df["dice_mean"])[0]
        sweep_path = REV / "experiment_outputs" / f"topk_sweep_site{site}" / "topk_sweep_per_case.csv"
        if sweep_path.exists():
            sw = pd.read_csv(sweep_path)
            r_old20 = stats.pearsonr(sw["risk_k0.2"], 1 - sw["dice_mean"])[0]
            t6.append({"site": site, "metric": "Pearson r @ k=20%",
                       "R1_leakfree": r_new, "archived_leaked_ModeC": r_old20,
                       "delta": r_new - r_old20})
        t6.append({"site": site, "metric": "Pearson r @ k=5%",
                   "R1_leakfree": stats.pearsonr(df["risk_score"], 1 - df["dice_mean"])[0],
                   "archived_leaked_ModeC": stats.pearsonr(old["risk_score"], 1 - old["dice_mean"])[0],
                   "delta": stats.pearsonr(df["risk_score"], 1 - df["dice_mean"])[0]
                            - stats.pearsonr(old["risk_score"], 1 - old["dice_mean"])[0]})

    # old UNet (leaked) on site 18 vs R1 UNet
    old_u = pd.read_csv(REV / "experiment_outputs" / OLD_UNET18 / "entropy_risk_per_case.csv")
    df18 = pd.read_csv(REV / "experiment_outputs" / R1_RUNS[18] / "entropy_risk_per_case.csv")
    t6.append({"site": 18, "metric": "Pearson r @ k=5% (UNet)",
               "R1_leakfree": stats.pearsonr(df18["risk_score"], 1 - df18["dice_mean"])[0],
               "archived_leaked_ModeC": stats.pearsonr(old_u["risk_score"], 1 - old_u["dice_mean"])[0],
               "delta": stats.pearsonr(df18["risk_score"], 1 - df18["dice_mean"])[0]
                        - stats.pearsonr(old_u["risk_score"], 1 - old_u["dice_mean"])[0]})

    pd.DataFrame(t1).to_csv(OUT / "R1_T1_segmentation.csv", index=False)
    pd.DataFrame(t3).to_csv(OUT / "R1_T3_risk_analysis.csv", index=False)
    pd.DataFrame(t6).to_csv(OUT / "R1_T6_old_vs_new.csv", index=False)

    lines += ["## R1 segmentation (UNet, leak-free)", "", pd.DataFrame(t1).to_markdown(index=False), "",
              "## R1 risk analysis", "", pd.DataFrame(t3).to_markdown(index=False), "",
              "## Old (leaked) vs new (leak-free)", "", pd.DataFrame(t6).to_markdown(index=False), ""]
    (OUT / "R1_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(pd.DataFrame(t6).to_string(index=False))
    print("[OK] ->", OUT)


if __name__ == "__main__":
    main()

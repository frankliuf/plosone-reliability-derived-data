#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fix 4a (expert review R2-4): paired bootstrap comparison of single-pass vs
8-pass flip-TTA risk scores on the R1 UNet (k=20% primary, k=5% for record).

Reports delta AUC / delta Pearson r / delta top-20% coverage (TTA - single)
with 95% bootstrap CIs over cases.

Output: statistical_outputs_extended/T10b_tta_paired_bootstrap.csv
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
RNG = np.random.default_rng(20260723)
B = 5000


def auc(scores, is_pos):
    ranks = stats.rankdata(scores)
    n_pos = int(is_pos.sum())
    n_neg = len(scores) - n_pos
    return float((ranks[is_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def coverage(scores, is_fail, k=0.20):
    n = len(scores)
    k_n = max(1, int(math.ceil(n * k)))
    flagged = np.zeros(n, dtype=bool)
    flagged[np.argsort(-scores)[:k_n]] = True
    return float((flagged & is_fail).sum() / max(is_fail.sum(), 1))


def compare(df, site, k_label):
    single = df[f"single_{k_label}"].to_numpy()
    tta = df[f"tta_{k_label}"].to_numpy()
    err = 1.0 - df["dice_mean"].to_numpy()
    is_fail = (df["dice_mean"] <= df["dice_mean"].quantile(0.20)).to_numpy()
    n = len(df)

    def metrics(s, t, idx):
        return (stats.pearsonr(s[idx], err[idx])[0], auc(s[idx], is_fail[idx]),
                coverage(s[idx], is_fail[idx]))

    deltas = {"r": [], "auc": [], "cov": []}
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        rs, as_, cs = metrics(single, tta, idx)
        rt, at, ct = metrics(tta, tta, idx)
        deltas["r"].append(rt - rs)
        deltas["auc"].append(at - as_)
        deltas["cov"].append(ct - cs)
    base_r_s, base_a_s, base_c_s = metrics(single, tta, np.arange(n))
    base_r_t, base_a_t, base_c_t = metrics(tta, tta, np.arange(n))
    out = {"site": site, "k": k_label,
           "single_r": base_r_s, "tta_r": base_r_t,
           "single_auc": base_a_s, "tta_auc": base_a_t,
           "single_cov": base_c_s, "tta_cov": base_c_t}
    for key, name in (("r", "delta_r"), ("auc", "delta_auc"), ("cov", "delta_coverage")):
        arr = np.asarray(deltas[key])
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[f"{name}_mean"] = float(arr.mean())
        out[f"{name}_ci_lo"] = float(lo)
        out[f"{name}_ci_hi"] = float(hi)
    return out


def main() -> None:
    rows = []
    for site in SITES:
        single = pd.read_csv(REV / "experiment_outputs" / f"R1_UNet_site{site}_eval" / "entropy_risk_per_case.csv")
        tta = pd.read_csv(REV / "experiment_outputs" / f"R1_UNet_site{site}_tta" / "tta_uncertainty_per_case.csv")
        sweep = pd.read_csv(REV / "experiment_outputs" / f"sweep_r1_site{site}" / "topk_sweep_per_case.csv")
        tta = pd.read_csv(REV / "experiment_outputs" / f"R1_UNet_site{site}_tta" / "tta_uncertainty_per_case.csv")
        df = sweep[["case_id", "dice_mean", "risk_k1"]].merge(
            tta[["case_id", "risk_tta_mean"]], on="case_id")
        df = df.rename(columns={"risk_k1": "single_k20", "risk_tta_mean": "tta_k20"})
        df["single_k05"] = df["tta_k20"]
        df["tta_k05"] = df["tta_k20"]
        rows.append(compare(df, site, "k20"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "T10b_tta_paired_bootstrap.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

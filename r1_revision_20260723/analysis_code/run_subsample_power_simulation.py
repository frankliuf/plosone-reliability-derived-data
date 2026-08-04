#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Hypothesis test H2: Site 20 null result is expected under small n.

If the underlying case-level risk-error coupling on Site 20 were as strong as
on the large sites, would an n = 33 study still detect it? We resample n = 33
cases without replacement from the Site 1 / Site 18 Mode C per-case data and
recompute the Pearson/Spearman correlation each time.

Outputs T9_subsample_power_simulation.csv and prints a summary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
REV_OUT = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "experiment_outputs"
OUT = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "statistical_outputs_extended"

RNG = np.random.default_rng(20260721)
B = 20000
N_SUB = 33


def simulate(run: str) -> dict:
    df = pd.read_csv(REV_OUT / f"{run}_revision" / "entropy_risk_per_case.csv")
    risk = df["risk_score"].to_numpy()
    err = 1.0 - df["dice_mean"].to_numpy()
    n = len(risk)
    r_full = float(stats.pearsonr(risk, err)[0])
    rho_full = float(stats.spearmanr(risk, err)[0])

    r_sub = np.empty(B)
    p_sub = np.empty(B)
    for b in range(B):
        idx = RNG.choice(n, N_SUB, replace=False)
        r, p = stats.pearsonr(risk[idx], err[idx])
        r_sub[b] = r
        p_sub[b] = p

    frac_nonsig = float((p_sub > 0.05).mean())
    frac_negative = float((r_sub < 0).mean())
    lo, hi = np.percentile(r_sub, [25, 75])
    return {
        "source_run": run, "n_full": n, "n_sub": N_SUB, "B": B,
        "r_full": r_full, "rho_full": rho_full,
        "r_sub_median": float(np.median(r_sub)),
        "r_sub_iqr_lo": float(lo), "r_sub_iqr_hi": float(hi),
        "frac_p_gt_0.05": frac_nonsig,
        "frac_r_negative": frac_negative,
    }


def main() -> None:
    rows = [simulate("C_site1"), simulate("C_site18")]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "T9_subsample_power_simulation.csv", index=False)
    print(df.to_string(index=False))
    print()
    for row in rows:
        print(f"Site {row['source_run'].split('_site')[1]}: even if the true coupling were the large-site "
              f"value (r = {row['r_full']:.3f}), an n = 33 subsample is non-significant "
              f"{row['frac_p_gt_0.05'] * 100:.1f}% of the time and flips sign "
              f"{row['frac_r_negative'] * 100:.1f}% of the time.")


if __name__ == "__main__":
    main()

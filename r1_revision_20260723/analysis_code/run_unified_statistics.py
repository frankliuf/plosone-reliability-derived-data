#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
B2/B3/B9: unified statistics from the unified per-case files (single input,
single risk definition: risk_score = neighborhood mean).

Per site:
  - continuous stats on scorable (non-sentinel) cases: Pearson/Spearman with
    bootstrap 95% CI, risk AUC for lowest-quintile, exclusion count;
  - policy stats on ALL cases with the frozen composite review flag:
    site-relative lowest-quintile endpoint + post-hoc sensitivity endpoints
    (region Dice thresholds, FN volume thresholds): sensitivity/specificity/
    PPV/NPV/enrichment/Fisher;
  - descriptive strata (source terciles) + KW test;
  - sentinel report: count, identities, sentinel-only failures caught.

Outputs: statistical_outputs_extended/U1_unified_risk_stats.csv,
         U2_unified_policy_endpoints.csv, U_summary.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "analysis_code"))
import rads_protocol as rp  # noqa: E402

OUT = PKG / "statistical_outputs"
SITES = (1, 18, 20, 4)
DICE_T = (0.60, 0.65, 0.70, 0.75)
FN_ML = (1, 2, 5, 10)
RNG = np.random.default_rng(20260725)
B = 5000


def boot_ci(vals):
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def auc(scores, is_pos):
    ranks = stats.rankdata(scores)
    n_pos, n_neg = int(is_pos.sum()), len(scores) - int(is_pos.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[is_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t1, t2, lines = [], [], ["# Unified R1 statistics (post-sentinel)", ""]
    for site in SITES:
        df = pd.read_csv(PKG / "derived_data" / "unified" / f"unified_per_case_site{site}.csv")
        sent = df["sentinel_flag"].astype(bool).to_numpy()
        review = df["review_flag"].astype(bool).to_numpy()
        actual_frac = float(review.mean())
        mask = rp.scorable_mask(df["risk_score"], df["sentinel_flag"])
        risk = df["risk_score"].to_numpy(dtype=float)
        err = 1.0 - df["dice_mean"].to_numpy(dtype=float)
        n_excl = int((~mask).sum())

        # ---- continuous stats on scorables
        r_, e_ = risk[mask], err[mask]
        pr, pp = stats.pearsonr(r_, e_)
        sr, sp = stats.spearmanr(r_, e_)
        is_fail = (df["dice_mean"] <= df["dice_mean"].quantile(0.20)).to_numpy()[mask]
        auc_v = auc(r_, is_fail)
        n = len(r_)
        idx = RNG.integers(0, n, (B, n))
        pr_ci = boot_ci([stats.pearsonr(r_[ix], e_[ix])[0] for ix in idx])
        auc_ci = boot_ci([auc(r_[ix], is_fail[ix]) for ix in idx])
        t1.append({"site": site, "n_scorable": n, "excluded_sentinel": n_excl,
                   "pearson_r": pr, "pearson_p": pp, "pearson_ci": f"[{pr_ci[0]:.3f}, {pr_ci[1]:.3f}]",
                   "spearman_rho": sr, "spearman_p": sp,
                   "auc_bottom20": auc_v, "auc_ci": f"[{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]"})

        # ---- policy endpoints on all cases
        thr20 = df["dice_mean"].quantile(0.20)
        endpoints = [(f"site-relative lowest-quintile (Dice<={thr20:.3f})",
                      (df["dice_mean"] <= thr20).to_numpy())]
        for t in DICE_T:
            endpoints.append((f"region Dice < {t:.2f} (post-hoc sensitivity)",
                              (df["dice_nested_mean"] < t).to_numpy()))
        for v in FN_ML:
            endpoints.append((f"FN volume >= {v} mL (post-hoc sensitivity)",
                              (df["fn_voxels"] >= v * 1000).to_numpy()))
        for name, is_fail_all in endpoints:
            m = rp.policy_metrics(review, is_fail_all, actual_frac)
            fisher_p = float(stats.fisher_exact([[m["tp"], m["fp"]], [m["fn"], m["tn"]]])[1])
            t2.append({"site": site, "endpoint": name,
                       "failures": m["tp"] + m["fn"],
                       "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                       "ppv": m["ppv"], "npv": m["npv"], "enrichment": m["enrichment"],
                       "fisher_p": fisher_p})

        # ---- descriptive strata + KW (source-derived frozen thresholds)
        thr = json.loads((PKG / "derived_data" / "thresholds_frozen" / f"risk_thresholds_fold{site}.json").read_text(encoding="utf-8"))
        q33, q66 = thr["q33"], thr["q66"]
        g = pd.cut(pd.Series(risk), [-np.inf, q33, q66, np.inf], labels=["low", "medium", "high"])
        groups = [df.loc[(g == x) & mask, "dice_mean"] for x in ("low", "medium", "high")]
        kw = stats.kruskal(*groups)
        site_heading = f"Site {site}" + (" (post-freeze confirmation)" if site == 4 else "")
        lines += [f"## {site_heading}",
                  f"- scorable {mask.sum()}/{len(df)} (excluded sentinel {n_excl}); "
                  f"Pearson r={pr:.3f} (p={pp:.1e}), AUC={auc_v:.3f}, KW p={kw.pvalue:.1e}",
                  f"- strata dice (low/med/high): " +
                  " / ".join(f"{x.mean():.3f} (n={len(x)})" for x in groups), ""]

        # ---- sentinel report
        sents = df[df["sentinel_flag"]]
        sentinel_fail = int((sents["dice_mean"] <= thr20).sum())
        lines += [f"- sentinel: {len(sents)} cases {sents['case_id'].tolist()}; "
                  f"{sentinel_fail} of them also in lowest-quintile; "
                  f"all included in review (overflow={int(review.sum()) > math.ceil(0.2 * len(df))})", ""]

    pd.DataFrame(t1).to_csv(OUT / "U1_unified_risk_stats.csv", index=False)
    pd.DataFrame(t2).to_csv(OUT / "U2_unified_policy_endpoints.csv", index=False)
    (OUT / "U_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(pd.DataFrame(t1).to_string(index=False))
    print(pd.DataFrame(t2).head(12).to_string(index=False))


if __name__ == "__main__":
    main()

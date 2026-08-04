#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Voxel-level localization controls (expert-review R2-1 fix, step 2).

For each site, on the stored neighborhood voxels:
  1. Error-detection AUPRC per method: entropy, 1-maxprob, margin,
     boundary distance, and random (error prevalence).
  2. Permutation test: random 20% voxel sets vs observed top-20% entropy set.
  3. Distance-matched control: random sets with the same distance-to-boundary
     profile as the high-entropy set — the geometry-confound control.
Output: statistical_outputs_extended/V1_localization_controls.csv + .md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
REV = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721"
OUT = REV / "statistical_outputs_extended"
SITES = (1, 18, 20)
RNG = np.random.default_rng(20260723)
N_PERM = 200
N_BINS = 10


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based average precision; random baseline = prevalence."""
    n_pos = int(y_true.sum())
    if n_pos == 0 or len(y_true) == 0:
        return np.nan
    order = np.argsort(-score, kind="mergesort")
    tp = y_true[order].astype(np.float64).cumsum()
    precision = tp / np.arange(1, len(y_true) + 1)
    return float((precision * y_true[order]).sum() / n_pos)


def load_site(site: int):
    z = np.load(REV / "experiment_outputs" / f"voxel_site{site}" / f"voxels_site{site}.npz")
    return z["case_offsets"], {k: z[k] for k in ("entropy", "maxprob", "margin", "dist", "error", "fn")}


def analyze_site(site: int) -> list[dict]:
    offsets, v = load_site(site)
    rows = []
    methods = {
        "entropy": lambda d: d["entropy"],
        "1-maxprob": lambda d: 1.0 - d["maxprob"],
        "margin": lambda d: 1.0 - d["margin"],
        "boundary_distance": lambda d: -d["dist"],
    }
    ap_per_method = {m: [] for m in methods}
    perm_p = []
    match_ratio = []
    prevalences = []

    for i in range(len(offsets) - 1):
        s, e = offsets[i], offsets[i + 1]
        d = {k: arr[s:e] for k, arr in v.items()}
        y = d["error"].astype(bool)
        if y.sum() < 10 or len(y) < 100:
            continue
        prevalences.append(float(y.mean()))
        # 1) AUPRC per method
        for m, fn in methods.items():
            ap_per_method[m].append(average_precision(y, fn(d)))
        # 2) permutation test on top-20% entropy set coverage
        k = max(1, int(round(0.20 * len(y))))
        thr = np.quantile(d["entropy"], 0.80)
        obs = float(y[d["entropy"] >= thr].sum() / max(int((d["entropy"] >= thr).sum()), 1))
        rand_cov = []
        for _ in range(N_PERM):
            sel = RNG.choice(len(y), k, replace=False)
            rand_cov.append(float(y[sel].sum() / k))
        rand_cov = np.asarray(rand_cov)
        perm_p.append(float((rand_cov >= obs).mean()))
        # 3) distance-matched control
        hi = d["entropy"] >= thr
        if hi.sum() < 20:
            continue
        bins = np.quantile(d["dist"], np.linspace(0, 1, N_BINS + 1))
        bin_id = np.clip(np.digitize(d["dist"], bins[1:-1]), 0, N_BINS - 1)
        matched = np.zeros(len(y), dtype=bool)
        for b in range(N_BINS):
            need = int((hi & (bin_id == b)).sum())
            pool = np.flatnonzero((bin_id == b) & (~hi))
            if need > 0 and len(pool) > 0:
                take = min(need, len(pool))
                matched[RNG.choice(pool, take, replace=False)] = True
        cov_hi = float(y[hi].sum() / y.sum()) if y.sum() else np.nan
        cov_m = float(y[matched].sum() / y.sum()) if y.sum() and matched.sum() else np.nan
        if matched.sum() > 0:
            match_ratio.append((cov_hi, cov_m))

    # aggregate
    rows.append({"site": site, "analysis": "AUPRC_random",
                 "value": float(np.mean(prevalences)) if prevalences else np.nan,
                 "detail": "error prevalence baseline (mean over cases)"})
    for m, aps in ap_per_method.items():
        aps = np.asarray(aps, dtype=float)
        rows.append({"site": site, "analysis": f"AUPRC_{m}",
                     "value": float(np.nanmean(aps)),
                     "detail": f"mean ± sd = {np.nanmean(aps):.3f} ± {np.nanstd(aps):.3f} (n={np.isfinite(aps).sum()} cases)"})
    perm_p = np.asarray(perm_p)
    rows.append({"site": site, "analysis": "permutation_p_median",
                 "value": float(np.median(perm_p)),
                 "detail": f"median per-case permutation p (B={N_PERM}); share p<0.05: {(perm_p < 0.05).mean():.2f}"})
    if match_ratio:
        mh = np.asarray(match_ratio)
        w = stats.wilcoxon(mh[:, 0], mh[:, 1])
        rows.append({"site": site, "analysis": "distance_matched",
                     "value": float(w.pvalue),
                     "detail": f"error share: high-entropy {mh[:, 0].mean():.3f} vs distance-matched {mh[:, 1].mean():.3f} (Wilcoxon p, n={len(mh)} cases)"})
    return rows


def main() -> None:
    rows = []
    for site in SITES:
        path = REV / "experiment_outputs" / f"voxel_site{site}" / f"voxels_site{site}.npz"
        if not path.exists():
            print(f"[skip] missing {path.name}")
            continue
        rows.extend(analyze_site(site))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "V1_localization_controls.csv", index=False)
    print(df.to_string(index=False))
    lines = ["# V1 voxel-level localization controls", "",
             df.to_markdown(index=False), ""]
    (OUT / "V1_localization_controls.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

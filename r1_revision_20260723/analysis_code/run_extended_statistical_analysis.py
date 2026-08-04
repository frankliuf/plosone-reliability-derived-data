#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Extended statistical analysis for the revised manuscript (P1).

Consumes per-case derived data only:
  - archived surface_metrics.csv (class-index + nested WT/TC/ET Dice/HD95)
  - archived entropy-risk per-case CSVs (Mode C, Sites 1/18/20)
  - new revision per-case CSVs (Mode A Sites 1/18, UNet Site 18, Mode C reruns)
  - calibration.json from revision runs

Produces manuscript-ready tables (CSV) and a human-readable summary (MD)
under statistical_outputs_extended/. Missing inputs are skipped with a
warning so the script can run before/after the GPU experiments finish.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
PKG = REPO / "03_public_repository_package" / "plosone_reliability_derived_data_20260605" / "derived_data"
ARCH_RISK = REPO / "04_derived_experiment_data" / "eswa_reliable_dss_outputs"
REV_OUT = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "experiment_outputs"
OUT = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "statistical_outputs_extended"
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20260721)
N_BOOT = 10000

SURFACE_RUNS = {
    "A_site1": "ablation_A_site1_20260524_2359",
    "C_site1": "ablation_C_site1_p0fix_fast",
    "A_site18": "ablation_A_site18_p0fix_fast",
    "C_site18": "ablation_C_site18_p0fix_fast",
    "UNet_site18": "baseline_unet_site18_p0fix_fast",
}
RISK_ARCHIVED = {
    "C_site1": ARCH_RISK / "ablation_C_site1_entropy_risk_fast",
    "C_site18": ARCH_RISK / "ablation_C_site18_entropy_risk_fast",
    "C_site20": ARCH_RISK / "ablation_C_site20_entropy_risk",
}
RISK_REVISION = {
    "C_site1": REV_OUT / "C_site1_revision",
    "C_site18": REV_OUT / "C_site18_revision",
    "C_site20": REV_OUT / "C_site20_revision",
    "A_site1": REV_OUT / "A_site1_revision",
    "A_site18": REV_OUT / "A_site18_revision",
    "UNet_site18": REV_OUT / "UNet_site18_revision",
}
# Canonical inputs for the revised manuscript: the 2026-07-21 revision runs.
RISK_CANONICAL = RISK_REVISION

SEG_METRICS = ["wt_dice", "tc_dice", "et_dice", "region_dice_mean", "region_hd95_mean"]
METRIC_LABELS = {
    "wt_dice": "WT Dice", "tc_dice": "TC Dice", "et_dice": "ET Dice",
    "region_dice_mean": "Nested region Dice (mean)", "region_hd95_mean": "Nested region HD95 (mean)",
}


def load_surface(run: str) -> pd.DataFrame | None:
    path = PKG / "segmentation_metrics" / SURFACE_RUNS[run] / "surface_metrics.csv"
    if not path.exists():
        warnings.warn(f"missing surface metrics: {path}")
        return None
    return pd.read_csv(path)


def load_risk(source: dict, run: str) -> pd.DataFrame | None:
    path = source[run] / "entropy_risk_per_case.csv"
    if not path.exists():
        warnings.warn(f"missing risk csv: {path}")
        return None
    return pd.read_csv(path)


def mean_sd(x: pd.Series) -> str:
    x = pd.to_numeric(x, errors="coerce").dropna()
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}" if len(x) > 1 else "n/a"


def boot_ci(stat_fn, n: int, n_boot: int = N_BOOT) -> tuple[float, float]:
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        vals.append(stat_fn(idx))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_row(df_a: pd.DataFrame, df_b: pd.DataFrame, metric: str,
               label_a: str, label_b: str) -> dict:
    m = df_a[["case", metric]].merge(df_b[["case", metric]], on="case", suffixes=("_a", "_b"))
    a = pd.to_numeric(m[f"{metric}_a"], errors="coerce")
    b = pd.to_numeric(m[f"{metric}_b"], errors="coerce")
    v = pd.concat([a, b], axis=1).dropna().to_numpy()
    d = v[:, 1] - v[:, 0]
    d = d[np.isfinite(d)]
    n = len(d)
    t_p = float(stats.ttest_rel(v[:, 1], v[:, 0]).pvalue)
    nz = d[d != 0]
    w = stats.wilcoxon(nz)
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    rbc = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) else math.nan
    ci = boot_ci(lambda idx: float(d[idx].mean()), n)
    return {
        "comparison": f"{label_b} vs {label_a}", "metric": METRIC_LABELS.get(metric, metric),
        "n": n, "mean_diff": float(d.mean()), "ci95_lo": ci[0], "ci95_hi": ci[1],
        "paired_t_p": t_p, "wilcoxon_p": float(w.pvalue), "rank_biserial": rbc,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj


def auc_score(scores: np.ndarray, is_positive: np.ndarray) -> float:
    ranks = stats.rankdata(scores)
    n_pos = int(is_positive.sum())
    n_neg = len(scores) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    return float((ranks[is_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def review_stats(df: pd.DataFrame, score_col: str, k: float) -> dict:
    n = len(df)
    k_n = max(1, int(math.ceil(n * k)))
    ranked = df.sort_values(score_col, ascending=False)
    flagged = set(ranked["case_id"].head(k_n))
    thr = float(df["dice_mean"].quantile(0.20))
    failures = set(df.loc[df["dice_mean"] <= thr, "case_id"])
    covered = len(flagged & failures)
    table = [[covered, len(failures) - covered], [k_n - covered, n - k_n - (len(failures) - covered)]]
    fisher_p = float(stats.fisher_exact(table)[1]) if k == 0.20 else math.nan
    return {"k": k, "flagged": k_n, "failures": len(failures), "covered": covered,
            "coverage": covered / len(failures) if failures else math.nan,
            "enrichment": (covered / len(failures)) / 0.20 if failures else math.nan,
            "fisher_p": fisher_p}


def risk_analysis(df: pd.DataFrame, label: str, score_col: str = "risk_score") -> dict:
    risk = pd.to_numeric(df[score_col], errors="coerce").to_numpy()
    err = 1.0 - pd.to_numeric(df["dice_mean"], errors="coerce").to_numpy()
    mask = np.isfinite(risk) & np.isfinite(err)
    risk, err = risk[mask], err[mask]
    n = len(risk)
    pr, pp = stats.pearsonr(risk, err)
    sr, sp = stats.spearmanr(risk, err)
    ci_pr = boot_ci(lambda idx: float(stats.pearsonr(risk[idx], err[idx])[0]), n)
    is_fail = (1.0 - err) <= np.quantile(1.0 - err, 0.20)
    auc = auc_score(risk, is_fail)
    ci_auc = boot_ci(lambda idx: auc_score(risk[idx], is_fail[idx]), n)
    row = {"run": label, "score": score_col, "n": n,
           "pearson_r": float(pr), "pearson_p": float(pp),
           "pearson_ci_lo": ci_pr[0], "pearson_ci_hi": ci_pr[1],
           "spearman_rho": float(sr), "spearman_p": float(sp),
           "auc_bottom20": auc, "auc_ci_lo": ci_auc[0], "auc_ci_hi": ci_auc[1]}
    for k in (0.05, 0.10, 0.20, 0.30):
        rs = review_stats(df.iloc[np.where(mask)[0]], score_col, k)
        row[f"top{int(k*100)}_coverage"] = rs["coverage"]
        row[f"top{int(k*100)}_enrichment"] = rs["enrichment"]
        if k == 0.20:
            row["fisher_p"] = rs["fisher_p"]
    return row


def kw_table(df: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    groups = {g: pd.to_numeric(sub["dice_mean"], errors="coerce").dropna().to_numpy()
              for g, sub in df.groupby("risk_group")}
    for g in ("low", "medium", "high"):
        v = groups.get(g, np.array([]))
        rows.append({"run": label, "risk_group": g, "n": len(v),
                     "dice_mean_sd": f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else "n/a"})
    if all(len(groups.get(g, [])) > 0 for g in ("low", "medium", "high")):
        kw = stats.kruskal(groups["low"], groups["medium"], groups["high"])
        rows.append({"run": label, "risk_group": "Kruskal-Wallis", "n": len(df),
                     "dice_mean_sd": f"p = {kw.pvalue:.3e}"})
    return rows


def min_detectable_r(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return float(math.tanh((z_a + z_b) / math.sqrt(n - 3)))


def main() -> None:
    summary_lines: list[str] = ["# Extended statistical analysis summary", ""]

    # ---------- T1: segmentation descriptive (nested regions) ----------
    t1_rows = []
    surfaces: dict[str, pd.DataFrame] = {}
    for run in SURFACE_RUNS:
        df = load_surface(run)
        if df is None:
            continue
        surfaces[run] = df
        row = {"run": run, "n": len(df)}
        for metric in SEG_METRICS:
            row[METRIC_LABELS[metric]] = mean_sd(df[metric])
        t1_rows.append(row)
    t1 = pd.DataFrame(t1_rows)
    t1.to_csv(OUT / "T1_segmentation_descriptive_mean_sd.csv", index=False)
    summary_lines += ["## T1 segmentation (nested WT/TC/ET, mean ± SD)", "",
                      t1.to_markdown(index=False), ""]

    # ---------- T2: paired comparisons with Holm adjustment ----------
    comparisons = [
        ("A_site1", "C_site1", "Site 1"),
        ("A_site18", "C_site18", "Site 18"),
        ("UNet_site18", "A_site18", "Site 18"),
        ("UNet_site18", "C_site18", "Site 18"),
    ]
    t2_rows = []
    for a, b, site in comparisons:
        if a in surfaces and b in surfaces:
            for metric in SEG_METRICS:
                row = paired_row(surfaces[a], surfaces[b], metric, a, b)
                row["site"] = site
                t2_rows.append(row)
    t2 = pd.DataFrame(t2_rows)
    if len(t2):
        for test in ("paired_t_p", "wilcoxon_p"):
            t2[f"{test}_holm"] = holm_adjust(t2[test].tolist())
        t2.to_csv(OUT / "T2_paired_comparisons.csv", index=False)
        summary_lines += ["## T2 paired comparisons (Holm-adjusted within the 20-comparison family)", "",
                          t2.to_markdown(index=False), ""]

    # ---------- T3/T4: risk analysis (archived C runs + revision runs) ----------
    t3_rows, t4_rows, t5_rows, kw_rows = [], [], [], []
    risk_frames: dict[str, pd.DataFrame] = {}
    for run in ("C_site1", "C_site18", "C_site20", "A_site1", "A_site18", "UNet_site18"):
        df = load_risk(RISK_CANONICAL, run)
        if df is None:
            continue
        risk_frames[run] = df
        t3_rows.append(risk_analysis(df, run))
        kw_rows.extend(kw_table(df, run))
        if "entropy_mean" in df:
            ctrl = risk_analysis(df, run, score_col="entropy_mean")
            t4_rows.append({"run": run,
                            "auc_top5pct": t3_rows[-1]["auc_bottom20"],
                            "auc_entropy_mean": ctrl["auc_bottom20"],
                            "top20_cov_top5pct": t3_rows[-1]["top20_coverage"],
                            "top20_cov_entropy_mean": ctrl["top20_coverage"]})
        # T5 error localization
        teh = pd.to_numeric(df["tumor_error_high_entropy_fraction"], errors="coerce").dropna()
        fnh = pd.to_numeric(df["fn_high_entropy_fraction"], errors="coerce").dropna()
        tee = pd.to_numeric(df["tumor_error_entropy_mean"], errors="coerce")
        eme = pd.to_numeric(df["entropy_mean"], errors="coerce")
        pair = pd.concat([tee, eme], axis=1).dropna()
        w_loc = stats.wilcoxon(pair.iloc[:, 0], pair.iloc[:, 1]) if len(pair) > 10 else None
        t5_rows.append({
            "run": run, "n": len(df),
            "tumor_error_high_entropy_fraction": f"{teh.mean():.4f} ± {teh.std(ddof=1):.4f}",
            "fn_high_entropy_fraction": f"{fnh.mean():.4f} ± {fnh.std(ddof=1):.4f}",
            "wilcoxon_vs_0.20_p": float(stats.wilcoxon(teh - 0.20).pvalue) if len(teh) > 10 else math.nan,
            "error_entropy_vs_volume_mean_wilcoxon_p": float(w_loc.pvalue) if w_loc else math.nan,
        })
    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(OUT / "T3_risk_score_analysis.csv", index=False)
    pd.DataFrame(kw_rows).to_csv(OUT / "T3b_risk_group_kw.csv", index=False)
    pd.DataFrame(t4_rows).to_csv(OUT / "T4_aggregation_control.csv", index=False)
    pd.DataFrame(t5_rows).to_csv(OUT / "T5_error_localization.csv", index=False)
    summary_lines += ["## T3 risk-score association and review policy", "",
                      t3.to_markdown(index=False), "",
                      "## T4 aggregation control (top-5% mean vs whole-volume mean entropy)", "",
                      pd.DataFrame(t4_rows).to_markdown(index=False), "",
                      "## T5 error localization (high-entropy coverage of error voxels)", "",
                      pd.DataFrame(t5_rows).to_markdown(index=False), ""]

    # ---------- T6: Mode A vs C reliability comparison ----------
    t6_rows = []
    for site in ("1", "18"):
        a, c = risk_frames.get(f"A_site{site}"), risk_frames.get(f"C_site{site}")
        if a is None or c is None:
            continue
        m = a[["case_id", "risk_score", "dice_mean"]].merge(
            c[["case_id", "risk_score", "dice_mean"]], on="case_id", suffixes=("_a", "_c"))
        ra = m["risk_score_a"].to_numpy(); rb = m["risk_score_c"].to_numpy()
        ea = 1 - m["dice_mean_a"].to_numpy(); eb = 1 - m["dice_mean_c"].to_numpy()
        n = len(m)
        r_a = float(stats.pearsonr(ra, ea)[0]); r_c = float(stats.pearsonr(rb, eb)[0])
        ci = boot_ci(lambda idx: float(stats.pearsonr(rb[idx], eb[idx])[0] - stats.pearsonr(ra[idx], ea[idx])[0]), n)
        t6_rows.append({"site": site, "n": n, "pearson_r_A": r_a, "pearson_r_C": r_c,
                        "delta_r_C_minus_A": r_c - r_a, "ci_lo": ci[0], "ci_hi": ci[1]})
    t6 = pd.DataFrame(t6_rows)
    if len(t6):
        t6.to_csv(OUT / "T6_modeA_vs_modeC_reliability.csv", index=False)
        summary_lines += ["## T6 Mode A vs Mode C risk-error correlation (bootstrap Δr)", "",
                          t6.to_markdown(index=False), ""]

    # ---------- T7: calibration collation ----------
    t7_rows = []
    for run, d in RISK_REVISION.items():
        path = d / "calibration.json"
        if not path.exists():
            continue
        cal = json.loads(path.read_text(encoding="utf-8"))
        t7_rows.append({"run": run, "temperature": cal["temperature"],
                        "ece_pre": cal["pre_scaling"]["ece"], "ece_post": cal["post_scaling"]["ece"],
                        "ece_fg_pre": cal["pre_scaling"]["ece_foreground"],
                        "ece_fg_post": cal["post_scaling"]["ece_foreground"],
                        "nll_pre": cal["pre_scaling"]["nll"], "nll_post": cal["post_scaling"]["nll"],
                        "brier_pre": cal["pre_scaling"]["brier"], "brier_post": cal["post_scaling"]["brier"]})
    t7 = pd.DataFrame(t7_rows)
    if len(t7):
        t7.to_csv(OUT / "T7_calibration.csv", index=False)
        summary_lines += ["## T7 calibration (temperature scaling fitted on source cases)", "",
                          t7.to_markdown(index=False), ""]

    # ---------- Site 20 power note ----------
    r_min = min_detectable_r(33)
    summary_lines += ["## Site 20 power note", "",
                      f"With n = 33, two-sided alpha = 0.05 and 80% power, the minimum "
                      f"detectable |Pearson r| is approximately {r_min:.2f} (Fisher z approximation). "
                      f"The observed Site 20 association (r ≈ -0.03) is therefore far below the "
                      f"detectable effect; Site 20 is reported as a limitation, not as evidence "
                      f"against the risk signal.", ""]

    (OUT / "statistical_analysis_summary_extended.md").write_text(
        "\n".join(summary_lines), encoding="utf-8")
    print(f"[OK] outputs -> {OUT}")
    for f in sorted(OUT.iterdir()):
        print("  ", f.name)


if __name__ == "__main__":
    main()

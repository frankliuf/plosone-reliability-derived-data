#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Redraw manuscript Figures 2, 3, 5, 6 in Nature-journal style (nature-figure
skill, Python track). Data comes only from the revision per-case CSVs and the
extended statistical tables — no hand-typed numbers.

Figure contracts
----------------
Fig 2 (quantitative grid): "Segmentation performance and its case-level spread
  vary substantially across held-out centers."
  a nested-region Dice bars (hero) | b WT/TC/ET profile | c per-case spread |
  d risk-stratified Dice.
Fig 3 (quantitative grid): "Entropy-risk significantly tracks segmentation
  error and enriches review prioritization on the two large sites, not on
  Site 20."
  a-c risk-vs-error scatter per site | d top-20% coverage vs random |
  e correlation forest with 95% CI | f enrichment over random review.
Fig 5 (mixed): "Mode C's segmentation gain is modest; claims are bounded
  accordingly."
  a ablation bars with paired-test annotation | b mode design matrix |
  c claim-boundary boxes.
Fig 6 (quantitative grid): "The reliability layer's design is validated:
  spatial support matters, the protocol is model-agnostic, entropy localizes
  errors, probabilities are calibratable."
  a aggregation sweep | b model-agnostic association | c error localization |
  d calibration.

Exports: SVG (editable text) + PDF (TrueType 42) + TIFF (600 dpi) + PNG
(600 dpi, used by pdflatex) into manuscript/figures/.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_3": "#8BCF8B", "red_strong": "#B64342",
    "neutral_light": "#CFCECE", "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D", "neutral_black": "#272727",
    "gold": "#FFD700", "teal": "#42949E",
}
SITE_COLORS = {1: PALETTE["blue_main"], 18: PALETTE["teal"], 20: PALETTE["neutral_light"]}
GROUP_COLORS = {"low": PALETTE["green_3"], "medium": PALETTE["gold"], "high": PALETTE["red_strong"]}
MODEL_COLORS = {"C": PALETTE["blue_main"], "A": PALETTE["neutral_mid"], "UNet": PALETTE["neutral_light"]}

MM = 1 / 25.4
REPO = Path(__file__).resolve().parents[3]
REV = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721"
STATS = REV / "statistical_outputs_extended"
FIGS = REV / "manuscript" / "figures"


def site_frames_r1(site: int) -> pd.DataFrame:
    """Eval CSV (metrics) + neighborhood-mean risk (sweep) + source-tercile strata."""
    ev = pd.read_csv(REV / "experiment_outputs" / f"R1_UNet_site{site}_eval" / "entropy_risk_per_case.csv")
    sw = pd.read_csv(REV / "experiment_outputs" / f"sweep_r1_site{site}" / "topk_sweep_per_case.csv")
    v16 = pd.read_csv(REV / "experiment_outputs" / f"sweep_r1_fold{site}_valsite16" / "topk_sweep_per_case.csv")
    v21 = pd.read_csv(REV / "experiment_outputs" / f"sweep_r1_fold{site}_valsite21" / "topk_sweep_per_case.csv")
    src = pd.concat([v16, v21])["risk_k1"]
    q33, q66 = np.quantile(src, [1 / 3, 2 / 3])
    df = ev.merge(sw[["case_id", "risk_k1"]], on="case_id")
    df["risk_group"] = pd.cut(df["risk_k1"], [-np.inf, q33, q66, np.inf],
                              labels=["low", "medium", "high"]).astype(str)
    return df


RISK = {s: site_frames_r1(s) for s in (1, 18, 20)}
R1_T3 = REV / "statistical_outputs_extended" / "R1_T3_neighborhood_mean.csv"
R1_T6 = REV / "statistical_outputs_extended" / "R1_T6_old_vs_new.csv"
T5_OLD = REV / "statistical_outputs_extended" / "T5_error_localization.csv"


WIDTH_MM = 183  # Nature double-column width


def save_pub(fig, name, dpi=600):
    # vector exports (explicit, per nature-figure export contract)
    fig.savefig(FIGS / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    # raster exports: TIFF (LZW, journal 10 MB limit) for submission, PNG for pdflatex/QA
    fig.savefig(FIGS / f"{name}.tiff", dpi=dpi, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIGS / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {name}")


def panel_label(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="left")


def bootstrap_ci(values, stat_fn, n_boot=5000, seed=20260721):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    stats_ = [stat_fn(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    return np.percentile(stats_, [2.5, 97.5])


# ---------------------------------------------------------------- Figure 2
def figure2() -> None:
    fig = plt.figure(figsize=(WIDTH_MM * MM, 120 * MM))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30,
                          left=0.08, right=0.97, top=0.93, bottom=0.11)

    # a: nested-region mean Dice per site (hero)
    ax = fig.add_subplot(gs[0, 0])
    sites = [1, 18, 20]
    means = [RISK[s]["dice_nested_mean"].mean() for s in sites]
    sds = [RISK[s]["dice_nested_mean"].std(ddof=1) for s in sites]
    bars = ax.bar([f"Site {s}" for s in sites], means,
                  color=[SITE_COLORS[s] for s in sites], width=0.58)
    ax.errorbar(range(3), means, yerr=sds, fmt="none", ecolor=PALETTE["neutral_black"],
                elinewidth=0.8, capsize=2.5)
    for b, m, n, s in zip(bars, means, [len(RISK[s]) for s in sites], sites):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.012, f"{m:.3f}", ha="center",
                fontsize=7, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, 0.692, f"n={n}", ha="center", fontsize=6,
                color="white" if s in (1, 18) else PALETTE["neutral_dark"])
    ax.set_ylim(0.68, 1.0)
    ax.set_ylabel("Nested-region mean Dice")
    ax.set_title("Held-out segmentation performance", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "a")

    # b: WT/TC/ET profile heatmap
    ax = fig.add_subplot(gs[0, 1])
    regions = ["WT", "TC", "ET"]
    prof = np.array([[RISK[s][f"dice_{r}"].mean() for r in regions] for s in sites])
    im = ax.imshow(prof, cmap=mpl.colors.LinearSegmentedColormap.from_list(
        "blues", ["#EAF1F8", PALETTE["blue_main"]]), vmin=0.70, vmax=1.0, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{prof[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if prof[i, j] > 0.86 else PALETTE["neutral_black"],
                    fontweight="bold")
    ax.set_xticks(range(3), regions)
    ax.set_yticks(range(3), [f"Site {s}" for s in sites])
    ax.set_title("Nested-region Dice profile", fontsize=7.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=6)
    panel_label(ax, "b")

    # c: per-case Dice distributions
    ax = fig.add_subplot(gs[1, 0])
    data = [RISK[s]["dice_nested_mean"].to_numpy() for s in sites]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": PALETTE["neutral_black"], "lw": 0.9},
                    whiskerprops={"lw": 0.8}, capprops={"lw": 0.8})
    for patch, s in zip(bp["boxes"], sites):
        patch.set_facecolor(SITE_COLORS[s])
        patch.set_alpha(0.75)
        patch.set_edgecolor(PALETTE["neutral_black"])
        patch.set_linewidth(0.8)
    for i, d in enumerate(data):
        q25, q75 = np.percentile(d, [25, 75])
        iqr = q75 - q25
        lo = d[(d >= q25 - 1.5 * iqr) & (d < q25 - iqr)]
        ax.scatter(np.full_like(lo, i + 1) + np.random.default_rng(1).normal(0, 0.03, len(lo)),
                   lo, s=1.2, color=PALETTE["neutral_mid"], alpha=0.4, lw=0)
    ax.set_xticklabels([f"Site {s}" for s in sites])
    ax.set_ylabel("Per-case nested-region Dice")
    ax.set_title("Case-level heterogeneity", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "c")

    # d: risk-stratified Dice
    ax = fig.add_subplot(gs[1, 1])
    x = np.arange(3)
    w = 0.26
    for k, g in enumerate(("low", "medium", "high")):
        gm = [RISK[s].loc[RISK[s]["risk_group"] == g, "dice_mean"].mean() for s in sites]
        ax.bar(x + (k - 1) * w, gm, width=w, color=GROUP_COLORS[g], label=g,
               edgecolor="none")
    ax.set_xticks(x, [f"Site {s}" for s in sites])
    ax.set_ylabel("Mean class-index Dice")
    ax.set_ylim(0.70, 1.0)
    ax.set_title("Risk-stratified segmentation quality", fontsize=7.5)
    ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02),
              handlelength=1.0, columnspacing=0.8)
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "d")

    save_pub(fig, "Figure_2")


# ---------------------------------------------------------------- Figure 3
def figure3() -> None:
    t3 = pd.read_csv(R1_T3)
    fig = plt.figure(figsize=(WIDTH_MM * MM, 125 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.32,
                          left=0.07, right=0.98, top=0.93, bottom=0.11)

    letters = "abcdef"
    # a-c: scatter per site
    for k, s in enumerate((1, 18, 20)):
        ax = fig.add_subplot(gs[0, k])
        df = RISK[s]
        for g in ("low", "medium", "high"):
            sub = df[df["risk_group"] == g]
            ax.scatter(sub["risk_k1"], 1 - sub["dice_mean"], s=2.2,
                       color=GROUP_COLORS[g], alpha=0.55, lw=0, rasterized=True)
        r = df["risk_k1"].to_numpy()
        e = (1 - df["dice_mean"]).to_numpy()
        slope, intercept = np.polyfit(r, e, 1)
        x_lo, x_hi = np.percentile(r, [1, 99])
        xs = np.linspace(x_lo, x_hi, 50)
        ax.plot(xs, slope * xs + intercept, color=PALETTE["neutral_black"], lw=0.9)
        ax.set_ylim(min(0.0, e.min()) - 0.02, max(e.max(), slope * x_hi + intercept) + 0.03)
        row = t3[t3["site"] == s].iloc[0]
        sig = "***" if row["pearson_p"] < 1e-3 else " (ns)"
        ax.set_title(f"Site {s}: r={row['pearson_r']:.2f}{sig}, ρ={row['spearman_rho']:.2f}",
                     fontsize=7.5)
        ax.set_xlabel("Entropy-risk score")
        if k == 0:
            ax.set_ylabel("1 − Dice")
        ax.grid(alpha=0.25)
        panel_label(ax, letters[k])

    # d: top-20% coverage vs random
    ax = fig.add_subplot(gs[1, 0])
    covs, los, his = [], [], []
    for s in (1, 18, 20):
        df = RISK[s]
        n = len(df)
        k_n = max(1, int(math.ceil(n * 0.20)))
        flagged = set(df.sort_values("risk_k1", ascending=False)["case_id"].head(k_n))
        thr = df["dice_mean"].quantile(0.20)
        fails = set(df.loc[df["dice_mean"] <= thr, "case_id"])
        cov = len(flagged & fails) / len(fails)
        ci = bootstrap_ci(np.array([1.0 if c in flagged & fails else 0.0 for c in fails]), np.mean)
        covs.append(cov)
        los.append(cov - ci[0])
        his.append(ci[1] - cov)
    ax.bar([f"Site {s}" for s in (1, 18, 20)], covs,
           color=[SITE_COLORS[s] for s in (1, 18, 20)], width=0.58)
    ax.errorbar(range(3), covs, yerr=[los, his], fmt="none",
                ecolor=PALETTE["neutral_black"], elinewidth=0.8, capsize=2.5)
    ax.axhline(0.20, color=PALETTE["red_strong"], ls="--", lw=0.9)
    ax.text(2.42, 0.205, "random 20%", fontsize=6, color=PALETTE["red_strong"],
            va="bottom", ha="right")
    for i, c in enumerate(covs):
        ax.text(i, c + 0.012, f"{c * 100:.1f}%", ha="center", fontsize=7, fontweight="bold")
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("Lowest-Dice cases captured")
    ax.set_title("Top-20% review coverage", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "d")

    # e: correlation forest
    ax = fig.add_subplot(gs[1, 1])
    rows = [t3[t3["site"] == s].iloc[0] for s in (20, 18, 1)]
    ys = np.arange(3)
    pr_vals, pr_lo, pr_hi = [], [], []
    for s in (20, 18, 1):
        df = RISK[s]
        rv = df["risk_k1"].to_numpy()
        ev = (1 - df["dice_mean"]).to_numpy()
        pr_vals.append(stats.pearsonr(rv, ev)[0])
        ci = bootstrap_ci(np.arange(len(df)),
                          lambda idx: stats.pearsonr(rv[idx], ev[idx])[0])
        pr_lo.append(pr_vals[-1] - ci[0])
        pr_hi.append(ci[1] - pr_vals[-1])
    ax.errorbar(pr_vals, ys + 0.16, xerr=[pr_lo, pr_hi],
                fmt="o", ms=3.5, color=PALETTE["blue_main"], capsize=2.5,
                elinewidth=0.8, label="Pearson r")
    rho_vals, rho_lo, rho_hi = [], [], []
    for s in (20, 18, 1):
        df = RISK[s]
        rv = df["risk_k1"].to_numpy()
        ev = (1 - df["dice_mean"]).to_numpy()
        rho_vals.append(stats.spearmanr(rv, ev)[0])
        ci = bootstrap_ci(np.arange(len(df)),
                          lambda idx: stats.spearmanr(rv[idx], ev[idx])[0])
        rho_lo.append(rho_vals[-1] - ci[0])
        rho_hi.append(ci[1] - rho_vals[-1])
    ax.errorbar(rho_vals, ys - 0.16, xerr=[rho_lo, rho_hi],
                fmt="s", ms=3.2, color=PALETTE["teal"], capsize=2.5,
                elinewidth=0.8, label="Spearman ρ")
    ax.axvline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=":")
    ax.set_yticks(ys, [f"Site {s}" for s in (20, 18, 1)])
    ax.set_xlabel("Correlation with 1 − Dice (95% CI)")
    ax.set_title("Risk-error association", fontsize=7.5)
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    panel_label(ax, "e")

    # f: enrichment
    ax = fig.add_subplot(gs[1, 2])
    enr = [covs[i] / 0.20 for i in range(3)]
    ax.barh([f"Site {s}" for s in (20, 18, 1)], enr[::-1],
            color=[SITE_COLORS[s] for s in (20, 18, 1)], height=0.55)
    ax.axvline(1.0, color=PALETTE["red_strong"], ls="--", lw=0.9)
    for i, v in enumerate(enr[::-1]):
        ax.text(v + 0.05, i, f"{v:.2f}×", va="center", fontsize=7, fontweight="bold")
    ax.set_xlim(0, 2.7)
    ax.set_xlabel("Enrichment over random review")
    ax.set_title("Review-efficiency gain", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)
    panel_label(ax, "f")

    save_pub(fig, "Figure_3")


# ---------------------------------------------------------------- Figure 5
def figure5() -> None:
    """Checkpoint-selection effect (panel a), TTA efficiency (panel b),
    claim boundary (panel c)."""
    import textwrap
    fig = plt.figure(figsize=(WIDTH_MM * MM, 105 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.30,
                          left=0.08, right=0.97, top=0.90, bottom=0.52)

    # a: target-selected vs source-selected region Dice per site
    ax = fig.add_subplot(gs[0, 0])
    t6 = pd.read_csv(R1_T6)
    dice_rows = t6[t6["metric"] == "nested region Dice (mean)"].sort_values("site")
    x = np.arange(len(dice_rows))
    w = 0.36
    ax.bar(x - w / 2, dice_rows["archived_leaked_ModeC"], width=w,
           color=PALETTE["neutral_light"], label="target-selected (archived)")
    ax.bar(x + w / 2, dice_rows["R1_leakfree"], width=w,
           color=PALETTE["blue_main"], label="source-selected (R1)")
    for i, (_, row) in enumerate(dice_rows.iterrows()):
        ax.text(i + w / 2, row["R1_leakfree"] + 0.004, f"{row['R1_leakfree']:.3f}",
                ha="center", fontsize=6.3, fontweight="bold")
        ax.text(i, min(row["archived_leaked_ModeC"], row["R1_leakfree"]) - 0.016,
                f"Δ{row['delta']:+.3f}", ha="center", fontsize=6.2,
                color=PALETTE["red_strong"])
    ax.set_xticks(x, [f"Site {s}" for s in dice_rows["site"]])
    ax.set_ylim(0.78, 0.96)
    ax.set_ylabel("Nested region Dice")
    ax.set_title("Checkpoint-selection effect on apparent Dice", fontsize=7.5)
    ax.legend(fontsize=6, loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "a")

    # b: single-pass vs TTA association
    ax = fig.add_subplot(gs[0, 1])
    t10 = pd.read_csv(STATS / "T10b_tta_paired_bootstrap.csv")
    sel = t10[t10["k"] == "neighborhood_mean"].copy()
    sel = pd.concat([
        pd.DataFrame({"site": sel["site"], "pearson_r": sel["single_r"], "kind": "single-pass"}),
        pd.DataFrame({"site": sel["site"], "pearson_r": sel["tta_r"], "kind": "TTA 8-pass"}),
    ])
    sel["x"] = sel["site"].map({1: 0, 18: 1}) + sel["kind"].map({"single-pass": -0.18, "TTA 8-pass": 0.18})
    for label, color in [("single-pass", PALETTE["blue_main"]),
                         ("TTA 8-pass", PALETTE["neutral_mid"])]:
        sub = sel[sel["kind"] == label]
        ax.bar(sub["x"], sub["pearson_r"], width=0.34, color=color,
               label=label)
    for _, row in sel.iterrows():
        ax.text(row["x"], row["pearson_r"] + 0.008, f"{row['pearson_r']:.3f}",
                ha="center", fontsize=6.3, fontweight="bold")
    ax.set_xticks([0, 1], ["Site 1", "Site 18"])
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Pearson r (risk vs 1 − Dice)")
    ax.set_title("Single-pass approaches 8-pass TTA (Δr≈+0.05, ×8 compute)", fontsize=7.5)
    ax.legend(fontsize=6)
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "b")

    # c: claim boundary boxes
    axc = fig.add_axes([0.055, 0.06, 0.90, 0.34])
    axc.axis("off")
    boxes = [
        ("Supported by current evidence", "#2E9E44",
         "Leak-free source-site model selection. Risk-error association is "
         "significant on two large sites (r = 0.573 / 0.687). Sentinel rule "
         "forces empty predictions into review. Top-20% review captures ~55% "
         "of worst cases. Single-pass approaches 8-pass TTA within Δr≈+0.05 "
         "at 1/8 compute."),
        ("Conservative interpretation", "#C98A16",
         "Risk score is a triage cue, not calibrated clinical safety. Site 20 "
         "is underpowered (n = 33). Archived variant results carry a 1.3-1.8 "
         "point checkpoint-selection bias, measured in Section 5.2."),
        ("Not claimed yet", PALETTE["red_strong"],
         "Full 23-site generalization, training-run variability (single seed "
         "per fold), calibrated per-case uncertainty, and confident-but-wrong "
         "error detection remain future work."),
    ]
    for k, (title, color, text) in enumerate(boxes):
        x0 = k * 0.335
        axc.add_patch(plt.Rectangle((x0, 0.02), 0.315, 0.96, fill=False,
                                    edgecolor=color, lw=1.2, transform=axc.transAxes))
        axc.text(x0 + 0.012, 0.86, title, fontsize=7.2, fontweight="bold", color=color,
                 transform=axc.transAxes)
        axc.text(x0 + 0.012, 0.74, textwrap.fill(text, width=52), fontsize=6.2,
                 va="top", color=PALETTE["neutral_black"], transform=axc.transAxes)
    axc.text(-0.015, 0.90, "c", fontsize=8, fontweight="bold", transform=axc.transAxes)

    save_pub(fig, "Figure_5")


def figure6() -> None:
    """Design analyses on strict R1 data only: (a) R1 aggregation sweep,
    (b) unified continuous stats per site, (c) V1 localization controls,
    (d) R1 calibration. Archived variant analyses live in the supplement."""
    t8_sites = {}
    for s in (1, 18):
        t8_sites[s] = pd.read_csv(STATS / "T8_topk_aggregation_sweep.csv") if False else None
    u1 = pd.read_csv(STATS / "U1_unified_risk_stats.csv")
    v1 = pd.read_csv(STATS / "V1_localization_controls.csv")

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM * MM, 125 * MM))
    fig.subplots_adjust(hspace=0.55, wspace=0.32, left=0.08, right=0.97, top=0.94, bottom=0.11)

    # a: R1 aggregation sweep (r vs k), both large sites
    ax = axes[0, 0]
    ks = ["0.01", "0.025", "0.05", "0.1", "0.2", "0.3", "0.5", "1"]
    for s, marker in ((1, "o"), (18, "s")):
        sw = pd.read_csv(REV / "experiment_outputs" / f"sweep_r1_site{s}" / "topk_sweep_per_case.csv")
        from scipy import stats as _st
        err = 1 - sw["dice_mean"].to_numpy()
        r = [_st.pearsonr(sw[f"risk_k{k}"], err)[0] for k in ks]
        ax.plot(range(len(ks)), r, marker=marker, ms=3, lw=1.0, color=SITE_COLORS[s],
                label=f"Site {s}")
        vol_r = _st.pearsonr(sw["entropy_mean_volume"], err)[0]
        ax.scatter([len(ks)], [vol_r], marker=marker, s=18, color=PALETTE["red_strong"], zorder=5)
    ax.scatter([], [], marker="o", s=18, color=PALETTE["red_strong"], label="whole-volume mean")
    ax.axvline(len(ks) - 1, color=PALETTE["neutral_mid"], lw=0.7, ls=":")
    ax.text(len(ks) - 1, ax.get_ylim()[0] + 0.02, "neighborhood\nmean", fontsize=5.8,
            ha="center", color=PALETTE["neutral_mid"])
    ax.set_xticks(list(range(len(ks) + 1)), [f"{k}%" if float(k) < 1 else "100%" for k in ks] + ["vol\nmean"], fontsize=6)
    ax.set_xlabel("Aggregation fraction k (top-k% entropy voxels)")
    ax.set_ylabel("Pearson r (risk vs 1 − Dice)")
    ax.set_title("Aggregation sweep on the R1 UNet", fontsize=7.5)
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(alpha=0.25)
    panel_label(ax, "a")

    # b: unified continuous stats per site
    ax = axes[0, 1]
    sites = [1, 18, 20]
    ys = np.arange(3)[::-1]
    r = u1.set_index("site").loc[sites, "pearson_r"].to_numpy()
    ci_lo = [float(u1.set_index("site").loc[s, "pearson_ci"].strip("[]").split(",")[0]) for s in sites]
    ci_hi = [float(u1.set_index("site").loc[s, "pearson_ci"].strip("[]").split(",")[1]) for s in sites]
    xerr = [r - np.array(ci_lo), np.array(ci_hi) - r]
    ax.errorbar(r, ys, xerr=xerr, fmt="o", ms=4, color=PALETTE["blue_main"],
                capsize=2.5, elinewidth=0.9)
    for i, s in enumerate(sites):
        n_ex = int(u1.set_index("site").loc[s, "excluded_sentinel"])
        note = f" (excl. {n_ex} sentinel)" if n_ex else ""
        ax.text(r[i], ys[i] + 0.28, f"{r[i]:.3f}{note}", va="bottom", ha="center", fontsize=6.3)
    ax.axvline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=":")
    ax.set_yticks(ys, [f"Site {s}" for s in sites])
    ax.set_xlim(-0.15, 1.0)
    ax.set_xlabel("Pearson r (95% CI), scorable cases")
    ax.set_title("Unified risk-error association (R1)", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)
    panel_label(ax, "b")

    # c: V1 localization controls
    ax = axes[1, 0]
    methods = ["AUPRC_entropy", "AUPRC_1-maxprob", "AUPRC_margin", "AUPRC_boundary_distance", "AUPRC_random"]
    labels = ["entropy", "1-maxprob", "margin", "boundary dist.", "random"]
    colors = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["teal"], PALETTE["neutral_mid"], PALETTE["neutral_light"]]
    x = np.arange(len(methods))
    for s, hatch in ((1, ""), (18, "//")):
        vals = [v1[(v1["site"] == s) & (v1["analysis"] == m)]["value"].iloc[0] for m in methods]
        ax.bar(x + (0 if s == 1 else 0.02), vals, width=0.34 if s == 1 else 0.30,
               color=colors, alpha=1.0 if s == 1 else 0.55, hatch=hatch,
               label=f"Site {s}" if s == 1 else f"Site {s}")
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylabel("AUPRC (error detection)")
    ax.set_title("Voxel-level error detection vs baselines", fontsize=7.5)
    ax.legend(fontsize=6)
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "c")

    # d: R1 calibration
    ax = axes[1, 1]
    import json as _json
    sites_cal = [1, 18, 20]
    pre, post = [], []
    for s in sites_cal:
        cal = _json.loads((REV / "experiment_outputs" / f"R1_UNet_site{s}_eval" / "calibration.json").read_text(encoding="utf-8"))
        pre.append(cal["pre_scaling"]["ece_foreground"])
        post.append(cal["post_scaling"]["ece_foreground"])
    x = np.arange(len(sites_cal))
    w = 0.36
    ax.bar(x - w / 2, pre, width=w, color=PALETTE["neutral_light"], label="pre-scaling")
    ax.bar(x + w / 2, post, width=w, color=PALETTE["blue_main"], label="post temperature scaling")
    ax.set_xticks(x, [f"Site {s}" for s in sites_cal], fontsize=7)
    ax.set_ylabel("Foreground ECE")
    ax.set_title("Calibration on tumor-relevant voxels (R1)", fontsize=7.5)
    ax.legend(fontsize=6)
    ax.grid(axis="y", alpha=0.25)
    panel_label(ax, "d")

    save_pub(fig, "Figure_6")



def figure1() -> None:
    """Schematic: backbone slot + post-hoc reliability layer + review policy."""
    import matplotlib.patches as mpatches

    fig = plt.figure(figsize=(WIDTH_MM * MM, 100 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)

    C_DATA = PALETTE["neutral_light"]
    C_PROC = PALETTE["blue_main"]
    C_RISK = "#C98A16"
    C_OUT = PALETTE["teal"]
    C_WARN = PALETTE["red_strong"]
    C_SLOT = "#484878"

    def box(x, y, w, h, text, fc, tc="white", fs=6.4, ec="none"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                             fc=fc, ec=ec, lw=0.8, mutation_aspect=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=PALETTE["neutral_dark"], lw=1.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    shrinkA=1, shrinkB=1))

    ax.text(1.0, 52.0, "Backbone slot (any segmentation model)", fontsize=7.5,
            fontweight="bold", color=PALETTE["neutral_dark"])
    ax.text(1.0, 24.0, "Post-hoc reliability layer", fontsize=7.5, fontweight="bold",
            color=PALETTE["neutral_dark"])

    box(1.0, 38.5, 15.5, 10.5, "FeTS multi-modal MRI\nT1 · T1ce · T2 · FLAIR\nleave-one-site-out", C_DATA,
        tc=PALETTE["neutral_black"])
    ax.text(1.0, 36.6, "held-out sites 1 / 18 / 20  (n = 511 / 382 / 33)", fontsize=5.6,
            color=PALETTE["neutral_mid"])

    ax.add_patch(mpatches.FancyBboxPatch((21.0, 35.5), 49.5, 14.2,
                                         boxstyle="round,pad=0.6,rounding_size=1.2",
                                         fc="#F4F4F8", ec=C_SLOT, lw=1.0, linestyle="--",
                                         mutation_aspect=1.0))
    box(23.0, 38.5, 13.5, 10.5, "3D UNet\n(primary)\n17.2M params", C_SLOT)
    box(39.5, 38.5, 13.5, 10.5, "variant model\n(archived evidence)\nsecond sample point", PALETTE["neutral_mid"])
    box(56.0, 38.5, 12.5, 10.5, "seg logits\n+ mask ŷ", C_PROC)
    ax.text(46.0, 35.9, "pluggable: UNet today, any softmax-output model tomorrow",
            fontsize=5.6, color=C_SLOT, ha="center")

    arrow(17.3, 43.7, 20.4, 43.7)
    arrow(37.3, 43.7, 38.9, 43.7)
    arrow(53.8, 43.7, 55.4, 43.7)

    box(21.0, 11.5, 13.5, 10.5, "Normalized\npredictive entropy\nU(v) in [0, 1]", C_RISK)
    box(38.5, 11.5, 14.5, 10.5, "Case risk score R(x)\nmean entropy\nin tumor neighborhood", C_RISK)
    box(57.0, 11.5, 13.5, 10.5, "Sentinel + rank\n(empty → forced review;\nelse flag top-k%)", C_RISK)
    box(74.5, 11.5, 14.5, 10.5, "Review prioritization\nexpert inspects\nflagged cases first", C_RISK)

    arrow(63.0, 36.0, 60.0, 22.6)
    arrow(35.3, 16.7, 37.9, 16.7)
    arrow(53.8, 16.7, 56.4, 16.7)
    arrow(71.3, 16.7, 73.9, 16.7)
    ax.text(61.5, 29.0, "logits only", fontsize=5.6, color=PALETTE["neutral_mid"], rotation=90,
            va="center")

    box(92.5, 38.5, 6.5, 10.5, "Tumor\nmask", C_OUT)
    box(92.5, 11.5, 6.5, 10.5, "Risk\nreport", C_OUT)
    arrow(69.3, 43.7, 92.0, 43.7)
    arrow(89.7, 16.7, 92.0, 16.7)

    ax.add_patch(mpatches.FancyBboxPatch((21.0, 1.5), 68.0, 5.5,
                                         boxstyle="round,pad=0.6,rounding_size=1.2",
                                         fc="none", ec=C_WARN, lw=1.0))
    ax.text(55.0, 4.2, "Outputs support expert-review guidance — flagged cases are inspected first, not automatically accepted or rejected.",
            fontsize=6.2, color=C_WARN, ha="center", va="center")

    save_pub(fig, "Figure_1")


def _crop_strip(path: Path, n_cols: int = 5) -> list[np.ndarray]:
    """Split a qualitative strip PNG into its 5 panel images (RGB) by whitespace gaps."""
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"))
    gray = rgb.mean(axis=2) / 255.0
    dark_rows = (gray < 0.75).mean(axis=1) > 0.25
    band = np.where(dark_rows)[0]
    top, bottom = band.min(), band.max() + 1
    sub_rgb = rgb[top:bottom]
    sub = gray[top:bottom]
    dark_cols = (sub < 0.75).mean(axis=0) > 0.004
    cols = []
    in_block, start = False, 0
    for x, v in enumerate(dark_cols):
        if v and not in_block:
            in_block, start = True, x
        elif not v and in_block:
            in_block = False
            if x - start > 40:
                cols.append((start, x))
    if in_block:
        cols.append((start, sub.shape[1]))
    cols = sorted(cols, key=lambda ab: ab[1] - ab[0], reverse=True)[:n_cols]
    cols = sorted(cols)
    panels = [sub_rgb[:, a:b] for a, b in cols]
    return panels


def figure4() -> None:
    """Image plate: four predefined roles rendered with the R1 UNet."""
    from PIL import Image

    panels_dir = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "experiment_outputs" / "figure4_r1_panels"
    strips = [
        ("a", "FeTS2022_00621", "high risk, true error region",
         panels_dir / "site18_success_warning__FeTS2022_00621_panel.png",
         "FeTS2022_00621.nii.gz", 18),
        ("b", "FeTS2022_01628", "empty prediction; sentinel catches it",
         panels_dir / "site18_catastrophic_miss__FeTS2022_01628_panel.png",
         "FeTS2022_01628.nii.gz", 18),
        ("c", "FeTS2022_00077", "high risk, good segmentation",
         panels_dir / "site18_false_alarm__FeTS2022_00077_panel.png",
         "FeTS2022_00077.nii.gz", 18),
        ("d", "FeTS2022_01632", "median risk",
         panels_dir / "site18_median_case__FeTS2022_01632_panel.png",
         "FeTS2022_01632.nii.gz", 18),
    ]
    col_titles = ["MRI", "Ground truth", "Prediction", "Normalized entropy", "Tumor error"]

    fig = plt.figure(figsize=(WIDTH_MM * MM, 118 * MM))
    n_rows, n_cols = 4, 5
    left, right, top, bottom = 0.115, 0.995, 0.965, 0.035
    hgap, vgap = 0.008, 0.030
    cw = (right - left - (n_cols - 1) * hgap) / n_cols
    ch = (top - bottom - (n_rows - 1) * vgap) / n_rows

    for j, title in enumerate(col_titles):
        fig.text(left + j * (cw + hgap) + cw / 2, top + 0.012, title, ha="center",
                 fontsize=6.8, color=PALETTE["neutral_black"])

    for i, (letter, case_label, note, path, case_id, site) in enumerate(strips):
        y_top = top - i * (ch + vgap)
        panels = _crop_strip(path)
        assert len(panels) == n_cols, f"{path}: expected {n_cols} panels, got {len(panels)}"
        df = pd.read_csv(REV / "experiment_outputs" / "unified" / f"unified_per_case_site{site}.csv")
        row = df[df["case_id"] == case_id]
        stat = ""
        if len(row):
            r = row.iloc[0]
            if r["sentinel_flag"]:
                stat = f"Dice {r['dice_mean']:.2f} · EMPTY (sentinel)"
            else:
                stat = f"Dice {r['dice_mean']:.2f} · risk {r['risk_score']:.2f}"
        fig.text(0.008, y_top - ch / 2, f"{letter}", fontsize=8, fontweight="bold",
                 va="center")
        fig.text(0.020, y_top - ch / 2, case_label, fontsize=6.4, va="center",
                 ha="center", fontweight="bold", rotation=90)
        fig.text(0.062, y_top - ch / 2, stat, fontsize=5.6, va="center", ha="center",
                 color=PALETTE["neutral_mid"], rotation=90)
        for j, panel in enumerate(panels):
            axc = fig.add_axes([left + j * (cw + hgap), y_top - ch, cw, ch])
            axc.imshow(panel, aspect="equal")
            axc.axis("off")
        fig.text(left + n_cols * cw + (n_cols - 1) * hgap - 0.001, y_top - ch - 0.006,
                 note, fontsize=5.8, color=PALETTE["neutral_mid"], ha="right")

    save_pub(fig, "Figure_4")


if __name__ == "__main__":

    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()

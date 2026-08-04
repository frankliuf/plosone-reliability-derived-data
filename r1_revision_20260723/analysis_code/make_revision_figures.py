#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Regenerate Figure 5 (fix stale Panel C) and create new Figure 6
(reliability design analyses) for the revised manuscript.

Data inputs: statistical_outputs_extended T2/T3/T5/T6/T7/T8 tables.
Outputs: manuscript/figures/Figure_5.png (overwritten), Figure_6.png (new).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
STATS = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "statistical_outputs_extended"
FIGS = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "manuscript" / "figures"

BLUE, GRAY, GREEN, AMBER, RED = "#3D6B99", "#9AA3AB", "#2E7D32", "#C98A16", "#B03A2E"


def figure5() -> None:
    fig = plt.figure(figsize=(12.2, 6.6), dpi=190)
    fig.suptitle("Ablation evidence and claim boundary", fontsize=15, fontweight="bold")

    ax1 = fig.add_axes([0.07, 0.42, 0.42, 0.42])
    modes = ["A", "B", "C", "D"]
    vals = [0.8452, 0.8427, 0.8461, 0.8457]
    colors = [GRAY, GRAY, BLUE, GRAY]
    ax1.bar(modes, vals, color=colors, width=0.62)
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.0003, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax1.set_ylim(0.838, 0.8485)
    ax1.set_ylabel("Per-case mean Dice")
    ax1.set_title("Site 1 ablation: modest segmentation signal", fontsize=11)
    ax1.text(-0.45, 0.8495, "A", fontsize=13, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_axisbelow(True)

    ax2 = fig.add_axes([0.56, 0.42, 0.40, 0.42])
    rows = ["Mode A", "Mode B", "Mode C", "Mode D"]
    cols = ["Segmentation\nobjective", "Domain\nCE", "KL\nbottleneck", "Orthogonality\nregularizer"]
    mat = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=float)
    mat[mat == 0] = np.nan
    ax2.imshow(mat, cmap=matplotlib.colors.ListedColormap([BLUE]), aspect="auto", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax2.text(j, i, "yes" if mat[i, j] == 1 else "-", ha="center", va="center",
                     fontsize=9, color="white" if mat[i, j] == 1 else "#555555")
    ax2.set_xticks(range(4), cols, fontsize=8.5)
    ax2.set_yticks(range(4), rows, fontsize=9)
    ax2.set_title("Mode design matrix", fontsize=11)
    ax2.text(-0.75, -0.6, "B", fontsize=13, fontweight="bold")

    ax3 = fig.add_axes([0.0, 0.0, 1.0, 0.30])
    ax3.axis("off")
    ax3.text(0.035, 0.86, "C", fontsize=13, fontweight="bold")
    import textwrap
    boxes = [
        ("Supported by current evidence", GREEN,
         "Mode C is the strongest Site 1 variant, with a small statistically "
         "supported WT/TC gain. Sites 1, 18, and 20 reveal deployment "
         "heterogeneity. Entropy-risk prioritizes low-performing cases on two "
         "large sites; the protocol is model-agnostic."),
        ("Conservative interpretation", AMBER,
         "Risk score is a review-priority cue, not calibrated clinical safety. "
         "Site 18: Mode C does not beat UNet. Site 20 shows the limitation "
         "under small high-performing target-site conditions."),
        ("Not claimed yet", RED,
         "Full 23-site generalization, boundary superiority on large sites, "
         "calibrated per-case uncertainty, and multi-seed training-run "
         "variability remain future work."),
    ]
    for k, (title, color, text) in enumerate(boxes):
        x0 = 0.035 + k * 0.325
        ax3.add_patch(plt.Rectangle((x0, 0.06), 0.295, 0.66, fill=False, edgecolor=color, lw=1.8))
        ax3.text(x0 + 0.012, 0.60, title, fontsize=10, fontweight="bold", color=color)
        ax3.text(x0 + 0.012, 0.50, textwrap.fill(text, width=46), fontsize=8.2,
                 va="top", color="#333333")
    fig.savefig(FIGS / "Figure_5.png", bbox_inches="tight")
    plt.close(fig)


def figure6() -> None:
    t8 = pd.read_csv(STATS / "T8_topk_aggregation_sweep.csv")
    t3 = pd.read_csv(STATS / "T3_risk_score_analysis.csv")
    t5 = pd.read_csv(STATS / "T5_error_localization.csv")
    t7 = pd.read_csv(STATS / "T7_calibration.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=190)
    fig.suptitle("Reliability-layer design analyses", fontsize=15, fontweight="bold")

    # A: aggregation sweep
    ax = axes[0, 0]
    for site, marker in ((1, "o"), (18, "s")):
        sub = t8[t8["site"] == site].copy()
        ks = [0.01, 0.025, 0.05, 0.1, 0.2, 1.0]
        r = sub[sub["score"].str.startswith("top-")]["pearson_r"].to_numpy()
        auc = sub[sub["score"].str.startswith("top-")]["auc_bottom20"].to_numpy()
        ax.plot(range(6), r, marker=marker, label=f"Site {site}: Pearson r", lw=1.6)
        ax.plot(range(6), auc, marker=marker, ls="--", label=f"Site {site}: AUC", lw=1.4)
    vol = t8[t8["score"] == "entropy_mean_volume"]
    for site, marker in ((1, "o"), (18, "s")):
        v = vol[vol["site"] == site].iloc[0]
        ax.scatter([6], [v["pearson_r"]], marker=marker, color="#B03A2E", zorder=5)
        ax.scatter([6], [v["auc_bottom20"]], marker=marker, facecolor="none", edgecolor="#B03A2E", zorder=5)
    ax.scatter([], [], marker="o", color="#B03A2E", label="Whole-volume mean r")
    ax.scatter([], [], marker="o", facecolor="none", edgecolor="#B03A2E", label="Whole-volume mean AUC")
    ax.set_xticks(list(range(7)), ["1%", "2.5%", "5%", "10%", "20%", "100%", "vol\nmean"], fontsize=8.5)
    ax.set_xlabel("Aggregation fraction k (top-k% entropy voxels in tumor neighborhood)")
    ax.set_ylabel("Association with segmentation error")
    ax.set_title("A. Aggregation-fraction sweep", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.3)

    # B: model-agnostic reliability
    ax = axes[0, 1]
    order = [("C_site1", "Mode C\nSite 1"), ("A_site1", "Mode A\nSite 1"),
             ("C_site18", "Mode C\nSite 18"), ("A_site18", "Mode A\nSite 18"),
             ("UNet_site18", "UNet\nSite 18")]
    ys, xs, xerr, cols = [], [], [], []
    for i, (run, label) in enumerate(order):
        row = t3[t3["run"] == run].iloc[0]
        ys.append(label)
        xs.append(row["pearson_r"])
        xerr.append(row["pearson_r"] - row["pearson_ci_lo"])
        cols.append(BLUE if "C_" in run else GRAY)
    ax.barh(ys, xs, xerr=xerr, color=cols, capsize=4, height=0.6)
    for i, v in enumerate(xs):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 0.62)
    ax.set_xlabel("Pearson r (risk vs 1-Dice), 95% CI")
    ax.set_title("B. Risk-error association across model variants", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    # C: error localization
    ax = axes[1, 0]
    labels, means, sds = [], [], []
    for _, row in t5.iterrows():
        cov, sd = row["tumor_error_high_entropy_fraction"].split(" ± ")
        labels.append(row["run"].replace("_", "\n"))
        means.append(float(cov))
        sds.append(float(sd))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sds, color=[BLUE if "C_" in l else GRAY for l in labels],
           capsize=3, width=0.65, error_kw={"alpha": 0.5})
    ax.axhline(0.20, color=RED, ls="--", lw=1.2, label="20% baseline")
    for i, m in enumerate(means):
        ax.text(i, m + 0.02, f"{m:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Fraction of tumor-error voxels covered")
    ax.set_title("C. Voxel-level error localization (mean ± SD)", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    # D: calibration
    ax = axes[1, 1]
    labels = [r["run"].replace("_", "\n") for _, r in t7.iterrows()]
    pre = t7["ece_fg_pre"].to_numpy()
    post = t7["ece_fg_post"].to_numpy()
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, pre, width=w, color=GRAY, label="Pre-scaling")
    ax.bar(x + w / 2, post, width=w, color=BLUE, label="Post temperature scaling")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Foreground ECE")
    ax.set_title("D. Calibration on tumor-relevant voxels", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGS / "Figure_6.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figure5()
    figure6()
    print("[OK] Figure_5.png regenerated, Figure_6.png created ->", FIGS)

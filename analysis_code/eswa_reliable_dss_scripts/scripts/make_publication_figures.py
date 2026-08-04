#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create publication-style figures for the ESWA manuscript."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


ROOT = Path(r"D:\paper4\experiments\eswa_reliable_dss")
OUT = ROOT / "publication_figures"
RUNS = {
    1: ROOT / "ablation_C_site1_entropy_risk_fast",
    18: ROOT / "ablation_C_site18_entropy_risk_fast",
    20: ROOT / "ablation_C_site20_entropy_risk",
}

SITE_META = {
    1: {"cases": 511, "best_val": 0.8456, "best_epoch": 50},
    18: {"cases": 382, "best_val": 0.8173, "best_epoch": 65},
    20: {"cases": 33, "best_val": 0.9167, "best_epoch": 75},
}

ABLATION = pd.DataFrame(
    [
        {"mode": "A", "best_val": 0.8445, "epoch": 68, "mean_dice": 0.8452},
        {"mode": "B", "best_val": 0.8418, "epoch": 60, "mean_dice": 0.8427},
        {"mode": "C", "best_val": 0.8456, "epoch": 50, "mean_dice": 0.8461},
        {"mode": "D", "best_val": 0.8451, "epoch": 40, "mean_dice": 0.8457},
    ]
)

BOOTSTRAP = {
    1: {
        "pearson": (0.3606, 0.2882, 0.4349),
        "spearman": (0.4550, 0.3834, 0.5242),
        "coverage": (0.398, 0.329, 0.485),
        "enrichment": 1.99,
    },
    18: {
        "pearson": (0.3604, 0.1331, 0.5634),
        "spearman": (0.5690, 0.4859, 0.6460),
        "coverage": (0.455, 0.380, 0.553),
        "enrichment": 2.27,
    },
    20: {
        "pearson": (-0.0316, -0.2196, 0.3776),
        "spearman": (0.1066, -0.2385, 0.4486),
        "coverage": (0.286, 0.000, 0.500),
        "enrichment": 1.43,
    },
}

COLORS = {
    "ink": "#1f2933",
    "muted": "#64748b",
    "grid": "#d8dee9",
    "blue": "#2f5f98",
    "blue2": "#6f9fd8",
    "green": "#2f855a",
    "amber": "#d97706",
    "red": "#b91c1c",
    "gray": "#9ca3af",
    "panel": "#f8fafc",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )


def read_data() -> tuple[pd.DataFrame, dict[int, dict]]:
    frames = []
    summaries = {}
    for site, run_dir in RUNS.items():
        df = pd.read_csv(run_dir / "entropy_risk_per_case.csv")
        df["site"] = site
        df["seg_error"] = 1.0 - df["dice_mean"]
        frames.append(df)
        with open(run_dir / "entropy_risk_summary.json", encoding="utf-8") as f:
            summaries[site] = json.load(f)
    return pd.concat(frames, ignore_index=True), summaries


def save(fig: plt.Figure, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def figure_cross_center(df: pd.DataFrame, summaries: dict[int, dict]) -> Path:
    fig = plt.figure(figsize=(12.6, 7.2), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.34, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    sites = [1, 18, 20]
    means = [df.loc[df.site == s, "dice_mean"].mean() for s in sites]
    sems = [df.loc[df.site == s, "dice_mean"].sem() for s in sites]
    x = np.arange(len(sites))
    bars = ax1.bar(x, means, yerr=sems, capsize=4, color=[COLORS["blue"], COLORS["blue"], COLORS["green"]], width=0.58)
    ax1.set_xticks(x, [f"Site {s}\nN={SITE_META[s]['cases']}" for s in sites])
    ax1.set_ylim(0.74, 0.96)
    ax1.set_ylabel("Mean Dice")
    ax1.set_title("Cross-center segmentation performance")
    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.7, alpha=0.8)
    for bar, val in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.4f}", ha="center", va="bottom", fontweight="bold")
    panel_label(ax1, "A")

    heat = np.array(
        [
            [summaries[s]["target_summary"][f"dice_class_{c}_mean"] for c in (1, 2, 3)]
            for s in sites
        ]
    )
    im = ax2.imshow(heat, cmap="YlGnBu", vmin=0.70, vmax=0.97, aspect="auto")
    ax2.set_xticks([0, 1, 2], ["Class 1", "Class 2", "Class 3"])
    ax2.set_yticks([0, 1, 2], [f"Site {s}" for s in sites])
    ax2.set_title("Class-index Dice profile")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax2.text(j, i, f"{heat[i, j]:.3f}", ha="center", va="center", color="#0f172a", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Dice")
    panel_label(ax2, "B")

    data = [df.loc[df.site == s, "dice_mean"].values for s in sites]
    parts = ax3.violinplot(data, positions=x, showmeans=False, showmedians=False, widths=0.75)
    for idx, body in enumerate(parts["bodies"]):
        body.set_facecolor([COLORS["blue"], COLORS["blue2"], COLORS["green"]][idx])
        body.set_edgecolor("white")
        body.set_alpha(0.55)
    bp = ax3.boxplot(data, positions=x, widths=0.28, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor(COLORS["ink"])
    for median in bp["medians"]:
        median.set_color(COLORS["red"])
        median.set_linewidth(1.4)
    rng = np.random.default_rng(7)
    for i, vals in enumerate(data):
        take = vals if len(vals) <= 80 else rng.choice(vals, size=80, replace=False)
        ax3.scatter(rng.normal(x[i], 0.045, len(take)), take, s=7, color=COLORS["ink"], alpha=0.18, linewidth=0)
    ax3.set_xticks(x, [f"Site {s}" for s in sites])
    ax3.set_ylim(0.20, 1.02)
    ax3.set_ylabel("Per-case Dice")
    ax3.set_title("Per-case heterogeneity")
    ax3.grid(axis="y", color=COLORS["grid"], linewidth=0.7, alpha=0.8)
    panel_label(ax3, "C")

    low = [summaries[s]["risk_groups"]["low"]["dice_mean_mean"] for s in sites]
    med = [summaries[s]["risk_groups"]["medium"]["dice_mean_mean"] for s in sites]
    high = [summaries[s]["risk_groups"]["high"]["dice_mean_mean"] for s in sites]
    width = 0.23
    ax4.bar(x - width, low, width, label="Low risk", color=COLORS["green"])
    ax4.bar(x, med, width, label="Medium risk", color=COLORS["amber"])
    ax4.bar(x + width, high, width, label="High risk", color=COLORS["red"])
    ax4.set_xticks(x, [f"Site {s}" for s in sites])
    ax4.set_ylim(0.70, 0.99)
    ax4.set_ylabel("Mean Dice")
    ax4.set_title("Risk-stratified segmentation quality")
    ax4.grid(axis="y", color=COLORS["grid"], linewidth=0.7, alpha=0.8)
    ax4.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    panel_label(ax4, "D")

    fig.suptitle("Representative leave-one-site-out evidence chain", y=0.99, fontweight="bold", color=COLORS["ink"])
    return save(fig, "figure2_cross_center_evidence.png")


def figure_reliability(df: pd.DataFrame, summaries: dict[int, dict]) -> Path:
    fig = plt.figure(figsize=(12.6, 7.8), dpi=220)
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.3)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    sites = [1, 18, 20]
    for idx, (ax, site) in enumerate(zip(axes, sites)):
        sub = df[df.site == site]
        colors = sub["risk_group"].map({"low": COLORS["green"], "medium": COLORS["amber"], "high": COLORS["red"]})
        ax.scatter(sub["risk_score"], sub["seg_error"], s=12, c=colors, alpha=0.55, edgecolor="none")
        if len(sub) > 2:
            coef = np.polyfit(sub["risk_score"], sub["seg_error"], 1)
            xs = np.linspace(sub["risk_score"].min(), sub["risk_score"].max(), 100)
            ax.plot(xs, coef[0] * xs + coef[1], color=COLORS["ink"], linewidth=1.4)
        r = BOOTSTRAP[site]["pearson"][0]
        rho = BOOTSTRAP[site]["spearman"][0]
        ax.set_title(f"Site {site}: r={r:.2f}, rho={rho:.2f}")
        ax.set_xlabel("Entropy-risk score")
        ax.set_ylabel("1 - Dice" if idx == 0 else "")
        ax.grid(color=COLORS["grid"], linewidth=0.7, alpha=0.7)
        panel_label(ax, chr(ord("A") + idx))

    coverages = np.array([BOOTSTRAP[s]["coverage"][0] for s in sites])
    lows = np.array([BOOTSTRAP[s]["coverage"][1] for s in sites])
    highs = np.array([BOOTSTRAP[s]["coverage"][2] for s in sites])
    x = np.arange(len(sites))
    ax4.bar(x, coverages, color=[COLORS["blue"], COLORS["blue"], COLORS["gray"]], width=0.55)
    ax4.errorbar(x, coverages, yerr=[coverages - lows, highs - coverages], fmt="none", ecolor=COLORS["ink"], capsize=4, linewidth=1)
    ax4.axhline(0.20, color=COLORS["red"], linestyle="--", linewidth=1.1, label="Random 20%")
    for i, val in enumerate(coverages):
        ax4.text(i, val + 0.025, f"{val * 100:.1f}%", ha="center", fontweight="bold")
    ax4.set_xticks(x, [f"Site {s}" for s in sites])
    ax4.set_ylim(0, 0.62)
    ax4.set_ylabel("Lowest-Dice cases captured")
    ax4.set_title("Top-20% review coverage")
    ax4.grid(axis="y", color=COLORS["grid"], linewidth=0.7, alpha=0.7)
    ax4.legend(frameon=False, loc="upper right")
    panel_label(ax4, "D")

    metrics = ["Pearson r", "Spearman rho"]
    y = np.arange(len(metrics))
    offsets = [-0.23, 0.0, 0.23]
    for off, site, color in zip(offsets, sites, [COLORS["blue"], COLORS["blue2"], COLORS["gray"]]):
        vals = [BOOTSTRAP[site]["pearson"][0], BOOTSTRAP[site]["spearman"][0]]
        lo = [BOOTSTRAP[site]["pearson"][1], BOOTSTRAP[site]["spearman"][1]]
        hi = [BOOTSTRAP[site]["pearson"][2], BOOTSTRAP[site]["spearman"][2]]
        ax5.errorbar(vals, y + off, xerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)],
                     fmt="o", color=color, capsize=3, label=f"Site {site}")
    ax5.axvline(0, color=COLORS["muted"], linewidth=0.9)
    ax5.set_yticks(y, metrics)
    ax5.set_xlim(-0.35, 0.75)
    ax5.set_xlabel("Correlation with 1 - Dice")
    ax5.set_title("Risk-error association with 95% CI")
    ax5.grid(axis="x", color=COLORS["grid"], linewidth=0.7, alpha=0.7)
    ax5.legend(frameon=False, loc="lower right")
    panel_label(ax5, "E")

    labels = [f"Site {s}" for s in sites]
    enrich = [BOOTSTRAP[s]["enrichment"] for s in sites]
    ax6.barh(labels, enrich, color=[COLORS["blue"], COLORS["blue"], COLORS["gray"]], height=0.48)
    ax6.axvline(1.0, color=COLORS["red"], linestyle="--", linewidth=1.1)
    for i, val in enumerate(enrich):
        ax6.text(val + 0.05, i, f"{val:.2f}x", va="center", fontweight="bold")
    ax6.set_xlim(0, 2.65)
    ax6.set_xlabel("Enrichment over random review")
    ax6.set_title("Review-efficiency gain")
    ax6.grid(axis="x", color=COLORS["grid"], linewidth=0.7, alpha=0.7)
    panel_label(ax6, "F")

    fig.suptitle("Entropy-risk reliability analysis", y=0.99, fontweight="bold", color=COLORS["ink"])
    return save(fig, "figure3_entropy_reliability_analysis.png")


def figure_ablation_and_system_boundary() -> Path:
    fig = plt.figure(figsize=(12.6, 6.6), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.42, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    modes = ABLATION["mode"].tolist()
    x = np.arange(len(modes))
    vals = ABLATION["mean_dice"].values
    colors = [COLORS["gray"], COLORS["gray"], COLORS["blue"], COLORS["gray"]]
    ax1.bar(x, vals, color=colors, width=0.58)
    ax1.set_xticks(x, modes)
    ax1.set_ylim(0.838, 0.849)
    ax1.set_ylabel("Per-case mean Dice")
    ax1.set_title("Site 1 ablation: modest segmentation signal")
    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.7, alpha=0.8)
    for i, val in enumerate(vals):
        ax1.text(i, val + 0.00035, f"{val:.4f}", ha="center", fontweight="bold")
    panel_label(ax1, "A")

    components = ["Segmentation\nobjective", "Domain\nCE", "KL\nbottleneck", "Orthogonality\nregularizer"]
    matrix = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 1, 1],
        ]
    )
    ax2.imshow(matrix, cmap=matplotlib.colors.ListedColormap(["#eef2f7", COLORS["blue"]]), aspect="auto")
    ax2.set_xticks(np.arange(len(components)), components)
    ax2.set_yticks(np.arange(len(modes)), [f"Mode {m}" for m in modes])
    ax2.set_title("Mode design matrix")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax2.text(j, i, "yes" if matrix[i, j] else "-", ha="center", va="center",
                     color="white" if matrix[i, j] else COLORS["muted"], fontweight="bold")
    panel_label(ax2, "B")

    ax3.axis("off")
    ax3.set_title("Decision-support boundary used in the manuscript", loc="left", pad=10, fontweight="bold")
    cards = [
        (
            "Supported by current evidence",
            "Mode C is the strongest Site 1 variant. Sites 1, 18, and 20 reveal deployment heterogeneity. Entropy-risk prioritizes low-performing cases on two large sites.",
            COLORS["green"],
        ),
        (
            "Conservative interpretation",
            "Risk score is a review-priority cue, not calibrated clinical safety. Site 20 shows the limitation under small high-performing target-site conditions.",
            COLORS["amber"],
        ),
        (
            "Not claimed yet",
            "Full 23-site generalization, boundary superiority on large sites, calibrated uncertainty, and Mode A-vs-C reliability-map superiority remain future analyses.",
            COLORS["red"],
        ),
    ]
    for i, (title, body, color) in enumerate(cards):
        x0 = 0.02 + i * 0.325
        rect = plt.Rectangle((x0, 0.08), 0.30, 0.72, transform=ax3.transAxes, facecolor="#ffffff",
                             edgecolor=color, linewidth=1.6)
        ax3.add_patch(rect)
        ax3.text(x0 + 0.02, 0.70, title, transform=ax3.transAxes, fontsize=10, fontweight="bold", color=color)
        ax3.text(
            x0 + 0.02,
            0.56,
            textwrap.fill(body, width=43),
            transform=ax3.transAxes,
            fontsize=8.0,
            color=COLORS["ink"],
            va="top",
            linespacing=1.35,
        )
    panel_label(ax3, "C")

    fig.suptitle("Ablation evidence and claim boundary", y=0.99, fontweight="bold", color=COLORS["ink"])
    return save(fig, "figure5_ablation_claim_boundary.png")


def main() -> None:
    apply_style()
    df, summaries = read_data()
    outputs = [
        figure_cross_center(df, summaries),
        figure_reliability(df, summaries),
        figure_ablation_and_system_boundary(),
    ]
    print("Generated publication figures:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()

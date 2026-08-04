#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot ESWA entropy-risk result figures from completed CSV/JSON outputs."""
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(r"D:\paper4\experiments\eswa_reliable_dss")
OUTPUT_DIR = ROOT / "result_figures"
RUNS = {
    1: ROOT / "ablation_C_site1_entropy_risk_fast",
    18: ROOT / "ablation_C_site18_entropy_risk_fast",
    20: ROOT / "ablation_C_site20_entropy_risk",
}


def read_rows(run_dir: Path) -> List[Dict[str, object]]:
    rows = []
    with open(run_dir / "entropy_risk_per_case.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "case_id": row["case_id"],
                "risk_score": float(row["risk_score"]),
                "dice_mean": float(row["dice_mean"]),
                "risk_group": row["risk_group"],
            })
    return rows


def read_summary(run_dir: Path) -> Dict[str, object]:
    with open(run_dir / "entropy_risk_summary.json", encoding="utf-8") as f:
        return json.load(f)


def plot_scatter(data: Dict[int, List[Dict[str, object]]]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), dpi=180, sharey=True)
    for ax, (site, rows) in zip(axes, data.items()):
        x = np.asarray([row["risk_score"] for row in rows], dtype=float)
        y = 1.0 - np.asarray([row["dice_mean"] for row in rows], dtype=float)
        ax.scatter(x, y, s=10, alpha=0.55, color="#355c7d", edgecolor="none")
        if len(x) > 2 and np.std(x) > 0:
            coef = np.polyfit(x, y, 1)
            xs = np.linspace(float(x.min()), float(x.max()), 100)
            ax.plot(xs, coef[0] * xs + coef[1], color="#c0392b", linewidth=1.4)
        corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 else float("nan")
        ax.set_title(f"Site {site} (r={corr:.2f})", fontsize=10)
        ax.set_xlabel("Entropy-risk score")
        ax.grid(True, linewidth=0.35, alpha=0.3)
    axes[0].set_ylabel("Segmentation error (1 - Dice)")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "risk_vs_error_scatter.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_group_dice(data: Dict[int, List[Dict[str, object]]]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), dpi=180, sharey=True)
    groups = ["low", "medium", "high"]
    colors = ["#2ca25f", "#fdae61", "#de2d26"]
    for ax, (site, rows) in zip(axes, data.items()):
        values = [
            [float(row["dice_mean"]) for row in rows if row["risk_group"] == group]
            for group in groups
        ]
        bp = ax.boxplot(values, tick_labels=["Low", "Medium", "High"], patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
        for median in bp["medians"]:
            median.set_color("#111111")
            median.set_linewidth(1.2)
        means = [np.mean(v) if v else np.nan for v in values]
        ax.plot([1, 2, 3], means, marker="o", color="#222222", linewidth=1.2, markersize=3)
        ax.set_title(f"Site {site}", fontsize=10)
        ax.set_xlabel("Risk group")
        ax.grid(True, axis="y", linewidth=0.35, alpha=0.3)
    axes[0].set_ylabel("Mean Dice")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "risk_group_dice_boxplot.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_review_coverage(summaries: Dict[int, Dict[str, object]]) -> Path:
    sites = list(summaries.keys())
    coverage = [summaries[s]["expert_review_policy"]["failure_coverage"] for s in sites]
    fig, ax = plt.subplots(figsize=(5.8, 3.5), dpi=180)
    bars = ax.bar([str(s) for s in sites], coverage, color=["#355c7d", "#355c7d", "#9e9e9e"], width=0.55)
    ax.axhline(0.20, color="#c0392b", linestyle="--", linewidth=1.2, label="Random 20% review")
    for bar, val in zip(bars, coverage):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val * 100:.1f}%",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(0.55, max(coverage) + 0.08))
    ax.set_xlabel("Held-out site")
    ax.set_ylabel("Lowest-Dice cases captured")
    ax.set_title("Top-20% entropy-risk review policy", fontsize=10)
    ax.grid(True, axis="y", linewidth=0.35, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "top20_review_coverage.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    data = {site: read_rows(run_dir) for site, run_dir in RUNS.items()}
    summaries = {site: read_summary(run_dir) for site, run_dir in RUNS.items()}
    outputs = [
        plot_scatter(data),
        plot_group_dice(data),
        plot_review_coverage(summaries),
    ]
    print("Generated result figures:")
    for out in outputs:
        print(out)


if __name__ == "__main__":
    main()

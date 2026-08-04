from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


OUT_DIR = Path(r"D:\paper4\experiments\eswa_reliable_dss\result_figures")
OUT_PATH = OUT_DIR / "figure1_system_architecture.png"

INK = "#1f2933"
MUTED = "#64748b"
BLUE = "#2f5f98"
TEAL = "#0f766e"
GREEN = "#2f855a"
AMBER = "#d97706"
RED = "#b91c1c"
PANEL = "#ffffff"
GRID = "#d8dee9"
PALE_BLUE = "#e8f2ff"
PALE_GREEN = "#e8f7ef"
PALE_AMBER = "#fff4df"
PALE_RED = "#fff0f0"


def add_panel(ax, xy, wh, title, face=PANEL, title_x_frac=0.02):
    x, y = xy
    w, h = wh
    panel = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.4,
        edgecolor=INK,
        facecolor=face,
    )
    ax.add_patch(panel)
    if title:
        ax.text(x + title_x_frac * w, y + h - 0.055, title, ha="left", va="center", fontsize=11.2, fontweight="bold", color=INK)
    return panel


def add_box(ax, xy, wh, text, face, edge="#94a3b8", fontsize=8.4, weight="normal", radius=0.016):
    x, y = xy
    w, h = wh
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.01,rounding_size={radius}",
        linewidth=1.1,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=INK, fontweight=weight)
    return box


def add_arrow(ax, start, end, color=INK, rad=0.0, lw=1.4, scale=15):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def mri_icon(ax, x, y, scale=1.0):
    colors = ["#dbeafe", "#bfdbfe", "#93c5fd", "#60a5fa"]
    for i, c in enumerate(colors):
        ax.add_patch(Rectangle((x + i * 0.015 * scale, y - i * 0.010 * scale), 0.105 * scale, 0.075 * scale,
                               facecolor=c, edgecolor=INK, linewidth=0.8, alpha=0.95))
        ax.add_patch(Circle((x + 0.052 * scale + i * 0.015 * scale, y + 0.037 * scale - i * 0.010 * scale),
                            0.024 * scale, facecolor="#1e3a8a", edgecolor="white", linewidth=0.5, alpha=0.88))
        ax.add_patch(Circle((x + 0.066 * scale + i * 0.015 * scale, y + 0.041 * scale - i * 0.010 * scale),
                            0.010 * scale, facecolor="#f97316", edgecolor="none", alpha=0.95))


def small_bar_chart(ax, x, y, w=0.13, h=0.10):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=GRID, linewidth=0.8))
    vals = [0.36, 0.53, 0.46, 0.78, 0.62]
    for i, val in enumerate(vals):
        bx = x + 0.015 + i * (w - 0.03) / len(vals)
        bw = (w - 0.05) / len(vals)
        ax.add_patch(Rectangle((bx, y + 0.012), bw, h * val, facecolor=[BLUE, TEAL, AMBER, GREEN, RED][i], alpha=0.85))


def mini_scatter(ax, x, y, w=0.16, h=0.105):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=GRID, linewidth=0.8))
    rng = np.random.default_rng(5)
    pts_x = rng.normal(0.55, 0.20, 38).clip(0.08, 0.95)
    pts_y = (0.25 + 0.45 * pts_x + rng.normal(0, 0.14, 38)).clip(0.08, 0.95)
    for px, py in zip(pts_x, pts_y):
        ax.plot(x + px * w, y + py * h, "o", ms=2.1, color=BLUE, alpha=0.55)
    ax.plot([x + 0.08 * w, x + 0.92 * w], [y + 0.20 * h, y + 0.78 * h], color=RED, lw=1.0)


def heatmap_icon(ax, x, y, w=0.12, h=0.095):
    arr = np.array([[0.2, 0.35, 0.55], [0.28, 0.62, 0.78], [0.44, 0.68, 0.93]])
    ax.imshow(arr, extent=(x, x + w, y, y + h), cmap="YlOrRd", vmin=0, vmax=1, interpolation="nearest", zorder=3)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=INK, linewidth=0.8, zorder=4))


def report_icon(ax, x, y, w=0.16, h=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor="#f8fafc", edgecolor=BLUE, linewidth=1.3))
    ax.text(x + 0.018, y + h - 0.028, "AI report", ha="left", va="center", fontsize=8.5, fontweight="bold", color=BLUE)
    for i, c in enumerate([GREEN, AMBER, RED]):
        ax.add_patch(Circle((x + 0.026, y + h - 0.055 - i * 0.026), 0.006, facecolor=c, edgecolor="none"))
        ax.plot([x + 0.04, x + w - 0.018], [y + h - 0.055 - i * 0.026] * 2, color=GRID, lw=1.2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(13.8, 8.0), dpi=260)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "Workflow of the reliability-aware decision-support system",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color=INK)
    ax.text(0.5, 0.925, "From multi-center MRI inputs to segmentation, reliability analysis, and expert-review guidance",
            ha="center", va="center", fontsize=10.2, color=MUTED)

    add_panel(ax, (0.035, 0.54), (0.41, 0.33), "Benchmarking Dataset", "#fbfdff")
    mri_icon(ax, 0.065, 0.70, 1.25)
    ax.text(0.065, 0.655, "Multi-modal MRI\nT1 / T1ce / T2 / FLAIR", ha="left", va="top", fontsize=8.6, color=INK)
    add_arrow(ax, (0.205, 0.73), (0.272, 0.73), color=MUTED, scale=14)
    add_box(ax, (0.275, 0.675), (0.13, 0.105), "FeTS\nleave-one-site-out", PALE_BLUE, BLUE, fontsize=8.5, weight="bold")
    for i, (cx, cy) in enumerate([(0.298, 0.635), (0.335, 0.615), (0.372, 0.635)]):
        ax.add_patch(Circle((cx, cy), 0.018, facecolor=[BLUE, TEAL, AMBER][i], edgecolor="white", linewidth=1.0))
        ax.text(cx, cy, str([1, 18, 20][i]), ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    ax.text(0.275, 0.585, "Representative target sites\nN = 511 / 382 / 33", ha="left", va="center", fontsize=8.0, color=MUTED)

    add_panel(ax, (0.555, 0.54), (0.41, 0.33), "Segmentation System", "#fbfdff")
    add_box(ax, (0.585, 0.755), (0.105, 0.065), "DTCWT\nsubbands", PALE_BLUE, BLUE, fontsize=8.0, weight="bold")
    add_arrow(ax, (0.692, 0.787), (0.728, 0.787), color=MUTED, scale=13)
    add_box(ax, (0.73, 0.745), (0.125, 0.085), "Amplitude\ninformation\nbottleneck", PALE_GREEN, GREEN, fontsize=7.6, weight="bold")
    add_arrow(ax, (0.858, 0.787), (0.895, 0.787), color=MUTED, scale=13)
    add_box(ax, (0.595, 0.625), (0.13, 0.075), "FiLM modulation\nscale + shift", "#fff7cc", AMBER, fontsize=8.0)
    add_box(ax, (0.78, 0.625), (0.14, 0.075), "3D segmentation\nbackbone", "#ede9fe", "#7c3aed", fontsize=8.0)
    add_arrow(ax, (0.79, 0.745), (0.682, 0.70), color=MUTED, rad=0.1, scale=13)
    add_arrow(ax, (0.725, 0.662), (0.78, 0.662), color=MUTED, scale=13)

    add_panel(ax, (0.035, 0.14), (0.41, 0.33), "Reliability Evaluation", "#fbfdff")
    heatmap_icon(ax, 0.07, 0.29, 0.11, 0.085)
    ax.text(0.07, 0.265, "Voxel entropy map", ha="left", va="top", fontsize=8.3, color=INK)
    add_arrow(ax, (0.19, 0.333), (0.252, 0.333), color=MUTED, scale=13)
    add_box(ax, (0.255, 0.29), (0.13, 0.085), "Case risk score\nmean top 5%\nentropy", "#ffedd5", AMBER, fontsize=7.5, weight="bold")
    mini_scatter(ax, 0.075, 0.175, 0.15, 0.085)
    small_bar_chart(ax, 0.265, 0.175, 0.13, 0.085)
    ax.text(0.075, 0.155, "Risk-error association", ha="left", va="top", fontsize=7.8, color=MUTED)
    ax.text(0.265, 0.155, "Top-20% review coverage", ha="left", va="top", fontsize=7.8, color=MUTED)

    add_panel(ax, (0.555, 0.14), (0.41, 0.33), "Recommendations & Requirements", "#fbfdff", title_x_frac=0.08)
    add_box(ax, (0.585, 0.315), (0.155, 0.07), "For clinicians\nprioritize high-risk\ncases for review", PALE_AMBER, AMBER, fontsize=7.4, weight="bold")
    add_box(ax, (0.77, 0.315), (0.155, 0.07), "For developers\nreport site-level\nreliability", PALE_BLUE, BLUE, fontsize=7.4, weight="bold")
    add_box(ax, (0.625, 0.19), (0.26, 0.085), "Do not use entropy-risk as\na stand-alone clinical safety certificate", PALE_RED, RED, fontsize=8.0, weight="bold")
    add_arrow(ax, (0.662, 0.315), (0.755, 0.277), color=AMBER, rad=0.2, scale=12)
    add_arrow(ax, (0.847, 0.315), (0.792, 0.277), color=BLUE, rad=-0.2, scale=12)

    # Central output object, matching the sample's central workflow hub.
    add_box(ax, (0.43, 0.415), (0.15, 0.13), "Tumor mask\n+\ncase risk score", "#eef6ff", BLUE, fontsize=8.8, weight="bold", radius=0.02)
    add_arrow(ax, (0.445, 0.705), (0.49, 0.545), color=INK, rad=-0.08, lw=1.5, scale=16)
    add_arrow(ax, (0.555, 0.705), (0.535, 0.545), color=INK, rad=0.08, lw=1.5, scale=16)
    add_arrow(ax, (0.385, 0.36), (0.455, 0.415), color=INK, rad=-0.08, lw=1.5, scale=16)
    add_arrow(ax, (0.58, 0.435), (0.625, 0.292), color=INK, rad=-0.08, lw=1.5, scale=16)

    ax.text(
        0.5,
        0.065,
        "The workflow reports tumor masks and review-priority cues. High-risk outputs trigger expert inspection rather than automatic acceptance.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=MUTED,
    )
    ax.set_aspect("auto")

    fig.savefig(OUT_PATH, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT_PATH)


if __name__ == "__main__":
    main()

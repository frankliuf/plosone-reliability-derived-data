from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


PANEL_DIR = Path(r"D:\paper4\experiments\eswa_reliable_dss\qualitative_panels")
OUT_DIR = Path(r"D:\paper4\experiments\eswa_reliable_dss\result_figures")
OUT_PATH = OUT_DIR / "figure4_qualitative_reliability_cases.png"

CASES = [
    ("Site 18, FeTS2022_01566: interpretable high-risk review example", PANEL_DIR / "site18_FeTS2022_01566_panel.png"),
    ("Site 1, FeTS2022_01293: visible tumor-error pattern with entropy cue", PANEL_DIR / "site1_FeTS2022_01293_panel.png"),
    ("Site 20, FeTS2022_00442: limitation case for small high-performing site", PANEL_DIR / "site20_FeTS2022_00442_panel.png"),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(CASES), 1, figsize=(15, 10.8), dpi=180)
    if len(CASES) == 1:
        axes = [axes]
    for ax, (title, path) in zip(axes, CASES):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(title, fontsize=12, loc="left", pad=8)
        ax.axis("off")
    fig.suptitle(
        "Qualitative reliability examples: MRI, ground truth, prediction, entropy, and tumor-error maps",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_PATH, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT_PATH)


if __name__ == "__main__":
    main()

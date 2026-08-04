#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export qualitative MRI/GT/prediction/entropy panels for ESWA figures."""
import argparse
import math
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from eval_entropy_risk import (  # noqa: E402
    load_checkpoint_config,
    load_model,
    normalized_entropy,
)
from data.dataset import fets_label_to_class  # noqa: E402


DEFAULT_CASES: Dict[int, List[str]] = {
    18: [
        "FeTS2022_01628.nii.gz",
        "FeTS2022_01035.nii.gz",
        "FeTS2022_01566.nii.gz",
    ],
    1: [
        "FeTS2022_01293.nii.gz",
    ],
    20: [
        "FeTS2022_00442.nii.gz",
    ],
}


def load_case(data_root: Path, case_id: str) -> tuple[np.ndarray, np.ndarray]:
    img_path = data_root / "fets2022" / "images" / case_id
    lbl_path = data_root / "fets2022" / "labels" / case_id
    image = np.asarray(nib.load(str(img_path)).dataobj, dtype=np.float32)
    label_raw = np.asarray(nib.load(str(lbl_path)).dataobj, dtype=np.int16)
    label = fets_label_to_class(label_raw.astype(np.int64))
    return image, label


def robust_slice(values: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values
    vmin, vmax = np.percentile(finite, [lo, hi])
    if math.isclose(float(vmin), float(vmax)):
        return np.zeros_like(values)
    return np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)


def reduce_other_axes(values: np.ndarray, axis: int) -> np.ndarray:
    other_axes = tuple(idx for idx in range(values.ndim) if idx != axis)
    return values.sum(axis=other_axes)


def take_slice(values: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.take(values, index, axis=axis)


def choose_slice(label: np.ndarray, pred: np.ndarray, entropy: np.ndarray, axis: int) -> int:
    gt = label > 0
    pr = pred > 0
    tumor_err = (pred != label) & (gt | pr)
    gt_entropy = entropy * gt.astype(np.float32)
    score = (
        20.0 * reduce_other_axes(gt, axis).astype(np.float64)
        + 2.0 * reduce_other_axes(pr, axis).astype(np.float64)
        + 4.0 * reduce_other_axes(tumor_err, axis).astype(np.float64)
        + 500.0 * reduce_other_axes(gt_entropy, axis).astype(np.float64)
    )
    if np.all(score == 0):
        return int(label.shape[0] // 2)
    return int(score.argmax())


def label_cmap() -> ListedColormap:
    return ListedColormap([
        "#000000",
        "#2ca25f",
        "#3182bd",
        "#de2d26",
    ])


def export_panel(
    image: np.ndarray,
    label: np.ndarray,
    pred: np.ndarray,
    entropy: np.ndarray,
    case_id: str,
    site: int,
    output_dir: Path,
    image_channel: int,
    slice_axis: int,
) -> Path:
    axis = min(max(slice_axis, 0), 2)
    z = choose_slice(label, pred, entropy, axis)
    channel = min(max(image_channel, 0), image.shape[0] - 1)
    mri = robust_slice(take_slice(image[channel], axis, z))
    gt = take_slice(label, axis, z)
    pr = take_slice(pred, axis, z)
    ent = take_slice(entropy, axis, z)
    err = ((pr != gt) & ((pr > 0) | (gt > 0))).astype(np.float32)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), dpi=180)
    panels = [
        ("MRI", mri, "gray", None, None),
        ("Ground truth", gt, label_cmap(), 0, 3),
        ("Prediction", pr, label_cmap(), 0, 3),
        ("Entropy", ent, "magma", 0, max(float(ent.max()), 1e-6)),
        ("Tumor error", err, "Reds", 0, 1),
    ]
    for ax, (title, arr, cmap, vmin, vmax) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Site {site} | {case_id} | axis {axis} slice {z}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"site{site}_{case_id.replace('.nii.gz', '')}_panel.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


@torch.no_grad()
def run_site(args: argparse.Namespace, site: int, cases: List[str], checkpoint: Path) -> List[Path]:
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    cfg = load_checkpoint_config(str(checkpoint), args.config)
    model = load_model(cfg, str(checkpoint), device)
    outputs = []

    for case_id in cases:
        image, label = load_case(Path(args.data_root), case_id)
        tensor = torch.from_numpy(image).unsqueeze(0).to(device)
        out = model(tensor, perturb_mode="none")
        logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = normalized_entropy(logits)
        pred = logits.argmax(dim=1, keepdim=True)
        if entropy.shape[2:] != label.shape:
            entropy = F.interpolate(entropy, size=label.shape, mode="trilinear", align_corners=False)
            pred = F.interpolate(pred.float(), size=label.shape, mode="nearest").long()
        pred_np = pred.squeeze().detach().cpu().numpy().astype(np.int16)
        entropy_np = entropy.squeeze().detach().cpu().numpy().astype(np.float32)
        out_path = export_panel(
            image=image,
            label=label,
            pred=pred_np,
            entropy=entropy_np,
            case_id=case_id,
            site=site,
            output_dir=Path(args.output_dir),
            image_channel=args.image_channel,
            slice_axis=args.slice_axis,
        )
        outputs.append(out_path)
        print(f"[OK] {case_id} -> {out_path}")

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ESWA qualitative panels.")
    parser.add_argument("--data-root", default=r"D:\liuf\data\processed")
    parser.add_argument("--output-dir", default=r"D:\paper4\experiments\eswa_reliable_dss\qualitative_panels")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", default=None)
    parser.add_argument("--image-channel", type=int, default=0)
    parser.add_argument("--slice-axis", type=int, default=2,
                        help="Spatial axis used for 2D visualization. FeTS axial views usually use 2.")
    parser.add_argument("--site1-checkpoint", default=r"D:\paper4\experiments\flagship_dg\ablation_C_site1_p0fix_fast\checkpoints\best_model.pth")
    parser.add_argument("--site18-checkpoint", default=r"D:\paper4\experiments\flagship_dg\ablation_C_site18_p0fix_fast\checkpoints\best_model.pth")
    parser.add_argument("--site20-checkpoint", default=r"D:\paper4\experiments\flagship_dg\ablation_C_site20_p0fix_fast\checkpoints\best_model.pth")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoints = {
        1: Path(args.site1_checkpoint),
        18: Path(args.site18_checkpoint),
        20: Path(args.site20_checkpoint),
    }
    all_outputs = []
    for site, cases in DEFAULT_CASES.items():
        all_outputs.extend(run_site(args, site, cases, checkpoints[site]))
    print("\nGenerated panels:")
    for out in all_outputs:
        print(out)


if __name__ == "__main__":
    main()

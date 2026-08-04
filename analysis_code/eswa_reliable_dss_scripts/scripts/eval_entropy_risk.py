#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Evaluate normalized predictive entropy as a decision-support risk signal.

Designed for the ESWA direction:
  - voxel uncertainty: normalized entropy of softmax(seg_logits)
  - case risk: mean top-k entropy within predicted tumor neighborhood
  - risk groups: Q33/Q66 thresholds estimated on source/calibration cases
  - expert-review policy: flag top 20% highest-risk target cases

Example:
  python scripts\eval_entropy_risk.py ^
    --code-root C:\liuf\code\code_shared ^
    --checkpoint C:\liuf\experiments\flagship_dg\ablation_A_site1_20260524_2359\checkpoints\best_model.pth ^
    --data-root C:\liuf\data\processed ^
    --fold-site 1 ^
    --output-dir C:\liuf\experiments\eswa_reliable_dss\ablation_A_site1_entropy_risk
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
except ImportError:  # pragma: no cover
    binary_dilation = None
    binary_erosion = None
    distance_transform_edt = None


def resolve_code_root() -> Path:
    """Find the shared implementation package without mixing project folders."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--code-root", type=str, default=os.environ.get("ESWA_CODE_ROOT"))
    known, _ = parser.parse_known_args()

    candidates = []
    if known.code_root:
        candidates.append(Path(known.code_root))
    # Local layout: D:\paper4\code_eswa_reliable_dss\scripts + D:\paper4\code_shared
    candidates.append(Path(__file__).resolve().parents[2] / "code_shared")
    # Server layout: C:\liuf\code\eswa_reliable_dss\scripts + C:\liuf\code\code_shared
    candidates.append(Path(__file__).resolve().parents[1].parent / "code_shared")
    candidates.append(Path.cwd())
    candidates.append(Path.cwd() / "code_shared")

    for candidate in candidates:
        if (candidate / "data" / "dataset.py").exists() and (candidate / "models").exists():
            return candidate.resolve()
    raise RuntimeError(
        "Could not locate code_shared. Pass --code-root C:\\liuf\\code\\code_shared "
        "or set ESWA_CODE_ROOT."
    )


CODE_ROOT = resolve_code_root()
sys.path.insert(0, str(CODE_ROOT))

from data.dataset import FeTSDataset  # noqa: E402
from models import create_pfgd  # noqa: E402
from utils import load_config, SafeJSONEncoder  # noqa: E402


EPS = 1e-8


class FilteredDataset(Dataset):
    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.dataset[self.indices[idx]]


def normalize_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(cfg or {})
    model_cfg = cfg.get("model", {}) or {}
    for key in ("in_channels", "out_channels", "base_filters",
                "dtcwt_levels", "vib_latent_dim", "vib_hidden_dim"):
        if key in model_cfg:
            cfg.setdefault(key, model_cfg[key])
    return cfg


def scalar_from_batch(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return scalar_from_batch(value[0]) if value else ""
    return value


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, cls=SafeJSONEncoder)


def csv_dump(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def load_checkpoint_config(checkpoint_path: str, config_path: Optional[str]) -> Dict[str, Any]:
    if config_path:
        return normalize_config(load_config(config_path))
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    if not cfg:
        raise RuntimeError("No --config was provided and checkpoint has no config payload.")
    return normalize_config(cfg)


def load_model(cfg: Dict[str, Any], checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    model = create_pfgd(
        in_channels=cfg.get("in_channels", 4),
        out_channels=cfg.get("out_channels", 4),
        base_filters=cfg.get("base_filters", 32),
        dtcwt_levels=cfg.get("dtcwt_levels", 2),
        vib_latent_dim=cfg.get("vib_latent_dim", 128),
        vib_hidden_dim=cfg.get("vib_hidden_dim", 256),
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def build_loso_datasets(
    data_root: str,
    fold_site: int,
    max_target_cases: Optional[int],
    max_threshold_cases: Optional[int],
) -> Tuple[Dataset, Dataset]:
    full = FeTSDataset(data_root)
    target_indices = [
        idx for idx, case in enumerate(full.cases)
        if full.site_map.get(case.replace(".nii.gz", "")) == fold_site
    ]
    source_indices = [
        idx for idx, case in enumerate(full.cases)
        if full.site_map.get(case.replace(".nii.gz", "")) != fold_site
    ]
    if max_target_cases is not None:
        target_indices = target_indices[:max_target_cases]
    if max_threshold_cases is not None:
        source_indices = source_indices[:max_threshold_cases]
    return FilteredDataset(full, source_indices), FilteredDataset(full, target_indices)


def normalized_entropy(seg_logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(seg_logits, dim=1).clamp_min(EPS)
    entropy = -(probs * probs.log()).sum(dim=1, keepdim=True)
    return entropy / math.log(seg_logits.shape[1])


def dice_for_class(pred: np.ndarray, target: np.ndarray, cls: int) -> float:
    pred_c = pred == cls
    target_c = target == cls
    denom = pred_c.sum() + target_c.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred_c, target_c).sum() / (denom + EPS))


def hd95_for_class(pred: np.ndarray, target: np.ndarray, cls: int) -> float:
    if distance_transform_edt is None or binary_erosion is None:
        return float("nan")
    pred_c = pred == cls
    target_c = target == cls
    if pred_c.sum() == 0 and target_c.sum() == 0:
        return 0.0
    if pred_c.sum() == 0 or target_c.sum() == 0:
        return float("nan")
    pred_surface = pred_c ^ binary_erosion(pred_c)
    target_surface = target_c ^ binary_erosion(target_c)
    if not pred_surface.any() or not target_surface.any():
        return float("nan")
    dt_pred = distance_transform_edt(~pred_surface)
    dt_target = distance_transform_edt(~target_surface)
    distances = np.concatenate([dt_target[pred_surface], dt_pred[target_surface]])
    return float(np.percentile(distances, 95)) if distances.size else float("nan")


def segmentation_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    compute_hd95: bool = True,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    dice_vals = []
    hd95_vals = []
    for cls in range(1, num_classes):
        dice = dice_for_class(pred, target, cls)
        hd95 = hd95_for_class(pred, target, cls) if compute_hd95 else float("nan")
        out[f"dice_class_{cls}"] = dice
        out[f"hd95_class_{cls}"] = hd95
        dice_vals.append(dice)
        if not math.isnan(hd95):
            hd95_vals.append(hd95)
    out["dice_mean"] = float(np.mean(dice_vals)) if dice_vals else 0.0
    out["hd95_mean"] = float(np.mean(hd95_vals)) if hd95_vals else float("nan")
    return out


def tumor_neighborhood(pred: np.ndarray, iterations: int) -> np.ndarray:
    mask = pred > 0
    if not mask.any():
        return np.ones_like(mask, dtype=bool)
    if binary_dilation is None or iterations <= 0:
        return mask
    return binary_dilation(mask, iterations=iterations)


def top_fraction_mean(values: np.ndarray, fraction: float) -> float:
    flat = values.reshape(-1)
    if flat.size == 0:
        return 0.0
    k = max(1, int(math.ceil(flat.size * fraction)))
    return float(np.partition(flat, flat.size - k)[flat.size - k:].mean())


def case_risk_score(entropy: np.ndarray, pred: np.ndarray, top_fraction: float, neighborhood_iters: int) -> float:
    region = tumor_neighborhood(pred, neighborhood_iters)
    return top_fraction_mean(entropy[region], top_fraction)


def fn_sensitivity(entropy: np.ndarray, pred: np.ndarray, target: np.ndarray, entropy_threshold: float) -> Dict[str, float]:
    gt_tumor = target > 0
    pred_tumor = pred > 0
    fn_mask = gt_tumor & (~pred_tumor)
    tumor_error = gt_tumor & (pred != target)
    high_unc = entropy >= entropy_threshold

    def frac(mask: np.ndarray) -> float:
        denom = int(mask.sum())
        if denom == 0:
            return float("nan")
        return float((high_unc & mask).sum() / denom)

    return {
        "fn_voxels": int(fn_mask.sum()),
        "tumor_error_voxels": int(tumor_error.sum()),
        "fn_high_entropy_fraction": frac(fn_mask),
        "tumor_error_high_entropy_fraction": frac(tumor_error),
        "fn_entropy_mean": float(entropy[fn_mask].mean()) if fn_mask.any() else float("nan"),
        "tumor_error_entropy_mean": float(entropy[tumor_error].mean()) if tumor_error.any() else float("nan"),
    }


@torch.no_grad()
def collect_risks(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    top_fraction: float,
    neighborhood_iters: int,
) -> List[float]:
    risks = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        out = model(images, perturb_mode="none")
        seg_logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = normalized_entropy(seg_logits)
        pred = seg_logits.argmax(dim=1, keepdim=True)
        if entropy.shape[2:] != pred.shape[2:]:
            entropy = F.interpolate(entropy, size=pred.shape[2:], mode="trilinear", align_corners=False)
        entropy_np = entropy.squeeze().detach().cpu().numpy()
        pred_np = pred.squeeze().detach().cpu().numpy()
        risks.append(case_risk_score(entropy_np, pred_np, top_fraction, neighborhood_iters))
    return risks


@torch.no_grad()
def evaluate_target(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    top_fraction: float,
    neighborhood_iters: int,
    voxel_high_quantile: float,
    compute_hd95: bool,
) -> List[Dict[str, Any]]:
    rows = []
    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        case_id = scalar_from_batch(batch.get("case_id", [f"case_{batch_idx}"]))
        site_id = scalar_from_batch(batch.get("site_id", [""]))

        start = time.time()
        out = model(images, perturb_mode="none")
        seg_logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = normalized_entropy(seg_logits)
        pred = seg_logits.argmax(dim=1, keepdim=True)
        if entropy.shape[2:] != labels.shape[2:]:
            entropy = F.interpolate(entropy, size=labels.shape[2:], mode="trilinear", align_corners=False)
        elapsed = time.time() - start

        pred_np = pred.squeeze().detach().cpu().numpy()
        target_np = labels.squeeze().detach().cpu().numpy()
        entropy_np = entropy.squeeze().detach().cpu().numpy()
        metrics = segmentation_metrics(pred_np, target_np, num_classes, compute_hd95=compute_hd95)

        region = tumor_neighborhood(pred_np, neighborhood_iters)
        risk = case_risk_score(entropy_np, pred_np, top_fraction, neighborhood_iters)
        voxel_thr = float(np.quantile(entropy_np[region], voxel_high_quantile)) if region.any() else float(np.quantile(entropy_np, voxel_high_quantile))
        fn = fn_sensitivity(entropy_np, pred_np, target_np, voxel_thr)

        row: Dict[str, Any] = {
            "case_id": str(case_id),
            "site_id": int(site_id) if str(site_id).isdigit() else site_id,
            "risk_score": risk,
            "entropy_mean": float(entropy_np.mean()),
            "entropy_top_fraction": top_fraction,
            "voxel_high_entropy_threshold": voxel_thr,
            "seconds": elapsed,
            **metrics,
            **fn,
        }
        rows.append(row)
        print(
            f"{len(rows):4d}/{len(loader):4d} {case_id} "
            f"risk={risk:.4f} Dice={metrics['dice_mean']:.4f} "
            f"FN-high={fn['fn_high_entropy_fraction']:.3f} t={elapsed:.1f}s"
        )
    return rows


def summarize_numeric(rows: List[Dict[str, Any]], prefix: str = "") -> Dict[str, Any]:
    summary: Dict[str, Any] = {"count": len(rows)}
    if not rows:
        return summary
    for key in rows[0]:
        vals = [
            row[key] for row in rows
            if isinstance(row.get(key), (int, float)) and not math.isnan(float(row[key]))
        ]
        if vals:
            summary[f"{prefix}{key}_mean"] = float(np.mean(vals))
            summary[f"{prefix}{key}_std"] = float(np.std(vals))
    return summary


def pearson_corr(x: Sequence[float], y: Sequence[float]) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x_arr[mask], y_arr[mask])[0, 1])


def assign_risk_groups(rows: List[Dict[str, Any]], q33: float, q66: float) -> None:
    for row in rows:
        risk = row["risk_score"]
        if risk <= q33:
            row["risk_group"] = "low"
        elif risk <= q66:
            row["risk_group"] = "medium"
        else:
            row["risk_group"] = "high"


def review_policy(rows: List[Dict[str, Any]], fraction: float) -> Dict[str, Any]:
    if not rows:
        return {}
    sorted_rows = sorted(rows, key=lambda row: row["risk_score"], reverse=True)
    k = max(1, int(math.ceil(len(sorted_rows) * fraction)))
    flagged = sorted_rows[:k]

    dice_values = np.asarray([row["dice_mean"] for row in rows], dtype=float)
    low_dice_threshold = float(np.quantile(dice_values, 0.20))
    failure_rows = [row for row in rows if row["dice_mean"] <= low_dice_threshold]
    failure_ids = {row["case_id"] for row in failure_rows}
    flagged_ids = {row["case_id"] for row in flagged}
    covered = len(failure_ids & flagged_ids)

    return {
        "flagged_fraction": fraction,
        "flagged_cases": k,
        "low_dice_threshold_q20": low_dice_threshold,
        "failure_cases_q20": len(failure_rows),
        "covered_failure_cases": covered,
        "failure_coverage": float(covered / len(failure_rows)) if failure_rows else float("nan"),
        "flagged_case_ids": [row["case_id"] for row in flagged],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate entropy-based risk stratification for FeTS LoSO.")
    parser.add_argument("--code-root", type=str, default=str(CODE_ROOT),
                        help="Path to shared code implementation, e.g. C:\\liuf\\code\\code_shared.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--fold-site", type=int, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-target-cases", type=int, default=None)
    parser.add_argument("--max-threshold-cases", type=int, default=128)
    parser.add_argument("--top-fraction", type=float, default=0.05)
    parser.add_argument("--neighborhood-iters", type=int, default=2)
    parser.add_argument("--voxel-high-quantile", type=float, default=0.80)
    parser.add_argument("--review-fraction", type=float, default=0.20)
    parser.add_argument("--skip-hd95", action="store_true",
                        help="Skip CPU-intensive HD95 computation for faster entropy-risk runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    cfg = load_checkpoint_config(args.checkpoint, args.config)
    model = load_model(cfg, args.checkpoint, device)

    source_ds, target_ds = build_loso_datasets(
        args.data_root,
        args.fold_site,
        args.max_target_cases,
        args.max_threshold_cases,
    )
    if len(source_ds) == 0:
        raise RuntimeError("Source/calibration dataset is empty.")
    if len(target_ds) == 0:
        raise RuntimeError("Target dataset is empty.")

    source_loader = DataLoader(source_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    target_loader = DataLoader(target_ds, batch_size=1, shuffle=False, num_workers=0)

    print("=" * 72)
    print("Entropy Risk Evaluation")
    print(f"Device: {device}")
    print(f"Fold site: {args.fold_site}")
    print(f"Threshold/source cases: {len(source_ds)}")
    print(f"Target cases: {len(target_ds)}")
    print("=" * 72)

    print("\n[1/2] Estimating source risk thresholds...")
    source_risks = collect_risks(
        model, source_loader, device, args.top_fraction, args.neighborhood_iters
    )
    q33 = float(np.quantile(source_risks, 1.0 / 3.0))
    q66 = float(np.quantile(source_risks, 2.0 / 3.0))

    print(f"  Q33={q33:.4f} Q66={q66:.4f}")
    json_dump(output_dir / "risk_thresholds.json", {
        "threshold_source": "non-held-out source cases",
        "num_source_cases": len(source_risks),
        "q33": q33,
        "q66": q66,
        "top_fraction": args.top_fraction,
        "neighborhood_iters": args.neighborhood_iters,
    })

    print("\n[2/2] Evaluating held-out target site...")
    rows = evaluate_target(
        model,
        target_loader,
        device,
        args.num_classes,
        args.top_fraction,
        args.neighborhood_iters,
        args.voxel_high_quantile,
        compute_hd95=not args.skip_hd95,
    )
    assign_risk_groups(rows, q33, q66)

    group_summaries = {}
    for group in ("low", "medium", "high"):
        group_rows = [row for row in rows if row["risk_group"] == group]
        group_summaries[group] = summarize_numeric(group_rows)

    errors = [1.0 - row["dice_mean"] for row in rows]
    hd95 = [row["hd95_mean"] for row in rows]
    risks = [row["risk_score"] for row in rows]

    summary = {
        "target_summary": summarize_numeric(rows),
        "risk_groups": group_summaries,
        "correlations": {
            "risk_vs_1_minus_dice": pearson_corr(risks, errors),
            "risk_vs_hd95": pearson_corr(risks, hd95),
        },
        "expert_review_policy": review_policy(rows, args.review_fraction),
        "interpretation_note": (
            "Use this as post-hoc reliability evidence. It does not prove clinical safety; "
            "high-risk groups should be treated as candidates for expert review."
        ),
    }

    csv_dump(output_dir / "entropy_risk_per_case.csv", rows)
    json_dump(output_dir / "entropy_risk_per_case.json", rows)
    json_dump(output_dir / "entropy_risk_summary.json", summary)

    print("\n[OK] Saved:")
    print(f"  {output_dir / 'risk_thresholds.json'}")
    print(f"  {output_dir / 'entropy_risk_per_case.csv'}")
    print(f"  {output_dir / 'entropy_risk_summary.json'}")
    print("\nKey checks:")
    print(f"  risk_vs_1_minus_dice = {summary['correlations']['risk_vs_1_minus_dice']:.4f}")
    print(f"  risk_vs_hd95         = {summary['correlations']['risk_vs_hd95']:.4f}")
    print(f"  review coverage      = {summary['expert_review_policy'].get('failure_coverage')}")


if __name__ == "__main__":
    main()

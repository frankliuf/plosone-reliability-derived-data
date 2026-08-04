#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Top-k aggregation sweep (hypothesis test H1).

Hypothesis: the review signal lives in the UPPER TAIL of the voxel-entropy
distribution. Prediction: risk-error association (AUC / correlation) peaks at
small aggregation fractions k and degrades monotonically as k approaches the
whole-neighborhood / whole-volume mean.

Single inference pass over the held-out target cases of one site; for each
case, the case risk score is computed for several aggregation fractions k
(fraction of highest-entropy voxels within the predicted tumor neighborhood),
plus the whole-volume mean entropy as the published control point.

Usage:
  python run_topk_sweep.py --run-name ablation_C_site1_p0fix_fast --fold-site 1 \
      --output-dir ../experiment_outputs/topk_sweep_site1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = REPO_ROOT / "05_analysis_and_model_code" / "shared_code_snapshot" / "code_shared_dependency_snapshot"
EVAL_DIR = REPO_ROOT / "05_analysis_and_model_code" / "paper_specific_code" / "code_eswa_reliable_dss" / "scripts"
RUNS_ROOT = Path(r"D:\paper4\experiments\flagship_dg")
DATA_ROOT = Path(r"D:\liuf\data\processed")

sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(EVAL_DIR))
import os  # noqa: E402
os.environ.setdefault("ESWA_CODE_ROOT", str(CODE_ROOT))

import eval_entropy_risk as eer  # noqa: E402
from run_revision_eval import load_model_strict  # noqa: E402

K_FRACTIONS = (0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00)
NEIGHBORHOOD_ITERS = 2


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = (Path(args.checkpoint_path) if args.checkpoint_path
                  else RUNS_ROOT / args.run_name / "checkpoints" / "best_model.pth")
    model = load_model_strict(args.model_type, checkpoint, device)

    full_ds = eer.FeTSDataset(str(DATA_ROOT))
    target_indices = [i for i, c in enumerate(full_ds.cases)
                      if full_ds.site_map.get(c.replace(".nii.gz", "")) == args.fold_site]
    target_ds = eer.FilteredDataset(full_ds, target_indices)
    loader = DataLoader(target_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    print(f"Top-k sweep: run={args.run_name} fold={args.fold_site} cases={len(target_ds)}")
    rows = []
    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        case_id = eer.scalar_from_batch(batch.get("case_id", [f"case_{i}"]))
        out = model(images, perturb_mode="none")
        seg_logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = eer.normalized_entropy(seg_logits)
        if entropy.shape[2:] != labels.shape[2:]:
            entropy = F.interpolate(entropy, size=labels.shape[2:], mode="trilinear", align_corners=False)
        pred_np = seg_logits.argmax(dim=1).squeeze().cpu().numpy()
        target_np = labels.squeeze().cpu().numpy()
        entropy_np = entropy.squeeze().cpu().numpy()

        metrics = eer.segmentation_metrics(pred_np, target_np, args.num_classes, compute_hd95=False)
        region = eer.tumor_neighborhood(pred_np, NEIGHBORHOOD_ITERS)
        row = {"case_id": str(case_id), "dice_mean": metrics["dice_mean"],
               "entropy_mean_volume": float(entropy_np.mean())}
        for k in K_FRACTIONS:
            row[f"risk_k{k:g}"] = eer.top_fraction_mean(entropy_np[region], k)
        rows.append(row)
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/{len(loader)}")

    eer.csv_dump(output_dir / "topk_sweep_per_case.csv", rows)
    eer.json_dump(output_dir / "RUN_MANIFEST.json", {
        "driver": str(Path(__file__).resolve()),
        "checkpoint": str(checkpoint),
        "fold_site": args.fold_site,
        "k_fractions": list(K_FRACTIONS),
        "neighborhood_iters": NEIGHBORHOOD_ITERS,
        "torch_version": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    print(f"[OK] {len(rows)} cases -> {output_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="pfgd", choices=["pfgd", "unet"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--checkpoint-path", type=str, default=None)
    p.add_argument("--fold-site", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--num-classes", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

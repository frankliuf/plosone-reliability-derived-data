#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phase 1.1: flip-TTA uncertainty baseline (M2 reviewer response).

Question: does an 8-pass flip test-time-augmentation uncertainty estimate beat
the single-pass entropy risk score for identifying low-quality segmentations?

Per case:
  - 8 flip variants (3 spatial axes), each flipped back after inference;
  - TTA mean softmax -> normalized entropy (TTA uncertainty map);
  - case risk via the SAME neighborhood top-k rule as the single-pass protocol
    (both k=5% protocol-of-record and k=20% revised operating point);
  - single-pass risk scores come from the canonical revision CSVs;
  - runtime per case recorded for the cost comparison.

Outputs per site: tta_uncertainty_per_case.csv + T10 comparison is produced by
the analysis step (analysis/run_tta_comparison.py).

Usage:
  python run_tta_uncertainty_baseline.py --run-name ablation_C_site1_p0fix_fast \
      --fold-site 1 --output-dir ../experiment_outputs/tta_uncertainty_site1
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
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

NEIGHBORHOOD_ITERS = 2
NUM_CLASSES = 4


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
    if args.max_cases:
        target_indices = target_indices[: args.max_cases]
    target_ds = eer.FilteredDataset(full_ds, target_indices)
    loader = DataLoader(target_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    flips = list(itertools.product([False, True], repeat=3))
    print(f"TTA baseline: run={args.run_name} fold={args.fold_site} cases={len(target_ds)} "
          f"passes={len(flips)}")

    rows = []
    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        case_id = eer.scalar_from_batch(batch.get("case_id", [f"case_{i}"]))

        t0 = time.time()
        mean_prob = None
        for f0, f1, f2 in flips:
            flip_axes = [ax + 2 for ax, flag in enumerate((f0, f1, f2)) if flag]
            x = torch.flip(images, flip_axes) if flip_axes else images
            out = model(x, perturb_mode="none")
            logits = out["seg_logits"] if isinstance(out, dict) else out
            if logits.shape[2:] != labels.shape[2:]:
                logits = F.interpolate(logits, size=labels.shape[2:], mode="trilinear",
                                       align_corners=False)
            prob = F.softmax(logits, dim=1)
            if flip_axes:
                prob = torch.flip(prob, flip_axes)
            mean_prob = prob if mean_prob is None else mean_prob + prob
        mean_prob = mean_prob / len(flips)
        elapsed = time.time() - t0

        probs = mean_prob.squeeze(0).clamp_min(eer.EPS)
        entropy = -(probs * probs.log()).sum(dim=0) / torch.log(torch.tensor(float(NUM_CLASSES)))
        entropy_np = entropy.cpu().numpy()
        pred_np = probs.argmax(dim=0).cpu().numpy()
        target_np = labels.squeeze().cpu().numpy()

        metrics = eer.segmentation_metrics(pred_np, target_np, NUM_CLASSES, compute_hd95=False)
        region = eer.tumor_neighborhood(pred_np, NEIGHBORHOOD_ITERS)
        row = {
            "case_id": str(case_id),
            "risk_tta_k05": eer.top_fraction_mean(entropy_np[region], 0.05),
            "risk_tta_k20": eer.top_fraction_mean(entropy_np[region], 0.20),
            "risk_tta_mean": float(entropy_np[region].mean()) if region.any() else 0.0,
            "tta_seconds": elapsed,
            "tta_dice_mean": metrics["dice_mean"],
        }
        rows.append(row)
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/{len(loader)}")

    eer.csv_dump(output_dir / "tta_uncertainty_per_case.csv", rows)
    eer.json_dump(output_dir / "RUN_MANIFEST.json", {
        "driver": str(Path(__file__).resolve()),
        "checkpoint": str(checkpoint),
        "fold_site": args.fold_site,
        "tta_passes": len(flips),
        "neighborhood_iters": NEIGHBORHOOD_ITERS,
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    print(f"[OK] {len(rows)} cases -> {output_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="pfgd", choices=["pfgd", "unet"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--checkpoint-path", type=str, default=None,
                   help="explicit checkpoint path (e.g. R1 runs outside flagship_dg)")
    p.add_argument("--fold-site", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-cases", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

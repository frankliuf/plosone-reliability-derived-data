#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Voxel-level localization re-evaluation (expert-review R2-1 fix, step 1).

For each target case of one fold, runs the R1 UNet once and stores, for every
voxel in the predicted tumor neighborhood (subsampled if huge):
  entropy (normalized), maxprob, margin (p1-p2), distance to predicted tumor
  surface, error flag (gt tumor & mispredicted), false-negative flag.
Also stores per-case GT/Pred ET voxel volumes (for the deferred ET endpoint).

Output: <out>/voxels_site{T}.npz + per_case_volumes.csv  (compressed)
"""
from __future__ import annotations

import argparse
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
from scipy.ndimage import binary_erosion, distance_transform_edt  # noqa: E402

MAX_VOX_PER_CASE = 300_000


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = (Path(args.checkpoint_path) if args.checkpoint_path
                  else RUNS_ROOT / args.run_name / "checkpoints" / "best_model.pth")
    model = load_model_strict(args.model_type, checkpoint, device)

    full_ds = eer.FeTSDataset(str(DATA_ROOT))
    target_idx = [i for i, c in enumerate(full_ds.cases)
                  if full_ds.site_map.get(c.replace(".nii.gz", "")) == args.fold_site]
    if args.max_cases:
        target_idx = target_idx[: args.max_cases]
    loader = DataLoader(eer.FilteredDataset(full_ds, target_idx), batch_size=1,
                        shuffle=False, num_workers=args.num_workers)
    print(f"voxel eval: {args.run_name} fold={args.fold_site} cases={len(target_idx)}")

    store = {k: [] for k in ("entropy", "maxprob", "margin", "dist", "error", "fn")}
    case_rows, case_offsets = [], [0]
    rng = np.random.default_rng(args.seed)
    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        case_id = eer.scalar_from_batch(batch.get("case_id", [f"case_{i}"]))
        out = model(images, perturb_mode="none")
        logits = out["seg_logits"] if isinstance(out, dict) else out
        if logits.shape[2:] != labels.shape[2:]:
            logits = F.interpolate(logits, size=labels.shape[2:], mode="trilinear",
                                   align_corners=False)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        target = labels.squeeze().cpu().numpy()

        c = probs.shape[0]
        p = np.clip(probs, eer.EPS, 1.0)
        entropy = -(p * np.log(p)).sum(axis=0) / np.log(c)
        top2 = np.partition(probs, c - 2, axis=0)
        maxprob = top2[c - 1]
        margin = top2[c - 1] - top2[c - 2]
        pred = probs.argmax(axis=0)

        gt_tumor = target > 0
        pred_tumor = pred > 0
        error = gt_tumor & (pred != target)
        fn = gt_tumor & (~pred_tumor)
        region = eer.tumor_neighborhood(pred, args.neighborhood_iters)

        surface = pred_tumor ^ binary_erosion(pred_tumor)
        if surface.any():
            dist = distance_transform_edt(~surface)
        else:
            dist = np.zeros_like(entropy)

        idx = np.flatnonzero(region)
        if idx.size > MAX_VOX_PER_CASE:
            idx = np.sort(rng.choice(idx, MAX_VOX_PER_CASE, replace=False))
        store["entropy"].append(entropy.flat[idx].astype(np.float32))
        store["maxprob"].append(maxprob.flat[idx].astype(np.float32))
        store["margin"].append(margin.flat[idx].astype(np.float32))
        store["dist"].append(dist.flat[idx].astype(np.float32))
        store["error"].append(error.flat[idx])
        store["fn"].append(fn.flat[idx])
        case_offsets.append(case_offsets[-1] + idx.size)
        case_rows.append({
            "case_id": str(case_id),
            "gt_et_volume": int((target == 3).sum()),
            "pred_et_volume": int((pred == 3).sum()),
            "gt_tumor_volume": int(gt_tumor.sum()),
            "pred_tumor_volume": int(pred_tumor.sum()),
            "neighborhood_voxels": int(region.sum()),
            "sampled_voxels": int(idx.size),
            "error_voxels_in_region": int((error & region).sum()),
        })
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/{len(loader)}")

    np.savez_compressed(output_dir / f"voxels_site{args.fold_site}.npz",
                        **{k: np.concatenate(v) for k, v in store.items()},
                        case_offsets=np.array(case_offsets, dtype=np.int64))
    eer.csv_dump(output_dir / "per_case_volumes.csv", case_rows)
    eer.json_dump(output_dir / "RUN_MANIFEST.json", {
        "driver": str(Path(__file__).resolve()), "checkpoint": str(checkpoint),
        "fold_site": args.fold_site, "max_vox_per_case": MAX_VOX_PER_CASE,
        "neighborhood_iters": args.neighborhood_iters, "seed": args.seed,
        "voxel_volume_mm3": 1.0,
        "note": "processed data resampled to 1mm isotropic (preprocess.py TARGET_SPACING); "
                "1 voxel = 1 mm^3",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    print(f"[OK] {len(case_rows)} cases -> {output_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="unet", choices=["pfgd", "unet"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--checkpoint-path", type=str, default=None)
    p.add_argument("--fold-site", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--neighborhood-iters", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--seed", type=int, default=20260723)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

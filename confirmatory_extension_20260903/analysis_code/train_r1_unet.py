#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R1 leak-free LoSO training: plain 3D UNet with source-site model selection.

Protocol (frozen in R1_TRAINING_PROTOCOL.md):
  - target site T is NEVER loaded during training/selection;
  - validation sites (default 16+21) are held out from the source pool and
    used per-epoch for checkpoint selection;
  - best checkpoint = highest mean class-index Dice on the validation sites.

Usage:
  python train_r1_unet.py --fold-site 1
  python train_r1_unet.py --fold-site 1 --smoke   # end-to-end pipeline check
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = REPO_ROOT / "05_analysis_and_model_code" / "shared_code_snapshot" / "code_shared_dependency_snapshot"
EVAL_DIR = REPO_ROOT / "05_analysis_and_model_code" / "paper_specific_code" / "code_eswa_reliable_dss" / "scripts"
RUNS_OUT = Path(r"D:\paper4\experiments\revision_r1")
DATA_ROOT = Path(r"D:\liuf\data\processed")

sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(EVAL_DIR))
import os  # noqa: E402
os.environ.setdefault("ESWA_CODE_ROOT", str(CODE_ROOT))

import eval_entropy_risk as eer  # noqa: E402  (for segmentation_metrics + FilteredDataset)
from data.dataset import FeTSDataset  # noqa: E402
from losses import CombinedSegLoss  # noqa: E402
from models import create_baseline_unet  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--fold-site", type=int, required=True)
    p.add_argument("--val-sites", type=str, default="16,21")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--patch-size", type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--steps-per-epoch", type=int, default=250,
                   help="random patch steps per epoch (patch-based training)")
    p.add_argument("--grad-accum", type=int, default=1, help="effective batch = batch-size × grad-accum")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260722)
    p.add_argument("--output-dir", type=str, default=None,
                   help="default D:/paper4/experiments/revision_r1/r1_unet_site{T}_srcsel")
    p.add_argument("--smoke", action="store_true",
                   help="16 train cases, all val cases, 2 epochs — pipeline check only")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_cases(ds: FeTSDataset, fold: int, val_sites: set[int]):
    train_idx, val_idx = [], []
    for i, case in enumerate(ds.cases):
        site = ds.site_map.get(case.replace(".nii.gz", ""), -1)
        if site == fold:
            continue  # target: never loaded
        if site in val_sites:
            val_idx.append(i)
        else:
            train_idx.append(i)
    return train_idx, val_idx


@torch.no_grad()
def validate(model, loader, device) -> float:
    model.eval()
    dices = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with autocast("cuda"):
            out = model(images)
        logits = out["seg_logits"] if isinstance(out, dict) else out
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        target = labels.squeeze().cpu().numpy()
        m = eer.segmentation_metrics(pred, target, 4, compute_hd95=False)
        dices.append(m["dice_mean"])
    return float(np.mean(dices))


class PatchSampler:
    """Random 128^3 patch sampler over the training loader.

    Replays the (shuffled) case stream; per batch element, crops a random
    patch that contains a tumor voxel with probability tumor_bias,
    else a uniformly random patch. Keeps validation full-volume.
    """

    def __init__(self, loader, patch_size=(128, 128, 128), tumor_bias: float = 0.5,
                 seed: int = 0):
        self.loader = loader
        self.patch_size = tuple(patch_size)
        self.tumor_bias = tumor_bias
        # persistent seeded RNG: identical patch sequence for identical seed
        self._rng = np.random.default_rng(seed)
        self._it = iter(loader)

    def _crop(self, img: torch.Tensor, lbl: torch.Tensor, rng: np.random.Generator):
        _, _, X, Y, Z = img.shape
        px, py, pz = self.patch_size
        tumor = (lbl[0, 0] > 0).cpu().numpy()
        if tumor.any() and rng.random() < self.tumor_bias:
            coords = np.argwhere(tumor)
            cx, cy, cz = coords[rng.integers(0, len(coords))]
        else:
            cx = int(rng.integers(0, X))
            cy = int(rng.integers(0, Y))
            cz = int(rng.integers(0, Z))
        x0 = int(np.clip(cx - px // 2, 0, X - px))
        y0 = int(np.clip(cy - py // 2, 0, Y - py))
        z0 = int(np.clip(cz - pz // 2, 0, Z - pz))
        return (img[:, :, x0:x0 + px, y0:y0 + py, z0:z0 + pz],
                lbl[:, :, x0:x0 + px, y0:y0 + py, z0:z0 + pz])

    def next_batch(self):
        """Return CPU tensors; the training loop moves them to the device."""
        try:
            batch = next(self._it)
        except StopIteration:
            self._it = iter(self.loader)
            batch = next(self._it)
        images = batch["image"]
        labels = batch["label"]
        imgs, lbls = [], []
        for b in range(images.shape[0]):
            i, l = self._crop(images[b:b + 1], labels[b:b + 1], self._rng)
            imgs.append(i)
            lbls.append(l)
        return torch.cat(imgs), torch.cat(lbls)


def main() -> None:
    args = parse_args()
    val_sites = {int(s) for s in args.val_sites.split(",")}
    assert args.fold_site not in val_sites, "fold site must not be a validation site"

    run_name = f"r1_unet_site{args.fold_site}_srcsel_s{args.seed}"
    out_dir = Path(args.output_dir) if args.output_dir else RUNS_OUT / run_name
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.txt"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = FeTSDataset(str(DATA_ROOT))
    train_idx, val_idx = split_cases(ds, args.fold_site, val_sites)
    if args.smoke:
        train_idx = train_idx[:16]
    assert train_idx and val_idx, "empty train/val split"
    # disjointness proof (protocol requirement)
    train_sites = {ds.site_map.get(ds.cases[i].replace(".nii.gz", "")) for i in train_idx}
    val_sites_seen = {ds.site_map.get(ds.cases[i].replace(".nii.gz", "")) for i in val_idx}
    assert args.fold_site not in train_sites and args.fold_site not in val_sites_seen
    assert val_sites_seen == val_sites, f"validation sites mismatch: {val_sites_seen}"

    train_loader = DataLoader(eer.FilteredDataset(ds, train_idx), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(eer.FilteredDataset(ds, val_idx), batch_size=1,
                            shuffle=False, num_workers=args.num_workers)

    model = create_baseline_unet(in_channels=4, out_channels=4, base_filters=args.base_filters).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    criterion = CombinedSegLoss(dice_weight=0.5, ce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler()

    protocol = {
        "run_name": run_name, "fold_site": args.fold_site, "validation_sites": sorted(val_sites),
        "train_cases": len(train_idx), "val_cases": len(val_idx),
        "model": f"plain UNet base_filters={args.base_filters} params={params:.1f}M",
        "loss": "CombinedSegLoss(0.5 Dice + 0.5 CE)",
        "optimizer": f"Adam lr={args.lr} wd={args.weight_decay}",
        "schedule": f"epochs={args.epochs} patch={args.patch_size} "
                    f"steps/epoch={args.steps_per_epoch} batch={args.batch_size}x{args.grad_accum} "
                    f"workers={args.num_workers} (patch-based: RTX 5070 12GB cannot fit "
                    f"full-volume training; validation stays full-volume)",
        "seed": args.seed, "smoke": args.smoke,
        "checkpoint_selection": "best mean class-index Dice on validation sites only; "
                                "target site never loaded during training",
        "determinism": {
            "patch_sampler": "persistent np.random.default_rng(seed) at init; "
                             "identical patch sequence for identical seed",
            "torch_manual_seed": args.seed,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        },
        "provenance_note": (
            "Checkpoints produced before 2026-07-25 used unfixed per-batch patch "
            "sampling and are not exactly reproducible from the recorded seed. "
            "The fixed sampler in this file governs future and multi-seed runs. "
            "Original pre-fix code is preserved under baseline_freeze_20260725/code_original/."
        ),
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "RUN_PROTOCOL.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    log(json.dumps(protocol))

    epochs = 2 if args.smoke else args.epochs
    best_val, best_epoch, metrics = -1.0, -1, []
    patcher = PatchSampler(train_loader, patch_size=tuple(args.patch_size),
                           seed=args.seed)
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_steps = 8 if args.smoke else args.steps_per_epoch
        for step in range(n_steps):
            images, labels = patcher.next_batch()
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast("cuda"):
                out = model(images)
                logits = out["seg_logits"] if isinstance(out, dict) else out
                loss = criterion(logits, labels) / args.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0 or step == n_steps - 1:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.detach()) * args.grad_accum
        train_loss = epoch_loss / max(n_steps, 1)

        val_dice = validate(model, val_loader, device)
        is_best = val_dice > best_val
        if is_best:
            best_val, best_epoch = val_dice, epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": {"model": {"in_channels": 4, "out_channels": 4, "base_filters": args.base_filters},
                           "model_type": "unet"},
                "epoch": epoch,
                "val_dice": val_dice,
                "protocol": {"fold_site": args.fold_site, "validation_sites": sorted(val_sites),
                             "selection": "best validation-site Dice"},
            }, out_dir / "checkpoints" / "best_model.pth")
        rec = {"epoch": epoch, "train_loss": train_loss, "val_dice": val_dice,
               "is_best": is_best, "seconds": time.time() - t0}
        metrics.append(rec)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        log(f"epoch {epoch:3d} loss={train_loss:.4f} val_dice={val_dice:.4f}"
            f"{' *BEST' if is_best else ''} ({rec['seconds']:.0f}s)")

    summary = {"best_val_dice": best_val, "best_epoch": best_epoch, "epochs_run": len(metrics)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"DONE {run_name}: best val dice {best_val:.4f} @ epoch {best_epoch}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Unified revision evaluation driver (P2 experiments).

Runs one inference pass per case and produces, per (model, fold-site) run:
  1. entropy-risk per-case CSV/JSON + summary  (same protocol/fields as the
     archived eval_entropy_risk.py runs; Mode C runs double as a regression
     check of this driver against the archived outputs)
  2. nested WT/TC/ET region Dice per case      (BraTS-style nested regions
     derived from the hierarchical class-index maps: WT = cls>0,
     TC = cls>=2, ET = cls==3)
  3. calibration analysis                       (confidence ECE, NLL, Brier on
     subsampled voxels; temperature T fitted on source-case voxels, applied to
     held-out target voxels)

Design rules:
  - all code lives inside the clean archive folder;
  - metric definitions are reused from the archived eval_entropy_risk.py
    (imported as a module) so numbers are comparable with the June runs;
  - checkpoints are loaded with strict key verification (DTCWT filter buffers
    whitelisted only after numerical equality with runtime-constructed filters,
    as established by verification/verify_eval_pipeline.py);
  - voxel subsampling for calibration is seeded and recorded in the manifest.

Example:
  python run_revision_eval.py \
    --model-type pfgd --run-name ablation_C_site1_p0fix_fast --fold-site 1 \
    --output-dir ../experiment_outputs/C_site1_revision
"""
from __future__ import annotations

import argparse
import json
import math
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
# eval_entropy_risk resolves its code root at import time via ESWA_CODE_ROOT/--code-root.
import os  # noqa: E402
os.environ.setdefault("ESWA_CODE_ROOT", str(CODE_ROOT))

import eval_entropy_risk as eer  # noqa: E402  (archived module; metric definitions)
from models import create_baseline_unet, create_pfgd  # noqa: E402

DTCWT_FILTER_KEYS = {
    "dtcwt._fwd.h0o", "dtcwt._fwd.h1o", "dtcwt._fwd.h0a", "dtcwt._fwd.h0b",
    "dtcwt._fwd.h1a", "dtcwt._fwd.h1b", "dtcwt._inv.g0o", "dtcwt._inv.g1o",
    "dtcwt._inv.g0a", "dtcwt._inv.g0b", "dtcwt._inv.g1a", "dtcwt._inv.g1b",
}

NESTED_REGIONS = ("WT", "TC", "ET")


class ModelAdapter(torch.nn.Module):
    """Give both model types the call signature the archived loops expect."""

    def __init__(self, model: torch.nn.Module, model_type: str) -> None:
        super().__init__()
        self.model = model
        self.model_type = model_type

    def forward(self, x, perturb_mode="none"):  # noqa: ARG002 - fixed signature
        return self.model(x) if self.model_type == "unet" else self.model(x, perturb_mode=perturb_mode)


def load_model_strict(model_type: str, checkpoint: Path, device: torch.device) -> ModelAdapter:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    cfg = eer.normalize_config(ckpt.get("config", {}) or {})
    if model_type == "unet":
        model = create_baseline_unet(
            in_channels=cfg.get("in_channels", 4),
            out_channels=cfg.get("out_channels", 4),
            base_filters=cfg.get("base_filters", 32),
        )
    else:
        model = create_pfgd(
            in_channels=cfg.get("in_channels", 4),
            out_channels=cfg.get("out_channels", 4),
            base_filters=cfg.get("base_filters", 32),
            dtcwt_levels=cfg.get("dtcwt_levels", 2),
            vib_latent_dim=cfg.get("vib_latent_dim", 128),
            vib_hidden_dim=cfg.get("vib_hidden_dim", 256),
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    extra = [k for k in unexpected if k not in DTCWT_FILTER_KEYS]
    if missing or extra:
        raise RuntimeError(
            f"Checkpoint key mismatch for {checkpoint}: missing={missing[:4]} extra={extra[:4]}"
        )
    model.eval()
    return ModelAdapter(model.to(device), model_type)


def nested_region_dice(pred: np.ndarray, target: np.ndarray) -> dict:
    """BraTS-style nested regions from hierarchical class-index maps."""
    regions = {
        "WT": (pred > 0, target > 0),
        "TC": (pred >= 2, target >= 2),
        "ET": (pred == 3, target == 3),
    }
    out = {}
    for name, (p, t) in regions.items():
        denom = int(p.sum()) + int(t.sum())
        out[f"dice_{name}"] = 1.0 if denom == 0 else float(2.0 * np.logical_and(p, t).sum() / (denom + eer.EPS))
    out["dice_nested_mean"] = float(np.mean([out[f"dice_{r}"] for r in NESTED_REGIONS]))
    return out


def subsample_voxels(rng: np.random.Generator, n_total: int, n_keep: int) -> np.ndarray:
    if n_keep >= n_total:
        return np.arange(n_total)
    return np.sort(rng.choice(n_total, size=n_keep, replace=False))


def calibration_from_samples(logits: np.ndarray, labels: np.ndarray, temperature: float,
                             n_bins: int = 15) -> dict:
    """Confidence ECE / NLL / Brier on stored voxel samples.

    logits: [N, C] float32, labels: [N] int64.
    Foreground-restricted ECE uses voxels with true label > 0 or predicted class > 0.
    """
    scaled = logits / max(temperature, 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    probs = exp / exp.sum(axis=1, keepdims=True)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)

    nll = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    brier = float(((probs - onehot) ** 2).sum(axis=1).mean())

    def ece(mask: np.ndarray) -> float:
        if mask.sum() == 0:
            return float("nan")
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(conf[mask], edges[1:-1]), 0, n_bins - 1)
        total = int(mask.sum())
        val = 0.0
        for b in range(n_bins):
            sel = idx == b
            if sel.any():
                val += sel.sum() / total * abs(float(correct[mask][sel].mean()) - float(conf[mask][sel].mean()))
        return float(val)

    fg_mask = (labels > 0) | (pred > 0)
    return {"ece": ece(np.ones(len(labels), dtype=bool)),
            "ece_foreground": ece(fg_mask),
            "nll": nll, "brier": brier,
            "mean_confidence": float(conf.mean()), "accuracy": float(correct.mean())}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    def nll_at(log_t: float) -> float:
        t = math.exp(log_t)
        scaled = logits / t
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        log_probs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        return float(-log_probs[np.arange(len(labels)), labels].mean())

    res = minimize_scalar(nll_at, bounds=(math.log(0.25), math.log(10.0)), method="bounded")
    return float(math.exp(res.x))


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    checkpoint = (Path(args.checkpoint_path) if args.checkpoint_path
                  else RUNS_ROOT / args.run_name / "checkpoints" / "best_model.pth")
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")

    model = load_model_strict(args.model_type, checkpoint, device)
    source_ds, target_ds = eer.build_loso_datasets(
        str(DATA_ROOT), args.fold_site, args.max_target_cases, args.max_threshold_cases
    )
    source_loader = DataLoader(source_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)
    target_loader = DataLoader(target_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    print("=" * 72)
    print(f"Revision eval: run={args.run_name} type={args.model_type} fold={args.fold_site}")
    print(f"Device: {device} | source cases: {len(source_ds)} | target cases: {len(target_ds)}")
    print("=" * 72)

    # ---------------- source pass: risk thresholds + calibration fit data ----------
    print("\n[1/2] Source pass (thresholds + temperature fit)...")
    source_risks: list[float] = []
    src_logits_store: list[np.ndarray] = []
    src_labels_store: list[np.ndarray] = []
    for i, batch in enumerate(source_loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        out = model(images, perturb_mode="none")
        seg_logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = eer.normalized_entropy(seg_logits)
        pred = seg_logits.argmax(dim=1, keepdim=True)
        if entropy.shape[2:] != pred.shape[2:]:
            entropy = F.interpolate(entropy, size=pred.shape[2:], mode="trilinear", align_corners=False)
        entropy_np = entropy.squeeze().cpu().numpy()
        pred_np = pred.squeeze().cpu().numpy()
        source_risks.append(eer.case_risk_score(entropy_np, pred_np, args.top_fraction, args.neighborhood_iters))

        rng = np.random.default_rng(args.seed * 1_000_003 + i)
        flat_logits = seg_logits.squeeze(0).permute(1, 2, 3, 0).reshape(-1, seg_logits.shape[1]).cpu().numpy()
        flat_labels = labels.squeeze().reshape(-1).cpu().numpy()
        keep = subsample_voxels(rng, flat_labels.size, args.calibration_voxels_per_case)
        src_logits_store.append(flat_logits[keep].astype(np.float32))
        src_labels_store.append(flat_labels[keep])
        if (i + 1) % 32 == 0:
            print(f"  source {i + 1}/{len(source_loader)}")

    q33 = float(np.quantile(source_risks, 1.0 / 3.0))
    q66 = float(np.quantile(source_risks, 2.0 / 3.0))
    print(f"  Q33={q33:.4f} Q66={q66:.4f}")

    src_logits = np.concatenate(src_logits_store)
    src_labels = np.concatenate(src_labels_store)
    temperature = fit_temperature(src_logits, src_labels)
    print(f"  fitted temperature T={temperature:.4f} on {len(src_labels)} source voxels")
    del src_logits_store, src_labels_store

    # ---------------- target pass: full per-case products ----------------
    print("\n[2/2] Target pass (entropy risk + nested regions + calibration)...")
    rows: list[dict] = []
    tgt_logits_store: list[np.ndarray] = []
    tgt_labels_store: list[np.ndarray] = []
    for i, batch in enumerate(target_loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        case_id = eer.scalar_from_batch(batch.get("case_id", [f"case_{i}"]))
        site_id = eer.scalar_from_batch(batch.get("site_id", [""]))

        start = time.time()
        out = model(images, perturb_mode="none")
        seg_logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = eer.normalized_entropy(seg_logits)
        pred = seg_logits.argmax(dim=1, keepdim=True)
        if entropy.shape[2:] != labels.shape[2:]:
            entropy = F.interpolate(entropy, size=labels.shape[2:], mode="trilinear", align_corners=False)
        elapsed = time.time() - start

        pred_np = pred.squeeze().cpu().numpy()
        target_np = labels.squeeze().cpu().numpy()
        entropy_np = entropy.squeeze().cpu().numpy()

        metrics = eer.segmentation_metrics(pred_np, target_np, args.num_classes, compute_hd95=False)
        region = eer.tumor_neighborhood(pred_np, args.neighborhood_iters)
        risk = eer.case_risk_score(entropy_np, pred_np, args.top_fraction, args.neighborhood_iters)
        # D1: k=20% is the revised primary operating point; extra fractions are
        # computed alongside the k=5% protocol-of-record column for continuity.
        extra_risks = {
            f"risk_k{int(k * 100):d}": eer.top_fraction_mean(entropy_np[region], k)
            for k in args.extra_risk_fractions
        }
        voxel_thr = float(np.quantile(entropy_np[region], args.voxel_high_quantile)) if region.any() \
            else float(np.quantile(entropy_np, args.voxel_high_quantile))
        fn = eer.fn_sensitivity(entropy_np, pred_np, target_np, voxel_thr)
        nested = nested_region_dice(pred_np, target_np)

        rows.append({
            "case_id": str(case_id),
            "site_id": int(site_id) if str(site_id).isdigit() else site_id,
            "risk_score": risk,
            **extra_risks,
            "entropy_mean": float(entropy_np.mean()),
            "entropy_top_fraction": args.top_fraction,
            "voxel_high_entropy_threshold": voxel_thr,
            "seconds": elapsed,
            **metrics,
            **fn,
            **nested,
        })

        rng = np.random.default_rng(args.seed * 7_000_003 + i)
        flat_logits = seg_logits.squeeze(0).permute(1, 2, 3, 0).reshape(-1, seg_logits.shape[1]).cpu().numpy()
        flat_labels = labels.squeeze().reshape(-1).cpu().numpy()
        keep = subsample_voxels(rng, flat_labels.size, args.calibration_voxels_per_case)
        tgt_logits_store.append(flat_logits[keep].astype(np.float32))
        tgt_labels_store.append(flat_labels[keep])
        if (i + 1) % 64 == 0:
            print(f"  target {i + 1}/{len(target_loader)}")

    eer.assign_risk_groups(rows, q33, q66)
    group_summaries = {g: eer.summarize_numeric([r for r in rows if r["risk_group"] == g])
                       for g in ("low", "medium", "high")}
    risks = [r["risk_score"] for r in rows]
    errors = [1.0 - r["dice_mean"] for r in rows]

    tgt_logits = np.concatenate(tgt_logits_store)
    tgt_labels = np.concatenate(tgt_labels_store)
    calibration = {
        "voxels_sampled": int(len(tgt_labels)),
        "voxels_per_case": args.calibration_voxels_per_case,
        "temperature": temperature,
        "pre_scaling": calibration_from_samples(tgt_logits, tgt_labels, 1.0),
        "post_scaling": calibration_from_samples(tgt_logits, tgt_labels, temperature),
        "note": ("Confidence ECE/NLL/Brier on uniformly subsampled voxels; "
                 "ece_foreground restricted to voxels with true or predicted tumor. "
                 "Temperature fitted on source-site voxel samples only."),
    }

    summary = {
        "run_name": args.run_name,
        "model_type": args.model_type,
        "fold_site": args.fold_site,
        "target_summary": eer.summarize_numeric(rows),
        "risk_groups": group_summaries,
        "correlations": {"risk_vs_1_minus_dice": eer.pearson_corr(risks, errors)},
        "expert_review_policy": eer.review_policy(rows, args.review_fraction),
        "calibration": calibration,
    }

    eer.csv_dump(output_dir / "entropy_risk_per_case.csv", rows)
    eer.json_dump(output_dir / "entropy_risk_per_case.json", rows)
    eer.json_dump(output_dir / "entropy_risk_summary.json", summary)
    eer.json_dump(output_dir / "risk_thresholds.json", {
        "threshold_source": "non-held-out source cases",
        "num_source_cases": len(source_risks), "q33": q33, "q66": q66,
        "top_fraction": args.top_fraction, "neighborhood_iters": args.neighborhood_iters,
    })
    eer.json_dump(output_dir / "calibration.json", calibration)
    eer.json_dump(output_dir / "RUN_MANIFEST.json", {
        "driver": str(Path(__file__).resolve()),
        "code_root": str(CODE_ROOT),
        "checkpoint": str(checkpoint),
        "data_root": str(DATA_ROOT),
        "model_type": args.model_type,
        "fold_site": args.fold_site,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    print("\n[OK] key numbers:")
    print(f"  risk_vs_1_minus_dice = {summary['correlations']['risk_vs_1_minus_dice']:.4f}")
    print(f"  nested WT/TC/ET dice = "
          f"{summary['target_summary'].get('dice_WT_mean', float('nan')):.4f} / "
          f"{summary['target_summary'].get('dice_TC_mean', float('nan')):.4f} / "
          f"{summary['target_summary'].get('dice_ET_mean', float('nan')):.4f}")
    print(f"  ECE pre/post T       = {calibration['pre_scaling']['ece']:.4f} / "
          f"{calibration['post_scaling']['ece']:.4f} (T={temperature:.3f})")
    print(f"  outputs -> {output_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified revision evaluation driver.")
    p.add_argument("--model-type", choices=["pfgd", "unet"], required=True)
    p.add_argument("--run-name", required=True, help="run folder under flagship_dg (ignored if --checkpoint-path is set)")
    p.add_argument("--checkpoint-path", type=str, default=None,
                   help="explicit checkpoint path (e.g. R1 runs outside flagship_dg)")
    p.add_argument("--fold-site", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-classes", type=int, default=4)
    p.add_argument("--max-target-cases", type=int, default=None)
    p.add_argument("--max-threshold-cases", type=int, default=128)
    p.add_argument("--top-fraction", type=float, default=0.05)
    p.add_argument("--extra-risk-fractions", type=float, nargs="*", default=[0.20],
                   help="additional aggregation fractions; D1 makes k=20% the primary operating point")
    p.add_argument("--neighborhood-iters", type=int, default=2)
    p.add_argument("--voxel-high-quantile", type=float, default=0.80)
    p.add_argument("--review-fraction", type=float, default=0.20)
    p.add_argument("--calibration-voxels-per-case", type=int, default=20000)
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader workers for IO prefetch; results are order-stable (shuffle=False).")
    p.add_argument("--seed", type=int, default=20260721)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

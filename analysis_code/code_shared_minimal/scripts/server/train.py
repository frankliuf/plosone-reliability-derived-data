#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
论文一 (Flagship): Server Training Pipeline — RTX 5880 Ada 48GB

Target: NVIDIA RTX 5880 Ada, 48 GB VRAM
Budget: <= 40 GB VRAM (Feng's requirement)

Modes:
  IID:       standard BraTS training
  LoSO:      Leave-One-Site-Out on FeTS (--fold-site N)
  Ablation:  A=Baseline, B=+DomainCls, C=+KL, D=+Orth, E=+Uncertainty

Usage:
  start cmd /k "cd /d C:\liuf\code\code_shared && python scripts\server\train.py --mode A --fold-site 1"
  start cmd /k "cd /d C:\liuf\code\code_shared && python scripts\server\train.py --mode LoSO --fold-site 2"
  start cmd /k "cd /d C:\liuf\code\code_shared && python scripts\server\train.py --mode B --fold-site 1 --dry-run"

Server deployment:
  1. Copy entire code_shared/ to C:\liuf\code\code_shared\
  2. Verify: python scripts/server/train.py --dry-run --mode A --fold-site 1
  3. Launch training per usage above
"""
import os, sys, argparse, time, warnings, json, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gc
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ── Path resolution: works from C:\liuf\code\code_shared\ ──
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from utils import (
    seed_everything, load_config, validate_training_config,
    ExperimentTracker, NaNDetector, TrainLogger, SafeJSONEncoder,
    kl_anneal_schedule, dice_score,
)
from data.dataset import (
    BraTSDataset, FeTSDataset, get_fets_loso_splits,
    fets_label_to_class, validate_fets_labels,
)
from models import create_baseline_unet, create_pfgd
from losses import AblationLoss, Paper4TotalLoss, BaselineLoss
from losses import DomainClassifier


# ═══════════════════════════════════════════════════════════
# Server constants
# ═══════════════════════════════════════════════════════════

SERVER_VRAM_BUDGET_GB = 40.0      # Feng's hard limit
SERVER_DATA_ROOT = r"C:\liuf\data\processed"
SERVER_OUTPUT_ROOT = r"C:\liuf\experiments"
SERVER_DEFAULT_BATCH = 4
SERVER_DEFAULT_WORKERS = 4
SERVER_DEFAULT_EPOCHS = 200
SERVER_DEFAULT_LR = 1e-4
SERVER_FREE_VRAM_RESERVE_GB = 1.0
SERVER_DEFAULT_VAL_BATCH = 2
SERVER_DEFAULT_SAVE_EVERY = 10


def recover_best_from_history(exp_dir: Path, checkpoint_metrics: dict = None, checkpoint_epoch: int = 0):
    """Recover best validation Dice/epoch from checkpoint and run logs."""
    best_dice = 0.0
    best_epoch = 0
    candidates = []
    checkpoint_metrics = checkpoint_metrics or {}

    for key in ("best_val_dice", "val_dice"):
        value = checkpoint_metrics.get(key)
        if value is not None:
            candidates.append((float(value), int(checkpoint_metrics.get("epoch", checkpoint_epoch) or checkpoint_epoch)))

    summary_path = exp_dir / "summary.json"
    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            if summary.get("best_val_dice") is not None:
                candidates.append((
                    float(summary["best_val_dice"]),
                    int(summary.get("best_epoch", 0) or 0),
                ))
        except Exception:
            pass

    metrics_path = exp_dir / "metrics.json"
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            for entry in history:
                if entry.get("val_dice") is not None:
                    candidates.append((
                        float(entry["val_dice"]),
                        int(entry.get("epoch", 0) or 0) + 1,
                    ))
        except Exception:
            pass

    if candidates:
        best_dice, best_epoch = max(candidates, key=lambda item: item[0])
    return best_dice, best_epoch


def normalize_config(cfg: dict) -> dict:
    """Flatten nested YAML sections into the keys used by this script."""
    cfg = dict(cfg or {})
    model_cfg = cfg.get("model", {}) or {}
    training_cfg = cfg.get("training", {}) or {}
    loss_cfg = cfg.get("loss", {}) or {}

    for key in ("in_channels", "out_channels", "base_filters",
                "dtcwt_levels", "vib_latent_dim", "vib_hidden_dim"):
        if key in model_cfg:
            cfg.setdefault(key, model_cfg[key])

    for key in ("batch_size", "num_workers", "persistent_workers",
                "prefetch_factor", "lr", "epochs"):
        nested_key = "num_epochs" if key == "epochs" else key
        if nested_key in training_cfg:
            cfg.setdefault(key, training_cfg[nested_key])

    for key in ("alpha_orth", "gamma_phase", "lambda_unc", "domain_lambda"):
        if key in loss_cfg:
            cfg.setdefault(key, loss_cfg[key])

    if "resolution" in cfg and "patch_size" not in cfg:
        cfg["patch_size"] = cfg["resolution"]

    return cfg


# ═══════════════════════════════════════════════════════════
# FeTS LoSO Dataset Wrapper (NO double conversion)
# ═══════════════════════════════════════════════════════════

class FeTSLoDataset:
    """FeTS dataset with site-based LoSO splitting.
    Labels come directly from FeTSDataset — NO additional conversion."""
    def __init__(self, data_root, sites=None, exclude_sites=None):
        self.ds = FeTSDataset(data_root)
        self.case_to_index = {case: idx for idx, case in enumerate(self.ds.cases)}
        self.site_map = self.ds.site_map
        valid = []
        for c in self.ds.cases:
            case_stem = c.replace('.nii.gz', '')
            sid = self.site_map.get(case_stem, -1)
            if exclude_sites is not None and sid in exclude_sites:
                continue
            if sites is not None and sid not in sites:
                continue
            valid.append((c, sid))
        self.cases = valid

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case_id, site_id = self.cases[idx]
        raw = self.ds[self.case_to_index[case_id]]
        return {
            'image': raw['image'],
            'label': raw['label'],
            'case_id': case_id,
            'site_id': site_id,
        }


# ═══════════════════════════════════════════════════════════
# VRAM check
# ═══════════════════════════════════════════════════════════

def check_vram_budget(batch_size, data_shape, device, halt_on_exceed=True, model_type="pfgd", cfg=None):
    """
    Estimate and validate VRAM usage against SERVER_VRAM_BUDGET_GB.

    Args:
        batch_size: training batch size
        data_shape: (D, H, W) spatial dimensions
        device: torch device
        halt_on_exceed: if True, raise RuntimeError when exceeded

    Returns:
        dict with estimated GB, budget GB, within_budget flag
    """
    if device.type != "cuda":
        return {"estimated_gb": 0, "budget_gb": SERVER_VRAM_BUDGET_GB, "within_budget": True}

    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    free_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)

    # Estimate: use a small test tensor to measure per-sample memory
    torch.cuda.reset_peak_memory_stats()
    D, H, W = data_shape if len(data_shape) == 3 else (data_shape[1] if len(data_shape) == 4 else data_shape)
    test_input = torch.randn(1, 4, min(D, 240), min(H, 240), min(W, 155), device=device)

    # Import model here to avoid circular import
    cfg = cfg or {}
    from models import create_baseline_unet, create_pfgd
    if str(model_type).lower() == "unet":
        tmp_model = create_baseline_unet(
            in_channels=cfg.get("in_channels", 4),
            out_channels=cfg.get("out_channels", 4),
            base_filters=cfg.get("base_filters", 32),
        ).to(device)
    else:
        tmp_model = create_pfgd(
            in_channels=cfg.get("in_channels", 4),
            out_channels=cfg.get("out_channels", 4),
            base_filters=cfg.get("base_filters", 32),
            dtcwt_levels=cfg.get("dtcwt_levels", 2),
            vib_latent_dim=cfg.get("vib_latent_dim", 128),
            vib_hidden_dim=cfg.get("vib_hidden_dim", 256),
        ).to(device)
    tmp_model.eval()
    with torch.no_grad(), autocast(device_type="cuda"):
        _ = tmp_model(test_input)

    per_sample_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del tmp_model, test_input
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Training: forward + backward ~ 2.5x forward (gradients + optimizer states)
    multiplier = 2.5
    estimated_mb = per_sample_mb * batch_size * multiplier
    estimated_gb = estimated_mb / 1024

    # Must satisfy both the project budget and the actual free-memory budget.
    # Keep a small absolute reserve instead of a 10% reserve; on a 48 GB card
    # the 10% rule is too conservative and blocks known-runnable batch sizes.
    within_budget = estimated_gb <= SERVER_VRAM_BUDGET_GB
    runnable_free_gb = max(0.0, free_gb - SERVER_FREE_VRAM_RESERVE_GB)
    within_free = estimated_gb <= runnable_free_gb
    within = within_budget and within_free

    result = {
        "per_sample_mb": per_sample_mb,
        "batch_size": batch_size,
        "estimated_gb": estimated_gb,
        "budget_gb": SERVER_VRAM_BUDGET_GB,
        "total_gb": total_gb,
        "free_gb": free_gb,
        "free_reserve_gb": SERVER_FREE_VRAM_RESERVE_GB,
        "runnable_free_gb": runnable_free_gb,
        "within_project_budget": within_budget,
        "within_free_memory": within_free,
        "within_budget": within,
    }

    if halt_on_exceed and not within:
        raise RuntimeError(
            f"VRAM estimate {estimated_gb:.1f} GB is not runnable under current limits.\n"
            f"  Project budget: {SERVER_VRAM_BUDGET_GB:.1f} GB "
            f"({'OK' if within_budget else 'EXCEEDED'})\n"
            f"  Current free GPU memory: {free_gb:.1f} GB "
            f"(reserve {SERVER_FREE_VRAM_RESERVE_GB:.1f} GB) "
            f"({'OK' if within_free else 'EXCEEDED'})\n"
            f"  Reduce --batch-size (current={batch_size}) or use --grad-accum.\n"
            f"  GPU total: {total_gb:.1f} GB, free: {free_gb:.1f} GB"
        )

    return result


# ═══════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════

def create_dataloaders(cfg, fold_site=None):
    """Create train/val dataloaders for FeTS LoSO or BraTS IID."""
    data_root = cfg["data_root"]
    batch_size = cfg.get("batch_size", SERVER_DEFAULT_BATCH)
    val_batch_size = cfg.get("val_batch_size", SERVER_DEFAULT_VAL_BATCH)
    num_workers = cfg.get("num_workers", SERVER_DEFAULT_WORKERS)
    val_num_workers = cfg.get("val_num_workers", min(2, num_workers))
    persistent = cfg.get("persistent_workers", True)

    if num_workers == 0:
        persistent = False
    prefetch = cfg.get("prefetch_factor", 2)
    val_persistent = persistent and val_num_workers > 0

    if fold_site is not None:
        validate_fets_labels(data_root, max_cases=3)
        all_sites = sorted(set(FeTSDataset(data_root).site_map.values()))
        train_sites = [s for s in all_sites if s != fold_site]
        train_ds = FeTSLoDataset(data_root, sites=train_sites)
        val_ds = FeTSLoDataset(data_root, exclude_sites=train_sites)
    else:
        train_ds = BraTSDataset(data_root, split="train")
        val_ds = BraTSDataset(data_root, split="val")

    dl_kwargs = dict(batch_size=batch_size, pin_memory=True, persistent_workers=persistent)
    if num_workers > 0:
        dl_kwargs["num_workers"] = num_workers
        dl_kwargs["prefetch_factor"] = prefetch

    train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_kwargs = dict(batch_size=val_batch_size, shuffle=False, pin_memory=True)
    if val_num_workers > 0:
        val_kwargs.update(
            num_workers=val_num_workers,
            persistent_workers=val_persistent,
            prefetch_factor=prefetch,
        )
    else:
        val_kwargs["num_workers"] = 0
    val_loader = DataLoader(val_ds, **val_kwargs)
    return train_loader, val_loader


# ═══════════════════════════════════════════════════════════
# Model / Loss
# ═══════════════════════════════════════════════════════════

def build_model(cfg):
    model_type = str(cfg.get("model_type", "pfgd")).lower()
    if model_type == "unet":
        return create_baseline_unet(
            in_channels=cfg.get("in_channels", 4),
            out_channels=cfg.get("out_channels", 4),
            base_filters=cfg.get("base_filters", 32),
        )
    return create_pfgd(
        in_channels=cfg.get("in_channels", 4),
        out_channels=cfg.get("out_channels", 4),
        base_filters=cfg.get("base_filters", 32),
        dtcwt_levels=cfg.get("dtcwt_levels", 2),
        vib_latent_dim=cfg.get("vib_latent_dim", 128),
        vib_hidden_dim=cfg.get("vib_hidden_dim", 256),
    )


def build_loss(mode: str, cfg: dict = None):
    """Ablation loss builder.

    Phase consistency is disabled in the current feature-space FiLM training
    path because PFGDNet does not reconstruct amplitude-augmented images during
    training. Keeping it enabled would make L_phase identically zero
    (phase_aug == phase_orig), which is misleading for ablation results.
    """
    cfg = cfg or {}
    if str(cfg.get("model_type", "pfgd")).lower() == "unet":
        return BaselineLoss()

    alpha_orth = cfg.get("alpha_orth", 0.1)
    gamma_phase = cfg.get("gamma_phase", 0.05)
    lambda_unc = cfg.get("lambda_unc", 0.1)
    domain_lambda = cfg.get("domain_lambda", 0.05)

    def with_domain_lambda(loss):
        loss.domain_lambda = domain_lambda
        return loss

    mode = mode.upper()
    if mode in ('A', 'LOSO'):
        return with_domain_lambda(AblationLoss(
            use_kl=False, use_orth=False, use_phase=False, use_unc=False,
            alpha_orth=alpha_orth, gamma_phase=gamma_phase,
            lambda_unc=lambda_unc))
    elif mode == 'B':
        return with_domain_lambda(AblationLoss(
            use_kl=False, use_orth=False, use_phase=False, use_unc=False,
            alpha_orth=alpha_orth, gamma_phase=gamma_phase,
            lambda_unc=lambda_unc))
    elif mode == 'C':
        return with_domain_lambda(AblationLoss(
            use_kl=True, use_orth=False, use_phase=False, use_unc=False,
            alpha_orth=alpha_orth, gamma_phase=gamma_phase,
            lambda_unc=lambda_unc))
    elif mode == 'D':
        return with_domain_lambda(AblationLoss(
            use_kl=True, use_orth=True, use_phase=False, use_unc=False,
            alpha_orth=alpha_orth, gamma_phase=gamma_phase,
            lambda_unc=lambda_unc))
    elif mode == 'E':
        return with_domain_lambda(AblationLoss(
            use_kl=True, use_orth=True, use_phase=False, use_unc=True,
            alpha_orth=alpha_orth, gamma_phase=gamma_phase,
            lambda_unc=lambda_unc))
    return with_domain_lambda(AblationLoss(
        use_kl=True, use_orth=True, use_phase=False, use_unc=True,
        alpha_orth=alpha_orth, gamma_phase=gamma_phase,
        lambda_unc=lambda_unc))


# ═══════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════

def train_epoch(model, loader, criterion, optimizer, scaler, device,
                epoch, total_epochs, logger, domain_cls=None, domain_optimizer=None):
    model.train()
    losses_sum = {"total": 0, "seg": 0, "kl": 0, "orth": 0, "phase": 0, "unc": 0, "dom": 0}
    skipped_batches = 0
    consecutive_skips = 0
    max_consecutive_skips = 5
    n_batches = len(loader)
    beta = kl_anneal_schedule(epoch, total_epochs // 2, max_beta=1.0)
    has_beta = hasattr(criterion, 'set_beta')
    if has_beta:
        criterion.set_beta(beta)

    for batch_idx, batch in enumerate(loader):
        images = batch['image'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)

        if not torch.isfinite(images).all():
            skipped_batches += 1
            consecutive_skips += 1
            case_ids = batch.get('case_id', ['unknown'])
            logger.log(f"  [WARN] Non-finite input at epoch {epoch}, batch {batch_idx}; "
                       f"cases={list(case_ids)[:4]}. Skipping batch.")
            if consecutive_skips >= max_consecutive_skips:
                raise RuntimeError(f"Too many consecutive skipped batches ({consecutive_skips}).")
            continue

        with autocast(device_type="cuda"):
            out = model(images)
            losses = criterion(out, labels)

            # NaN detection
            if batch_idx == 0 or batch_idx % 100 == 0:
                NaNDetector.check_dict(out, halt=True)

            loss_total = losses['total']
            if not torch.isfinite(loss_total):
                skipped_batches += 1
                consecutive_skips += 1
                optimizer.zero_grad(set_to_none=True)
                if domain_optimizer is not None and domain_cls is not None:
                    domain_optimizer.zero_grad(set_to_none=True)
                case_ids = batch.get('case_id', ['unknown'])
                logger.log(f"  [WARN] Non-finite loss at epoch {epoch}, batch {batch_idx}; "
                           f"cases={list(case_ids)[:4]}. Skipping batch.")
                if consecutive_skips >= max_consecutive_skips:
                    raise RuntimeError(f"Too many consecutive skipped batches ({consecutive_skips}).")
                continue

            # Domain classifier (Modes B+)
            loss_dom = torch.tensor(0.0, device=device)
            if domain_cls is not None and 'site_id' in batch:
                site_ids = torch.tensor([int(s) for s in batch['site_id']],
                                       device=device, dtype=torch.long)
                # Sites are 1-indexed, class labels must be 0-indexed
                # Clamp to [0, n_sites-1] as safety (unknown sites mapped to 0)
                n_sites = domain_cls.net[-1].out_features
                site_target = (site_ids - 1).clamp(0, n_sites - 1)
                domain_lambda = getattr(criterion, "domain_lambda", 0.05)
                # Keep the gradient path into z_domain so domain supervision
                # actually shapes the VIB encoder. Detaching here would train
                # only the classifier and invalidate the disentanglement claim.
                dom_logits = domain_cls(out['z_domain'])
                loss_dom = F.cross_entropy(dom_logits, site_target)
                loss_total = loss_total + domain_lambda * loss_dom
                losses['dom'] = loss_dom

        optimizer.zero_grad(set_to_none=True)
        if domain_optimizer is not None and domain_cls is not None:
            domain_optimizer.zero_grad(set_to_none=True)

        scaler.scale(loss_total).backward()

        # Unscale before gradient clipping (required by AMP)
        scaler.unscale_(optimizer)
        if domain_optimizer is not None and domain_cls is not None:
            scaler.unscale_(domain_optimizer)

        # Gradient clipping — prevent NaN/Inf from AMP overflow
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if domain_cls is not None:
            torch.nn.utils.clip_grad_norm_(domain_cls.parameters(), max_norm=1.0)

        # Gradient NaN check (after unscale, before step). Treat isolated
        # AMP overflows as skipped batches instead of killing a long run.
        bad_model_grad = NaNDetector.check_gradients(model.named_parameters(), halt=False)
        bad_domain_grad = (
            domain_cls is not None and
            NaNDetector.check_gradients(domain_cls.named_parameters(), halt=False)
        )
        if bad_model_grad or bad_domain_grad:
            skipped_batches += 1
            consecutive_skips += 1
            optimizer.zero_grad(set_to_none=True)
            if domain_optimizer is not None and domain_cls is not None:
                domain_optimizer.zero_grad(set_to_none=True)
            scaler.update()
            case_ids = batch.get('case_id', ['unknown'])
            logger.log(f"  [WARN] Non-finite gradients at epoch {epoch}, batch {batch_idx}; "
                       f"cases={list(case_ids)[:4]}. Skipping optimizer step "
                       f"(consecutive_skips={consecutive_skips}).")
            if consecutive_skips >= max_consecutive_skips:
                raise RuntimeError(f"Too many consecutive skipped batches ({consecutive_skips}).")
            continue

        scaler.step(optimizer)
        if domain_optimizer is not None and domain_cls is not None:
            scaler.step(domain_optimizer)
        scaler.update()
        consecutive_skips = 0

        for k in losses_sum:
            v = losses.get(k, 0.0)
            losses_sum[k] += v.item() if hasattr(v, 'item') else float(v)

        if batch_idx % 50 == 0 or batch_idx == n_batches - 1:
            items = [f"L={loss_total.item():.4f}"]
            if losses.get('kl', 0.0) != 0.0:
                kl_val = losses['kl']
                items.append(f"kl={kl_val.item():.4f}" if hasattr(kl_val, 'item') else f"kl={kl_val:.4f}")
            beta_text = f" | beta={beta:.3f}" if has_beta else ""
            logger.log(f"  Epoch {epoch:3d}/{total_epochs} | Batch {batch_idx:3d}/{n_batches} | "
                       f"{' '.join(items)}{beta_text}")

    denom = max(1, n_batches - skipped_batches)
    averaged = {k: v / denom for k, v in losses_sum.items()}
    averaged["skipped_batches"] = skipped_batches
    if skipped_batches:
        logger.log(f"  [WARN] Epoch {epoch}: skipped {skipped_batches}/{n_batches} batches.")
    return averaged


@torch.no_grad()
def validate(model, loader, device):
    """Per-case validation. Returns mean Dice."""
    model.eval()
    dice_vals = []
    for batch in loader:
        images = batch['image'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        with autocast(device_type="cuda"):
            out = model(images)
            seg_logits = out['seg_logits'] if isinstance(out, dict) else out
        for i in range(images.shape[0]):
            d = dice_score(seg_logits[i:i+1], labels[i:i+1])
            dice_vals.append(d['dice_mean'])
    return float(np.mean(dice_vals)) if dice_vals else 0.0


def save_dice_per_case(model, loader, device, n_classes, output_path):
    """Save per-case Dice for statistical analysis."""
    model.eval()
    results = []
    for batch in loader:
        images = batch['image'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        with autocast(device_type="cuda"):
            out = model(images)
            seg_logits = out['seg_logits'] if isinstance(out, dict) else out
        for i in range(images.shape[0]):
            d = dice_score(seg_logits[i:i+1], labels[i:i+1], n_classes=n_classes)
            case_id = batch['case_id'][i] if 'case_id' in batch else f'case_{i}'
            results.append({'case': case_id, **{k: v for k, v in d.items()}})

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, cls=SafeJSONEncoder)
    dice_list = [r['dice_mean'] for r in results]
    print(f"  Per-case Dice: {np.mean(dice_list):.4f} +- {np.std(dice_list):.4f} ({len(results)} cases)")
    return float(np.mean(dice_list))


# ═══════════════════════════════════════════════════════════
# Dry-run
# ═══════════════════════════════════════════════════════════

def dry_run(cfg, mode, fold_site):
    """3-Pass Review for server training."""
    print("=" * 70)
    print("  SERVER DRY-RUN: 3-Pass Review (RTX 5880 Ada 48GB)")
    print("=" * 70)

    # Pass 1: Config
    print("\n[Pass 1] Config validation...")
    config_warnings = validate_training_config(cfg)
    if config_warnings:
        for w in config_warnings:
            print(f"  {w}")
    else:
        print("  [OK] All config checks passed")

    # Pass 2: Data + Model
    print("\n[Pass 2] Data + Model...")
    data_root = cfg["data_root"]
    batch_size = cfg.get("batch_size", SERVER_DEFAULT_BATCH)

    if fold_site is not None:
        validate_fets_labels(data_root)
        all_sites = sorted(set(FeTSDataset(data_root).site_map.values()))
        print(f"  FeTS: {len(all_sites)} sites, LoSO fold: site {fold_site} (val), "
              f"{len(all_sites)-1} sites (train)")
    else:
        bra = BraTSDataset(data_root, split="train")
        print(f"  BraTS IID: {len(bra)} train cases")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    model_type = str(cfg.get("model_type", "pfgd")).lower()
    model_label = "3D U-Net" if model_type == "unet" else "PFGDNet"
    print(f"  {model_label}: {n_params:.1f}M params on {device}")

    # Pass 3: VRAM budget
    print("\n[Pass 3] VRAM budget check (limit: 40 GB)...")
    if torch.cuda.is_available():
        spatial = cfg.get("patch_size", [240, 240, 155])
        if isinstance(spatial, int):
            spatial = [spatial] * 3

        vram = check_vram_budget(
            batch_size, spatial, device, halt_on_exceed=False,
            model_type=model_type, cfg=cfg,
        )
        print(f"  Per-sample forward: {vram['per_sample_mb']:.0f} MB")
        print(f"  Batch size: {batch_size}")
        print(f"  Estimated train VRAM: {vram['estimated_gb']:.1f} GB")
        print(f"  Budget: {vram['budget_gb']:.1f} GB")
        print(f"  GPU total: {vram['total_gb']:.1f} GB, free: {vram['free_gb']:.1f} GB")
        print(f"  Free-memory reserve: {vram['free_reserve_gb']:.1f} GB")
        print(f"  Project budget check: {'OK' if vram['within_project_budget'] else 'EXCEEDED'}")
        print(f"  Free-memory check: {'OK' if vram['within_free_memory'] else 'EXCEEDED'}")
        status = "[OK] Runnable" if vram['within_budget'] else "[ERR] NOT RUNNABLE"
        print(f"  Status: {status}")
        if not vram['within_budget']:
            max_bs_budget = int(SERVER_VRAM_BUDGET_GB * 1024 / (vram['per_sample_mb'] * 2.5))
            max_bs_free = int(vram['runnable_free_gb'] * 1024 / (vram['per_sample_mb'] * 2.5))
            print(f"  Suggested max batch_size by project budget: {max_bs_budget}")
            print(f"  Suggested max batch_size by current free memory: {max_bs_free}")

    # Mode info
    print(f"\n  Model type: {model_type}")
    print(f"  Mode: {mode}")
    print(f"  Validation batch size: {cfg.get('val_batch_size', SERVER_DEFAULT_VAL_BATCH)}")
    print(f"  Validation workers: {cfg.get('val_num_workers', min(2, cfg.get('num_workers', 0)))}")
    print(f"  Validation interval: every {cfg.get('val_every', 1)} epoch(s)")
    print(f"  Epoch checkpoint interval: {cfg.get('save_every', SERVER_DEFAULT_SAVE_EVERY)}")
    if model_type != "unet" and mode in ('B', 'C', 'D', 'E') and fold_site is not None:
        n_sites = len(set(FeTSDataset(data_root).site_map.values()))
        print(f"  Domain classifier: {n_sites} classes")
    if mode in ('C', 'D', 'E'):
        print("  KL annealing: 0 -> 1")
    if mode in ('D', 'E'):
        print("  Orthogonality regularization: enabled")
    if mode == 'E':
        print("  Uncertainty head loss: enabled (optional sensitivity; no Two-Pass TTA)")

    print("\n  [OK] Dry-run complete.")
    print(f"  Launch: start cmd /k \"cd /d C:\\liuf\\code\\code_shared && "
          f"python scripts\\server\\train.py --model-type {model_type} --mode {mode} --fold-site {fold_site}\"")


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="论文一 Server Training (RTX 5880 Ada 48GB)")
    parser.add_argument("--mode", type=str, default="A",
                       choices=['A', 'B', 'C', 'D', 'E', 'LoSO', 'IID'],
                       help="Training mode: A/B/C/D/E (ablation), LoSO, IID")
    parser.add_argument("--model-type", type=str, default="pfgd",
                       choices=["pfgd", "unet"],
                       help="Model family: pfgd for DTCWT-FiLM variants, unet for pure 3D U-Net baseline.")
    parser.add_argument("--fold-site", type=int, default=None,
                       help="FeTS site to hold out (1-23). Required for LoSO and Ablation.")
    parser.add_argument("--data-root", type=str, default=SERVER_DATA_ROOT)
    parser.add_argument("--output-root", type=str, default=SERVER_OUTPUT_ROOT)
    parser.add_argument("--config", type=str, default=None,
                       help="YAML config file (overrides defaults)")
    parser.add_argument("--epochs", type=int, default=SERVER_DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None,
                       help="Training DataLoader workers. Defaults to server config.")
    parser.add_argument("--val-batch-size", type=int, default=SERVER_DEFAULT_VAL_BATCH,
                       help="Validation batch size. Server default=2 to reduce full-site validation time.")
    parser.add_argument("--val-num-workers", type=int, default=None,
                       help="Validation DataLoader workers. Defaults to min(2, num_workers).")
    parser.add_argument("--prefetch-factor", type=int, default=2,
                       help="Number of batches prefetched by each DataLoader worker.")
    parser.add_argument("--val-every", type=int, default=1,
                       help="Run full validation every N epochs; always validates the final epoch.")
    parser.add_argument("--save-every", type=int, default=SERVER_DEFAULT_SAVE_EVERY,
                       help="Save epoch_N checkpoint every N epochs; best_model is always saved.")
    parser.add_argument("--lr", type=float, default=SERVER_DEFAULT_LR)
    parser.add_argument("--dry-run", action="store_true",
                       help="3-Pass review only (no training)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    # ── Seed ──
    seed_everything(args.seed)

    # ── Config ──
    cfg = {}
    if args.config:
        cfg = load_config(args.config)
    cfg = normalize_config(cfg)
    cfg.setdefault("data_root", args.data_root)
    cfg.setdefault("batch_size", args.batch_size or 4)
    cfg.setdefault("num_workers", args.num_workers if args.num_workers is not None else SERVER_DEFAULT_WORKERS)
    cfg.setdefault("val_batch_size", args.val_batch_size)
    cfg.setdefault("val_num_workers", args.val_num_workers if args.val_num_workers is not None else min(2, cfg["num_workers"]))
    cfg.setdefault("val_every", args.val_every)
    cfg.setdefault("persistent_workers", True)
    cfg.setdefault("prefetch_factor", args.prefetch_factor)
    cfg.setdefault("lr", args.lr)
    cfg.setdefault("epochs", args.epochs)
    cfg.setdefault("save_every", args.save_every)
    cfg["model_type"] = args.model_type.lower()

    mode = args.mode
    model_type = cfg["model_type"]

    # ── Validation ──
    if mode.upper() in ('A', 'B', 'C', 'D', 'E', 'LOSO'):
        if args.fold_site is None:
            print(f"[ERR] --mode {mode} requires --fold-site")
            sys.exit(1)
    if mode.upper() == 'LOSO':
        mode = 'A'

    # ── Dry-run ──
    if args.dry_run:
        dry_run(cfg, mode, args.fold_site)
        return

    # ── Device ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("[ERR] Server requires CUDA GPU. Exiting.")
        sys.exit(1)

    timestamp = time.strftime("%Y%m%d_%H%M")

    # ── VRAM check before allocating ──
    spatial_ref = [240, 240, 155]  # FeTS/BraTS full resolution
    vram_info = check_vram_budget(
        cfg["batch_size"], spatial_ref, device, halt_on_exceed=True,
        model_type=model_type, cfg=cfg,
    )

    # ── Experiment dir ──
    if args.fold_site is not None:
        if model_type == "unet":
            exp_name = args.exp_name or f"baseline_unet_site{args.fold_site}_{timestamp}"
        else:
            exp_name = args.exp_name or f"ablation_{mode}_site{args.fold_site}_{timestamp}"
    else:
        exp_name = args.exp_name or f"train_{model_type}_{mode}_{timestamp}"

    exp_dir = Path(args.output_root) / "flagship_dg" / exp_name
    tracker = ExperimentTracker(str(exp_dir), cfg, script_name=Path(__file__).name)
    logger = TrainLogger(str(exp_dir))

    logger.log(f"=== 论文一 Server Training | Model: {model_type} | Mode: {mode} ===")
    logger.log(f"Experiment: {exp_dir}")
    logger.log(f"VRAM: {vram_info['estimated_gb']:.1f} GB est / {vram_info['budget_gb']:.1f} GB budget "
               f"(GPU: {vram_info['total_gb']:.1f} GB)")

    # ── Data ──
    logger.log("Loading data...")
    train_loader, val_loader = create_dataloaders(cfg, args.fold_site)
    if len(train_loader.dataset) == 0:
        logger.log(f"[ERR] Empty train dataset. data_root={cfg['data_root']}, fold_site={args.fold_site}")
        sys.exit(1)
    if len(val_loader.dataset) == 0:
        logger.log(f"[ERR] Empty val dataset. fold_site={args.fold_site}")
        sys.exit(1)
    logger.log(f"  Train: {len(train_loader.dataset)} cases, {len(train_loader)} batches")
    logger.log(f"  Val:   {len(val_loader.dataset)} cases, {len(val_loader)} batches")

    # ── Model ──
    logger.log("Building model...")
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    model_label = "3D U-Net" if model_type == "unet" else "PFGDNet"
    logger.log(f"  {model_label}: {n_params:.1f}M params")

    # ── Loss, optimizer, scheduler ──
    criterion = build_loss(mode, cfg)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler("cuda")

    # ── Domain classifier (Modes B+) ──
    domain_cls = None
    domain_optimizer = None
    if model_type != "unet" and mode.upper() in ('B', 'C', 'D', 'E') and args.fold_site is not None:
        n_sites = len(set(FeTSDataset(cfg["data_root"]).site_map.values()))
        domain_cls = DomainClassifier(cfg.get("vib_latent_dim", 128), n_sites).to(device)
        domain_optimizer = optim.Adam(domain_cls.parameters(), lr=args.lr * 0.1)
        logger.log(f"  Domain classifier: {n_sites} sites")

    # ── Resume ──
    start_epoch = 0
    best_dice = 0.0
    best_epoch = 0
    if args.resume:
        saved_epoch, metrics = ExperimentTracker.load_checkpoint(
            args.resume, model, optimizer
        )
        start_epoch = saved_epoch + 1  # resume from next epoch
        best_dice, best_epoch = recover_best_from_history(exp_dir, metrics, saved_epoch + 1)
        logger.log(
            f"  Resumed from epoch {saved_epoch}, starting at {start_epoch}, "
            f"best Dice {best_dice:.4f} (epoch {best_epoch})"
        )

    # ── Training ──
    if model_type == "unet":
        logger.log(f"Training {args.epochs} epochs (pure 3D U-Net baseline; Dice+CE loss)...")
    else:
        logger.log(f"Training {args.epochs} epochs (beta: 0->1 over {args.epochs//2} epochs)...")
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        train_start = time.time()
        train_losses = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            epoch + 1, args.epochs, logger,
            domain_cls=domain_cls, domain_optimizer=domain_optimizer,
        )
        train_seconds = time.time() - train_start

        val_every = max(1, int(cfg.get("val_every", 1) or 1))
        should_validate = ((epoch + 1) % val_every == 0) or (epoch == args.epochs - 1)
        val_seconds = 0.0
        val_dice = best_dice
        if should_validate:
            val_start = time.time()
            val_dice = validate(model, val_loader, device)
            val_seconds = time.time() - val_start
        scheduler.step()

        is_best = should_validate and val_dice > best_dice
        if is_best:
            best_dice = val_dice
            best_epoch = epoch + 1

        metrics = {**train_losses, "val_dice": val_dice,
                   "lr": float(scheduler.get_last_lr()[0]),
                   "train_seconds": train_seconds,
                   "val_seconds": val_seconds}

        save_every = int(cfg.get("save_every", SERVER_DEFAULT_SAVE_EVERY) or 0)
        save_epoch_checkpoint = save_every > 0 and (
            epoch == 0 or (epoch + 1) % save_every == 0 or epoch == args.epochs - 1
        )
        ckpt_start = time.time()
        if is_best or save_epoch_checkpoint:
            tracker.save_checkpoint(
                model, optimizer, epoch, metrics,
                is_best=is_best,
                save_epoch=save_epoch_checkpoint,
            )
        checkpoint_seconds = time.time() - ckpt_start
        metrics["checkpoint_seconds"] = checkpoint_seconds

        elapsed = time.time() - epoch_start
        best_marker = "  *BEST*" if is_best else ""
        val_text = f"{val_dice:.4f}" if should_validate else f"skip(best={best_dice:.4f})"
        logger.log(
            f"Epoch {epoch+1:3d}/{args.epochs} | "
            f"Loss: {train_losses['total']:.4f} | "
            f"Val Dice: {val_text}{best_marker} | "
            f"Train: {train_seconds:.0f}s | Val: {val_seconds:.0f}s | "
            f"Ckpt: {checkpoint_seconds:.0f}s | "
            f"Time: {elapsed:.0f}s"
        )

        # NaN safety
        if should_validate and val_dice != val_dice:
            logger.log("[ERR] Val Dice is NaN! Stopping training.")
            break

        # Save epoch metrics for summary
        logger.log_metrics(epoch, metrics)

    # ── Finalize ──
    logger.log(f"Training complete. Best Val Dice: {best_dice:.4f}")

    # Per-case Dice
    logger.log("Computing per-case Dice...")
    best_model_path = tracker.ckpt_dir / "best_model.pth"
    if best_model_path.exists():
        # Release training-only state before final full-site evaluation. This
        # avoids CUDA fragmentation after long runs and keeps per-case eval at
        # batch size 1 even when faster periodic validation used larger batches.
        del optimizer, scheduler, scaler
        if domain_cls is not None:
            del domain_cls
        if domain_optimizer is not None:
            del domain_optimizer
        gc.collect()
        torch.cuda.empty_cache()

        ExperimentTracker.load_checkpoint(str(best_model_path), model)
        final_eval_cfg = dict(cfg)
        final_eval_cfg["val_batch_size"] = 1
        final_eval_cfg["val_num_workers"] = 0
        _, final_val_loader = create_dataloaders(final_eval_cfg, args.fold_site)
        per_case_path = str(exp_dir / "per_case_results.json")
        save_dice_per_case(model, final_val_loader, device,
                          n_classes=cfg.get("out_channels", 4),
                          output_path=per_case_path)
    else:
        logger.log("[WARN] best_model.pth not found, skipping per-case Dice")

    # Summary
    tracker.save_summary(
        best_epoch=best_epoch,
        best_dice=best_dice,
        extra={
            "per_case_results": "per_case_results.json",
            "model_type": model_type,
            "vram_estimate_gb": vram_info["estimated_gb"],
            "vram_budget_gb": vram_info["budget_gb"],
        },
    )

    logger.log(f"Results saved to {exp_dir}")
    logger.log(f"  summary.json -> best_val_dice: {best_dice:.4f}")
    logger.log(f"  RUN.yaml -> config audit trail")

    print(f"\n[OK] Training complete. {exp_dir}")
    return best_dice


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        print(tb)

        # Best-effort crash log. This catches failures that happen after arg
        # parsing but before TrainLogger is fully available.
        try:
            parser = argparse.ArgumentParser(add_help=False)
            parser.add_argument("--output-root", type=str, default=SERVER_OUTPUT_ROOT)
            parser.add_argument("--exp-name", type=str, default=None)
            parser.add_argument("--mode", type=str, default="A")
            parser.add_argument("--fold-site", type=int, default=None)
            known, _ = parser.parse_known_args()
            crash_root = Path(known.output_root) / "flagship_dg"
            if known.exp_name:
                crash_dir = crash_root / known.exp_name
            else:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                site = f"_site{known.fold_site}" if known.fold_site is not None else ""
                crash_dir = crash_root / f"crash_{known.mode}{site}_{stamp}"
            crash_dir.mkdir(parents=True, exist_ok=True)
            with open(crash_dir / "CRASH_TRACEBACK.txt", "w", encoding="utf-8") as f:
                f.write(tb)
            print(f"[CRASH] Traceback saved to {crash_dir / 'CRASH_TRACEBACK.txt'}")
        except Exception as log_exc:
            print(f"[CRASH] Failed to write crash log: {log_exc}")
        raise

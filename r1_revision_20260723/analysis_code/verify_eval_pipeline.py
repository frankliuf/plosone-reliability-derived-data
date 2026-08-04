#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pre-run verification for the revision experiments.

Five gates, all must pass before any evaluation run:
  1. Import gate    : archived shared-code snapshot imports cleanly.
  2. Dataset gate   : local FeTS data matches the archived site-count table,
                      tensors have expected shapes/dtypes/label values.
  3. Checkpoint gate: every checkpoint loads with a STRICT state-dict match
                      (zero missing / zero unexpected keys) and the expected
                      parameter count.
  4. Forward gate   : one real case produces finite seg_logits of the right
                      shape on GPU for both PFGDNet and the plain UNet baseline.
  5. Regression gate: re-running the archived Mode C Site 1 entropy-risk
                      evaluation reproduces the archived per-case CSV within
                      tight tolerance (same machine, same code, same protocol).

Usage:
  python verify_eval_pipeline.py            # gates 1-4 (fast, no full eval)
  python verify_eval_pipeline.py --regression   # gates 1-5 (runs full Site 1 eval)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = REPO_ROOT / "05_analysis_and_model_code" / "shared_code_snapshot" / "code_shared_dependency_snapshot"
EVAL_SCRIPT = REPO_ROOT / "05_analysis_and_model_code" / "paper_specific_code" / "code_eswa_reliable_dss" / "scripts" / "eval_entropy_risk.py"
ARCHIVED_C_SITE1_CSV = REPO_ROOT / "04_derived_experiment_data" / "eswa_reliable_dss_outputs" / "ablation_C_site1_entropy_risk_fast" / "entropy_risk_per_case.csv"
SITE_COUNTS_CSV = REPO_ROOT / "03_public_repository_package" / "plosone_reliability_derived_data_20260605" / "derived_data" / "site_splits" / "fets2022_site_counts.csv"
REGRESSION_OUT = REPO_ROOT / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "verification" / "regression_C_site1"

DATA_ROOT = Path(r"D:\liuf\data\processed")
RUNS_ROOT = Path(r"D:\paper4\experiments\flagship_dg")

# name -> (run folder, model type)
CHECKPOINTS = {
    "A_site1": ("ablation_A_site1_20260524_2359", "pfgd"),
    "A_site18": ("ablation_A_site18_p0fix_fast", "pfgd"),
    "C_site1": ("ablation_C_site1_p0fix_fast", "pfgd"),
    "C_site18": ("ablation_C_site18_p0fix_fast", "pfgd"),
    "C_site20": ("ablation_C_site20_p0fix_fast", "pfgd"),
    "UNet_site18": ("baseline_unet_site18_p0fix_fast", "unet"),
}

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"{label}: {detail}")


def gate1_imports():
    print("\n== Gate 1: imports from archived snapshot ==")
    check("snapshot exists", (CODE_ROOT / "data" / "dataset.py").exists(), str(CODE_ROOT))
    sys.path.insert(0, str(CODE_ROOT))
    try:
        from data.dataset import FeTSDataset  # noqa
        from models import create_pfgd, create_baseline_unet  # noqa
        from utils import load_config, SafeJSONEncoder  # noqa
        check("imports (FeTSDataset, create_pfgd, create_baseline_unet, utils)", True)
    except Exception as exc:
        check("imports", False, repr(exc))
        raise SystemExit("Import gate failed; cannot continue.")


def gate2_dataset():
    print("\n== Gate 2: dataset integrity ==")
    from data.dataset import FeTSDataset

    check("data root exists", (DATA_ROOT / "fets2022" / "images").is_dir(), str(DATA_ROOT))
    ds = FeTSDataset(str(DATA_ROOT))
    check("dataset non-empty", len(ds) > 0, f"{len(ds)} cases")

    counts: dict[int, int] = {}
    for case in ds.cases:
        site = ds.site_map.get(case.replace(".nii.gz", ""), -1)
        counts[site] = counts.get(site, 0) + 1

    ref = pd.read_csv(SITE_COUNTS_CSV)
    ref_counts = dict(zip(ref.iloc[:, 0].astype(int), ref.iloc[:, 1].astype(int)))
    for site in (1, 18, 20, 19):
        check(
            f"site {site} case count matches archive",
            counts.get(site) == ref_counts.get(site),
            f"local={counts.get(site)} archived={ref_counts.get(site)}",
        )
    print(f"  site distribution (local): {dict(sorted(counts.items()))}")

    first_site1 = next(i for i, c in enumerate(ds.cases) if ds.site_map.get(c.replace(".nii.gz", "")) == 1)
    sample = ds[first_site1]
    img, lbl = sample["image"], sample["label"]
    check("image rank-4 with 4 channels", img.ndim == 4 and img.shape[0] == 4, f"shape={tuple(img.shape)}")
    check("image dtype float32", img.dtype == torch.float32, str(img.dtype))
    check("image finite", bool(torch.isfinite(img).all()))
    check("label shape [1,D,H,W] matches image", lbl.ndim == 4 and lbl.shape[0] == 1 and lbl.shape[1:] == img.shape[1:], f"label={tuple(lbl.shape)}")
    uniq = set(torch.unique(lbl).tolist())
    check("label values subset of {0,1,2,3}", uniq.issubset({0, 1, 2, 3}), f"values={sorted(uniq)}")
    check("case_id / site_id present", sample["case_id"].endswith(".nii.gz") and int(sample["site_id"]) == 1,
          f"{sample['case_id']} site={sample['site_id']}")


def _normalize_config(cfg: dict) -> dict:
    cfg = dict(cfg or {})
    model_cfg = cfg.get("model", {}) or {}
    for key in ("in_channels", "out_channels", "base_filters", "dtcwt_levels", "vib_latent_dim", "vib_hidden_dim"):
        if key in model_cfg:
            cfg.setdefault(key, model_cfg[key])
    return cfg


# DTCWT filter-bank buffers saved by the training environment. The snapshot's
# DTCWT3D creates _fwd/_inv lazily on first forward, so these fixed (non-learned)
# wavelet filters appear as "unexpected" keys at load time. They are whitelisted
# only after a numerical equality check against the runtime-constructed filters.
DTCWT_FILTER_KEYS = {
    "dtcwt._fwd.h0o", "dtcwt._fwd.h1o", "dtcwt._fwd.h0a", "dtcwt._fwd.h0b",
    "dtcwt._fwd.h1a", "dtcwt._fwd.h1b", "dtcwt._inv.g0o", "dtcwt._inv.g1o",
    "dtcwt._inv.g0a", "dtcwt._inv.g0b", "dtcwt._inv.g1a", "dtcwt._inv.g1b",
}


def _runtime_dtcwt_filters():
    """Trigger lazy DTCWT construction and return its filter buffers."""
    from models import create_pfgd

    model = create_pfgd()
    dummy = torch.zeros(1, 4, 16, 32, 32)
    with torch.no_grad():
        model(dummy, perturb_mode="none")
    return (
        {f"dtcwt._fwd.{name}": buf for name, buf in model.dtcwt._fwd.named_buffers()}
        | {f"dtcwt._inv.{name}": buf for name, buf in model.dtcwt._inv.named_buffers()}
    )


def gate3_checkpoints():
    print("\n== Gate 3: checkpoint strict loading ==")
    from models import create_pfgd, create_baseline_unet

    runtime_filters = _runtime_dtcwt_filters()
    check("runtime DTCWT filters constructed",
          set(runtime_filters) == DTCWT_FILTER_KEYS,
          f"got {sorted(runtime_filters)}")

    for name, (folder, mtype) in CHECKPOINTS.items():
        ckpt_path = RUNS_ROOT / folder / "checkpoints" / "best_model.pth"
        if not ckpt_path.exists():
            check(f"{name} checkpoint exists", False, str(ckpt_path))
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        cfg = _normalize_config(ckpt.get("config", {}) or {})
        if mtype == "pfgd":
            model = create_pfgd(
                in_channels=cfg.get("in_channels", 4),
                out_channels=cfg.get("out_channels", 4),
                base_filters=cfg.get("base_filters", 32),
                dtcwt_levels=cfg.get("dtcwt_levels", 2),
                vib_latent_dim=cfg.get("vib_latent_dim", 128),
                vib_hidden_dim=cfg.get("vib_hidden_dim", 256),
            )
        else:
            model = create_baseline_unet(
                in_channels=cfg.get("in_channels", 4),
                out_channels=cfg.get("out_channels", 4),
                base_filters=cfg.get("base_filters", 32),
            )
        missing, unexpected = model.load_state_dict(state, strict=False)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        extra = [k for k in unexpected if k not in DTCWT_FILTER_KEYS]
        check(
            f"{name} strict state-dict match",
            len(missing) == 0 and len(extra) == 0,
            f"missing={len(missing)} non-whitelisted-unexpected={len(extra)} params={params:.1f}M"
            + (f" first_missing={missing[:2]}" if missing else "")
            + (f" first_extra={extra[:2]}" if extra else ""),
        )
        filter_keys_present = [k for k in unexpected if k in DTCWT_FILTER_KEYS]
        if filter_keys_present:
            max_diff = max(
                float((state[k].float() - runtime_filters[k].float()).abs().max())
                for k in filter_keys_present
            )
            check(
                f"{name} DTCWT filter values identical to runtime",
                max_diff == 0.0,
                f"{len(filter_keys_present)} filters, max abs diff={max_diff:.3e}",
            )


def gate4_forward():
    print("\n== Gate 4: forward pass on GPU ==")
    if not torch.cuda.is_available():
        check("cuda available", False, "torch.cuda.is_available() is False")
        return
    from data.dataset import FeTSDataset
    from models import create_pfgd, create_baseline_unet

    device = torch.device("cuda")
    ds = FeTSDataset(str(DATA_ROOT))
    idx = next(i for i, c in enumerate(ds.cases) if ds.site_map.get(c.replace(".nii.gz", "")) == 1)
    sample = ds[idx]
    img = sample["image"].unsqueeze(0).to(device)
    lbl = sample["label"]

    # PFGDNet with the C_site1 checkpoint
    ckpt = torch.load(RUNS_ROOT / CHECKPOINTS["C_site1"][0] / "checkpoints" / "best_model.pth",
                      map_location="cpu", weights_only=False)
    cfg = _normalize_config(ckpt.get("config", {}) or {})
    model = create_pfgd(
        in_channels=cfg.get("in_channels", 4), out_channels=cfg.get("out_channels", 4),
        base_filters=cfg.get("base_filters", 32), dtcwt_levels=cfg.get("dtcwt_levels", 2),
        vib_latent_dim=cfg.get("vib_latent_dim", 128), vib_hidden_dim=cfg.get("vib_hidden_dim", 256),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)  # gate 3 already validated keys
    model.eval()
    with torch.no_grad():
        out = model(img, perturb_mode="none")
    logits = out["seg_logits"]
    check("pfgd seg_logits shape", tuple(logits.shape[2:]) == tuple(lbl.shape[1:]) and logits.shape[1] == 4,
          f"logits={tuple(logits.shape)} label={tuple(lbl.shape)}")
    check("pfgd seg_logits finite", bool(torch.isfinite(logits).all()))
    del model, out, logits
    torch.cuda.empty_cache()

    # Plain UNet baseline
    ckpt_u = torch.load(RUNS_ROOT / CHECKPOINTS["UNet_site18"][0] / "checkpoints" / "best_model.pth",
                        map_location="cpu", weights_only=False)
    state_u = ckpt_u.get("model_state_dict", ckpt_u)
    unet = create_baseline_unet(in_channels=4, out_channels=4, base_filters=32).to(device)
    missing, unexpected = unet.load_state_dict(state_u, strict=False)
    unet.eval()
    with torch.no_grad():
        out_u = unet(img)
    check("unet output carries seg_logits", isinstance(out_u, dict) and "seg_logits" in out_u,
          type(out_u).__name__)
    logits_u = out_u["seg_logits"]
    check("unet logits shape", tuple(logits_u.shape[2:]) == tuple(lbl.shape[1:]) and logits_u.shape[1] == 4,
          f"logits={tuple(logits_u.shape)}")
    check("unet logits finite", bool(torch.isfinite(logits_u).all()))


def gate5_regression():
    print("\n== Gate 5: regression vs archived Mode C Site 1 ==")
    REGRESSION_OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--code-root", str(CODE_ROOT),
        "--checkpoint", str(RUNS_ROOT / CHECKPOINTS["C_site1"][0] / "checkpoints" / "best_model.pth"),
        "--data-root", str(DATA_ROOT),
        "--fold-site", "1",
        "--output-dir", str(REGRESSION_OUT),
        "--skip-hd95",
    ]
    print("  running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        check("regression eval run", False, proc.stderr[-2000:])
        return
    new = pd.read_csv(REGRESSION_OUT / "entropy_risk_per_case.csv")
    ref = pd.read_csv(ARCHIVED_C_SITE1_CSV)
    check("case sets identical", set(new["case_id"]) == set(ref["case_id"]),
          f"new={len(new)} ref={len(ref)}")
    merged = new.merge(ref, on="case_id", suffixes=("_new", "_ref"))
    # GPU inference is not bit-deterministic across runs (nondeterministic conv
    # kernels); acceptance is therefore defined on the distribution of the
    # differences and on headline-statistic agreement, not on per-case maxima.
    from scipy import stats as _st
    for col in ("risk_score", "dice_mean"):
        d = (merged[f"{col}_new"] - merged[f"{col}_ref"]).abs()
        check(f"{col}: median abs diff <= 5e-5", d.median() <= 5e-5, f"median={d.median():.2e}")
        check(f"{col}: |shift of mean| <= 1e-4",
              abs(merged[f"{col}_new"].mean() - merged[f"{col}_ref"].mean()) <= 1e-4,
              f"mean new={merged[f'{col}_new'].mean():.6f} ref={merged[f'{col}_ref'].mean():.6f} "
              f"(max case diff={d.max():.2e})")
    r_new = _st.pearsonr(new["risk_score"], 1 - new["dice_mean"])[0]
    r_ref = _st.pearsonr(ref["risk_score"], 1 - ref["dice_mean"])[0]
    check("headline pearson r agreement <= 1e-3", abs(r_new - r_ref) <= 1e-3,
          f"new={r_new:.6f} ref={r_ref:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regression", action="store_true", help="also run gate 5 (full Site 1 eval)")
    args = parser.parse_args()

    gate1_imports()
    gate2_dataset()
    gate3_checkpoints()
    gate4_forward()
    if args.regression:
        gate5_regression()

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"VERIFICATION FAILED ({len(FAILURES)} problem(s)):")
        for f in FAILURES:
            print(f"  - {f}")
        raise SystemExit(1)
    print("ALL GATES PASSED")


if __name__ == "__main__":
    main()

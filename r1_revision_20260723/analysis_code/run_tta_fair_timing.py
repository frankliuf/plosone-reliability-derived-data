#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fix 4b (expert review R2-4): controlled end-to-end timing of single-pass vs
8-pass flip-TTA inference, on identical hardware, loader, and warmup.

Protocol: model loaded once; W warmup cases (untimed); then N timed cases.
Per case, wall time is measured for (a) single forward + entropy + risk and
(b) 8 flip-variant forwards + averaging + entropy + risk, using the same
pre-loaded batch (data loading excluded identically from both, and also
reported separately).

Output: statistical_outputs_extended/T10c_fair_timing.csv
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

FLIPS = list(itertools.product([False, True], repeat=3))


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = (Path(args.checkpoint_path) if args.checkpoint_path
                  else RUNS_ROOT / args.run_name / "checkpoints" / "best_model.pth")
    model = load_model_strict(args.model_type, checkpoint, device)
    full_ds = eer.FeTSDataset(str(DATA_ROOT))
    idx = [i for i, c in enumerate(full_ds.cases)
           if full_ds.site_map.get(c.replace(".nii.gz", "")) == args.fold_site]
    loader = DataLoader(eer.FilteredDataset(full_ds, idx[: args.warmup + args.n]),
                        batch_size=1, shuffle=False, num_workers=2)
    rows = []
    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        case_id = eer.scalar_from_batch(batch.get("case_id", [f"case_{i}"]))
        if i < args.warmup:
            _ = model(images, perturb_mode="none")
            continue
        # (a) single-pass: forward + entropy + risk
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(images, perturb_mode="none")
        logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = eer.normalized_entropy(logits)
        pred = logits.argmax(dim=1, keepdim=True)
        _ = eer.case_risk_score(entropy.squeeze().cpu().numpy(), pred.squeeze().cpu().numpy(),
                                0.20, 2)
        torch.cuda.synchronize()
        t_single = time.perf_counter() - t0
        # (b) TTA: 8 flips + average + entropy + risk
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mean_prob = None
        for f0, f1, f2 in FLIPS:
            axes = [a + 2 for a, fl in enumerate((f0, f1, f2)) if fl]
            x = torch.flip(images, axes) if axes else images
            out = model(x, perturb_mode="none")
            logits = out["seg_logits"] if isinstance(out, dict) else out
            prob = F.softmax(logits, dim=1)
            if axes:
                prob = torch.flip(prob, axes)
            mean_prob = prob if mean_prob is None else mean_prob + prob
        mean_prob = mean_prob / len(FLIPS)
        probs = mean_prob.squeeze(0).clamp_min(eer.EPS)
        entropy_t = -(probs * probs.log()).sum(dim=0) / torch.log(torch.tensor(4.0))
        pred_t = probs.argmax(dim=0).cpu().numpy()
        _ = eer.case_risk_score(entropy_t.cpu().numpy(), pred_t, 0.20, 2)
        torch.cuda.synchronize()
        t_tta = time.perf_counter() - t0
        rows.append({"case_id": str(case_id), "t_single_s": t_single, "t_tta_s": t_tta,
                     "ratio": t_tta / max(t_single, 1e-9)})
        if (len(rows)) % 10 == 0:
            print(f"  {len(rows)}/{args.n}")

    import pandas as pd
    df = pd.DataFrame(rows)
    out_path = REPO_ROOT / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "statistical_outputs_extended" / f"T10c_fair_timing_site{args.fold_site}.csv"
    df.to_csv(out_path, index=False)
    print(df[["t_single_s", "t_tta_s", "ratio"]].describe().to_string())
    print(f"[OK] -> {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="unet", choices=["pfgd", "unet"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--checkpoint-path", type=str, default=None)
    p.add_argument("--fold-site", type=int, required=True)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--n", type=int, default=50)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

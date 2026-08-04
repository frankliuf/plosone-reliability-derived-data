#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
B10: render Figure 4 qualitative panels with the R1 UNet (replaces the
archived variant panels). Case roles (predefined rules):
  - success_warning : highest risk with a large error region
  - catastrophic_miss: FeTS2022_01628 (empty prediction, sentinel case)
  - false_alarm     : top-5% risk but Dice > 0.95
  - median_case     : risk closest to the site median
Reuses the archived strip renderer for visual consistency.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = REPO_ROOT / "05_analysis_and_model_code" / "shared_code_snapshot" / "code_shared_dependency_snapshot"
EVAL_DIR = REPO_ROOT / "05_analysis_and_model_code" / "paper_specific_code" / "code_eswa_reliable_dss" / "scripts"
DATA_ROOT = Path(r"D:\liuf\data\processed")

sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(EVAL_DIR))
import os  # noqa: E402
os.environ.setdefault("ESWA_CODE_ROOT", str(CODE_ROOT))

import eval_entropy_risk as eer  # noqa: E402
from export_qualitative_panels import export_panel, load_case  # noqa: E402
from run_revision_eval import load_model_strict  # noqa: E402

ROLES = ("success_warning", "catastrophic_miss", "false_alarm", "median_case")


def select_cases(site: int) -> dict[str, str]:
    df = pd.read_csv(REPO_ROOT / "02_editorial_decisions_and_revision" /
                     "plos_rejection_revision_20260721" / "experiment_outputs" /
                     "unified" / f"unified_per_case_site{site}.csv")
    scorable = df.dropna(subset=["risk_score"])
    success = scorable.sort_values(["risk_score", "fn_voxels"], ascending=False).iloc[0]
    false_alarm = scorable[(scorable["dice_mean"] > 0.95)].sort_values(
        "risk_score", ascending=False).iloc[0]
    median = scorable.iloc[(scorable["risk_score"] - scorable["risk_score"].median()).abs().argsort()[:1]].iloc[0]
    return {"success_warning": success["case_id"],
            "catastrophic_miss": "FeTS2022_01628.nii.gz" if site == 18 else "",
            "false_alarm": false_alarm["case_id"],
            "median_case": median["case_id"]}


@torch.no_grad()
def render(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = select_cases(args.fold_site)
    ckpt = Path(args.checkpoint_path)
    model = load_model_strict(args.model_type, ckpt, device)
    out_dir = Path(args.output_dir)
    print(f"Figure 4 roles for site {args.fold_site}: {cases}")

    for role in ROLES:
        case_id = cases.get(role, "")
        if not case_id:
            continue
        image, label = load_case(DATA_ROOT, case_id)
        tensor = torch.from_numpy(image).unsqueeze(0).to(device)
        out = model(tensor, perturb_mode="none")
        logits = out["seg_logits"] if isinstance(out, dict) else out
        entropy = eer.normalized_entropy(logits)
        pred = logits.argmax(dim=1, keepdim=True)
        if entropy.shape[2:] != label.shape:
            entropy = F.interpolate(entropy, size=label.shape, mode="trilinear", align_corners=False)
            pred = F.interpolate(pred.float(), size=label.shape, mode="nearest").long()
        out_path = export_panel(
            image=image, label=label,
            pred=pred.squeeze().cpu().numpy().astype(np.int16),
            entropy=entropy.squeeze().cpu().numpy().astype(np.float32),
            case_id=f"{role}__{case_id}", site=args.fold_site,
            output_dir=out_dir, image_channel=args.image_channel, slice_axis=args.slice_axis)
        print(f"[OK] {role}: {case_id} -> {out_path.name}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="unet", choices=["unet", "pfgd"])
    p.add_argument("--checkpoint-path", required=True)
    p.add_argument("--fold-site", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--image-channel", type=int, default=3)
    p.add_argument("--slice-axis", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    render(parse_args())

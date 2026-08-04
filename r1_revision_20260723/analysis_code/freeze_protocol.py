#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
P2a: freeze per-fold source-derived risk thresholds with full provenance.

For each fold (1, 18, 20, and later 4): Q33/Q66 are computed from the
fold's source-validation cases (Sites 16+21) risk_k1 values only.
Legacy threshold files (top_fraction=0.05, 128-case) are archived under
archive/legacy_top_fraction_005/ and excluded from the public package.
Also appends the SHA-256 of PROTOCOL_FREEZE.md to itself.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
REV = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721"
R1 = Path(r"D:\paper4\experiments\revision_r1")
LEGACY = REV / "archive" / "legacy_top_fraction_005"

FOLDS = (1, 18, 20)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fold_thresholds(fold: int) -> dict:
    src = []
    for vs in (16, 21):
        p = REV / "experiment_outputs" / f"sweep_r1_fold{fold}_valsite{vs}" / "topk_sweep_per_case.csv"
        if not p.exists():
            raise SystemExit(f"missing source-validation sweep for fold {fold} site {vs}: {p}")
        src.append(pd.read_csv(p))
    df = pd.concat(src)
    fets_map = json.loads(Path(r"D:\liuf\data\processed\fets2022\site_map.json").read_text(encoding="utf-8"))
    sites_seen = {int(fets_map[c.replace(".nii.gz", "")]) for c in df["case_id"]}
    assert sites_seen <= {16, 21}, f"threshold source must be Sites 16/21 only, got {sites_seen}"
    case_list_sha = sha256_bytes("|".join(sorted(df["case_id"])).encode())
    ckpt = R1 / f"r1_unet_site{fold}_srcsel" / "checkpoints" / "best_model.pth"
    ckpt_sha = sha256_bytes(ckpt.read_bytes()) if ckpt.exists() else None
    q33, q66 = np.quantile(df["risk_k1"].to_numpy(dtype=float), [1 / 3, 2 / 3])
    return {
        "fold_site": fold,
        "risk_definition": "risk_k1 = mean normalized entropy in predicted tumor neighborhood (dilation=2)",
        "threshold_source": "source-validation Sites 16 and 21 only",
        "source_case_count": int(len(df)),
        "source_case_list_sha256": case_list_sha,
        "checkpoint_sha256": ckpt_sha,
        "q33": float(q33),
        "q66": float(q66),
        "sentinel_tau": 0,
        "review_budget_fraction": 0.20,
        "generator": "analysis/freeze_protocol.py v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main() -> None:
    out_dir = REV / "experiment_outputs" / "thresholds_frozen"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fold in FOLDS:
        payload = fold_thresholds(fold)
        (out_dir / f"risk_thresholds_fold{fold}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8")
        print(f"fold {fold}: q33={payload['q33']:.4f} q66={payload['q66']:.4f} "
              f"n={payload['source_case_count']}")

    # archive legacy threshold files (kept locally, excluded from package)
    LEGACY.mkdir(parents=True, exist_ok=True)
    moved = 0
    for p in REV.glob("experiment_outputs/R1_UNet_site*_eval/risk_thresholds.json"):
        tgt = LEGACY / p.parent.name
        tgt.mkdir(exist_ok=True)
        shutil.move(str(p), tgt / "risk_thresholds.json")
        moved += 1
    print(f"archived {moved} legacy threshold files -> {LEGACY}")

    # self-hash the protocol document
    doc = REV / "PROTOCOL_FREEZE.md"
    text = doc.read_text(encoding="utf-8")
    digest = sha256_bytes(text.encode())
    with open(doc, "a", encoding="utf-8") as f:
        f.write(f"\n```text\n{digest}\n```\n")
    print(f"PROTOCOL_FREEZE.md sha256 = {digest}")


if __name__ == "__main__":
    main()

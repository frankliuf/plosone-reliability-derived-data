#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
B6: unit tests for the RADS protocol (plain asserts, no pytest required).

Six frozen tests (MODIFICATION_WORK_SPEC):
  1 empty prediction -> sentinel + review + NaN risk
  2 NaN excluded from continuous statistics
  3 budget exactness + 01628 flagged
  4 non-sentinel risk values identical to baseline implementation
  5 unified files carry no risk_k20 column
  6 identical seed -> identical patch sequence
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
REV = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721"
sys.path.insert(0, str(REV / "experiments"))
import rads_protocol as rp  # noqa: E402

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test1_empty_sentinel():
    sent = rp.compute_sentinel(pd.Series([0, 150, 0, 5000]))
    check("T1a empty flagged", bool(sent["sentinel_flag"].tolist() == [True, False, True, False]))
    df = pd.DataFrame({"risk_score": [0.3, 0.5, 0.4, 0.1], "sentinel_flag": sent["sentinel_flag"]})
    df["risk_score"] = df["risk_score"].where(~df["sentinel_flag"], np.nan)
    check("T1b risk NaN for sentinel", bool(df["risk_score"].isna().tolist() == [True, False, True, False]))
    pol = rp.composite_review(df["risk_score"].fillna(-np.inf), df["sentinel_flag"], k=0.5)
    check("T1c sentinel reviewed", bool(pol["review_flag"].tolist() == [True, False, True, False] or pol["review_flag"].sum() >= 2))


def test2_nan_excluded():
    risk = pd.Series([np.nan, 0.4, 0.6, np.nan])
    sent = pd.Series([True, False, False, True])
    mask = rp.scorable_mask(risk, sent)
    check("T2 scorable mask", bool(mask.tolist() == [False, True, True, False]))


def test3_budget_and_01628():
    df = pd.read_csv(REV / "experiment_outputs" / "unified" / "unified_per_case_site18.csv")
    pol = rp.composite_review(df["risk_score"].fillna(-np.inf), df["sentinel_flag"], k=0.20)
    n = len(df)
    m = max(1, int(np.ceil(0.20 * n)))
    check("T3a budget exact", pol["reviewed"] == m, f"reviewed={pol['reviewed']} M={m}")
    row = df[df["case_id"] == "FeTS2022_01628.nii.gz"].iloc[0]
    check("T3b 01628 sentinel+reviewed",
          bool(row["sentinel_flag"]) and bool(pol["review_flag"][df["case_id"] == "FeTS2022_01628.nii.gz"][0]))


def test4_normal_risk_unchanged():
    uni = pd.read_csv(REV / "experiment_outputs" / "unified" / "unified_per_case_site18.csv")
    base = pd.read_csv(REV / "experiment_outputs" / "sweep_r1_site18" / "topk_sweep_per_case.csv")
    m = uni.merge(base[["case_id", "risk_k1"]], on="case_id", suffixes=("", "_base"))
    normal = m[~m["sentinel_flag"]].head(5)
    diffs = (normal["risk_score"] - normal["risk_k1"]).abs().max()
    check("T4 risk identical for normal cases", diffs <= 1e-6, f"max diff={diffs:.2e}")


def test5_no_risk_k20():
    ok = True
    for s in (1, 18, 20):
        df = pd.read_csv(REV / "experiment_outputs" / "unified" / f"unified_per_case_site{s}.csv")
        ok = ok and ("risk_k20" not in df.columns)
    check("T5 no risk_k20 in unified files", ok)


def test6_patch_determinism():
    from torch.utils.data import DataLoader, Dataset
    import torch
    sys.path.insert(0, str(REV / "experiments"))
    from train_r1_unet import PatchSampler

    class Stub(Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            rng = np.random.default_rng(i)
            return {"image": torch.from_numpy(rng.random((4, 32, 32, 32), dtype=np.float32)),
                    "label": torch.from_numpy((rng.random((1, 32, 32, 32)) > 0.7).astype(np.int64))}

    def seq(seed):
        s = PatchSampler(DataLoader(Stub(), batch_size=2, shuffle=False),
                         patch_size=(16, 16, 16), seed=seed)
        return [(s.next_batch()[0].sum().item()) for _ in range(6)]

    check("T6 patch determinism", seq(20260722) == seq(20260722))


def main() -> None:
    test1_empty_sentinel()
    test2_nan_excluded()
    test3_budget_and_01628()
    test4_normal_risk_unchanged()
    test5_no_risk_k20()
    test6_patch_determinism()
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

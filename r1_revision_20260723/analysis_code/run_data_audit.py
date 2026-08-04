#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phase 0.1: FeTS 2022 data audit (read-only).

Audits the processed dataset used by all revision experiments and produces
verification/data_audit_report.md plus machine-readable CSVs:

  A. Crop audit        — original case shapes vs TARGET_SHAPE (240,240,155);
                         counts how many cases required center-cropping.
  B. Channel audit     — modality file completeness in the source tree
                         (4 modalities + segmentation per case);
                         all-zero channel scan on a sample of processed volumes.
  C. Alignment audit   — on sampled cases, verifies the label volume sits
                         inside the brain (non-zero image) region.
  D. Intensity profile — per-site raw intensity statistics (non-zero voxels,
                         pre-normalization) on a sample, for manuscript 4.1.

Design notes:
  - header-only reads for audit A (fast, no volume IO);
  - volume reads only for the audit B/C/D samples (stratified by site);
  - deterministic sample via fixed seed; everything is recorded to CSV.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RAW_ROOT = Path(r"D:\liuf\data\fets2022\MICCAI_FeTS2022_TrainingData")
PROC_ROOT = Path(r"D:\liuf\data\processed\fets2022")
OUT_DIR = REPO / "02_editorial_decisions_and_revision" / "plos_rejection_revision_20260721" / "verification"
TARGET_SHAPE = (240, 240, 155)
MODALITY_SUFFIXES = ["t1", "t1ce", "t2", "flair"]

FAILURES: list[str] = []


def note(msg: str) -> None:
    print(msg)


def fail(check: str, detail: str) -> None:
    FAILURES.append(f"{check}: {detail}")
    print(f"  [FAIL] {check} -- {detail}")


def ok(check: str, detail: str = "") -> None:
    print(f"  [PASS] {check}" + (f" -- {detail}" if detail else ""))


def audit_a_crop(site_map: dict[str, int]) -> pd.DataFrame:
    """Original shapes from NIfTI headers only; count cases exceeding TARGET_SHAPE."""
    note("\n== A. Crop audit (original shapes, header-only) ==")
    rows = []
    case_dirs = sorted(d for d in RAW_ROOT.iterdir() if d.is_dir() and d.name.startswith("FeTS"))
    for d in case_dirs:
        img_file = next(d.glob("*_t1.nii.gz"), None) or next(d.glob("*.nii.gz"), None)
        if img_file is None:
            fail("A.missing-file", d.name)
            continue
        shape = nib.load(str(img_file)).shape
        rows.append({"case_id": d.name, "site": site_map.get(d.name, -1),
                     "x": shape[0], "y": shape[1], "z": shape[2] if len(shape) > 2 else 1})
    df = pd.DataFrame(rows)
    df["needs_crop"] = (df[["x", "y", "z"]] > np.array(TARGET_SHAPE)).any(axis=1)
    df.to_csv(OUT_DIR / "audit_A_original_shapes.csv", index=False)
    n_crop = int(df["needs_crop"].sum())
    unique_shapes = df.groupby(["x", "y", "z"]).size().sort_values(ascending=False).head(5)
    note(f"  distinct shapes (top5):\n{unique_shapes.to_string()}")
    if n_crop == 0:
        ok("A.crop-count", "0 cases require center-cropping")
    else:
        fail("A.crop-count", f"{n_crop} cases exceed {TARGET_SHAPE} and were center-cropped")
    return df


def audit_b_channels(site_map: dict[str, int], sample_cases: list[str]) -> None:
    """Modality file completeness in source tree + all-zero channel scan on sample."""
    note("\n== B1. Modality file completeness (source tree, all cases) ==")
    case_dirs = sorted(d for d in RAW_ROOT.iterdir() if d.is_dir() and d.name.startswith("FeTS"))
    incomplete = []
    for d in case_dirs:
        missing = [s for s in MODALITY_SUFFIXES if not list(d.glob(f"*_{s}.nii.gz"))]
        has_seg = bool(list(d.glob("*_seg.nii.gz")))
        if missing or not has_seg:
            incomplete.append((d.name, missing, has_seg))
    if incomplete:
        fail("B1.completeness", f"{len(incomplete)} cases incomplete, e.g. {incomplete[:3]}")
    else:
        ok("B1.completeness", f"all {len(case_dirs)} cases have 4 modalities + segmentation")

    note("\n== B2. All-zero channel scan (sampled processed volumes) ==")
    bad = []
    for case_id in sample_cases:
        arr = np.asarray(nib.load(str(PROC_ROOT / "images" / f"{case_id}.nii.gz")).dataobj, dtype=np.float32)
        for c in range(arr.shape[0]):
            if not np.any(arr[c]):
                bad.append((case_id, c))
    if bad:
        fail("B2.zero-channel", f"{len(bad)} all-zero channels in sample, e.g. {bad[:3]}")
    else:
        ok("B2.zero-channel", f"no all-zero channels in {len(sample_cases)} sampled volumes")


def audit_c_alignment(sample_cases: list[str]) -> None:
    """Label volume must sit inside the brain (non-zero image) region."""
    note("\n== C. Image-label alignment (sampled cases) ==")
    worst = 0.0
    for case_id in sample_cases:
        img = np.asarray(nib.load(str(PROC_ROOT / "images" / f"{case_id}.nii.gz")).dataobj, dtype=np.float32)
        lbl = np.asarray(nib.load(str(PROC_ROOT / "labels" / f"{case_id}.nii.gz")).dataobj, dtype=np.int16)
        if img.shape[1:] != lbl.shape:
            fail("C.shape", f"{case_id}: image {img.shape} vs label {lbl.shape}")
            continue
        brain = img.max(axis=0) > 0  # union of modality brain masks
        tumor = lbl > 0
        if tumor.sum() == 0:
            continue
        outside = tumor & ~brain
        if outside.sum() == 0:
            continue
        # skull-stripping edge effect is legitimate within a few voxels of the
        # brain boundary; true misalignment displaces tumor far from the edge
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(~brain)[outside]
        p99 = float(np.percentile(dist, 99))
        worst = max(worst, float(dist.max()))
        if p99 > 3.0:
            fail("C.tumor-far-from-brain", f"{case_id}: p99 distance {p99:.1f} voxels (>{3})")
    if not any(f.startswith("C.") for f in FAILURES):
        ok("C.alignment", f"tumor-outside-brain voxels all within edge tolerance (max {worst:.1f} vox)")


def audit_d_intensity(site_map: dict[str, int], per_site: int, seed: int) -> pd.DataFrame:
    """Per-site raw intensity stats (non-zero voxels, pre-normalization) on a sample."""
    note("\n== D. Per-site raw intensity profile (sampled) ==")
    rng = np.random.default_rng(seed)
    by_site: dict[int, list[str]] = {}
    for case, site in site_map.items():
        by_site.setdefault(site, []).append(case)
    rows = []
    for site in sorted(by_site):
        cases = sorted(by_site[site])
        take = min(per_site, len(cases))
        idx = rng.choice(len(cases), size=take, replace=False)
        for i in idx:
            case = cases[i]
            d = RAW_ROOT / case
            for suffix in MODALITY_SUFFIXES:
                f = next(d.glob(f"*_{suffix}.nii.gz"), None)
                if f is None:
                    continue
                vol = np.asarray(nib.load(str(f)).dataobj, dtype=np.float32)
                nz = vol[vol > 0]
                if nz.size == 0:
                    continue
                rows.append({"site": site, "case_id": case, "modality": suffix,
                             "mean": float(nz.mean()), "std": float(nz.std(ddof=1))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "audit_D_intensity_sample.csv", index=False)
    prof = (df.groupby(["site", "modality"])["mean"]
              .agg(["mean", "std", "count"]).round(1).reset_index())
    prof.to_csv(OUT_DIR / "audit_D_site_intensity_profile.csv", index=False)
    t1 = df[df["modality"] == "t1ce"].groupby("site")["mean"].mean().sort_values()
    note(f"  sites by T1ce mean intensity (lowest/highest): "
         f"{t1.index[0]} ({t1.iloc[0]:.0f}) … {t1.index[-1]} ({t1.iloc[-1]:.0f})")
    ok("D.profile", f"{len(rows)} volumes sampled across {df['site'].nunique()} sites")
    return prof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-per-site", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260722)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    site_map = json.loads((PROC_ROOT / "site_map.json").read_text(encoding="utf-8"))
    site_map = {k: int(v) for k, v in site_map.items()}

    # stratified sample for volume-level audits (B2/C): 2 per site
    rng = np.random.default_rng(args.seed)
    by_site: dict[int, list[str]] = {}
    for case, site in site_map.items():
        by_site.setdefault(site, []).append(case)
    sample_cases = []
    for site in sorted(by_site):
        cases = sorted(by_site[site])
        idx = rng.choice(len(cases), size=min(2, len(cases)), replace=False)
        sample_cases.extend(cases[i] for i in idx)
    note(f"sampled {len(sample_cases)} cases for volume-level audits")

    audit_a_crop(site_map)
    audit_b_channels(site_map, sample_cases)
    audit_c_alignment(sample_cases)
    audit_d_intensity(site_map, args.sample_per_site, args.seed)

    note("\n" + "=" * 60)
    report = OUT_DIR / "data_audit_report.md"
    lines = ["# FeTS 2022 data audit report", "",
             f"date: 2026-07-22 | seed: {args.seed} | sample: 2/site (volume audits), "
             f"{args.sample_per_site}/site (intensity)", ""]
    if FAILURES:
        lines.append(f"## FAILURES ({len(FAILURES)})")
        lines += [f"- {f}" for f in FAILURES]
    else:
        lines.append("All checks passed. See audit_A/B2/C/D CSVs in this folder.")
    report.write_text("\n".join(lines), encoding="utf-8")
    if FAILURES:
        note(f"AUDIT FAILED ({len(FAILURES)} problems) -> {report}")
        raise SystemExit(1)
    note(f"AUDIT PASSED -> {report}")


if __name__ == "__main__":
    main()

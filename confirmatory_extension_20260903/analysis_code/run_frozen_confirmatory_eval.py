#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import beta, fisher_exact, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
REV_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = REPO_ROOT / "05_analysis_and_model_code" / "shared_code_snapshot" / "code_shared_dependency_snapshot"
EVAL_DIR = REPO_ROOT / "05_analysis_and_model_code" / "paper_specific_code" / "code_eswa_reliable_dss" / "scripts"
DATA_ROOT = Path(r"D:\liuf\data\processed")
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os  # noqa: E402

os.environ.setdefault("ESWA_CODE_ROOT", str(CODE_ROOT))
import eval_entropy_risk as eer  # noqa: E402
from run_revision_eval import load_model_strict, nested_region_dice  # noqa: E402

SOURCE_VALIDATION_SITES = (16, 21)
NEIGHBORHOOD_ITERS = 2
REVIEW_FRACTION = 0.20
BOOTSTRAPS = 2000
SEED = 20260901


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_ci(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    lo = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, total - successes + 1))
    hi = 1.0 if successes == total else float(beta.ppf(0.975, successes + 1, total - successes))
    return lo, hi


def bootstrap_corr(x: np.ndarray, y: np.ndarray, fn) -> tuple[float, float]:
    rng = np.random.default_rng(SEED + len(x))
    values = []
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, len(x), len(x))
        value = fn(x[idx], y[idx]).statistic
        if np.isfinite(value):
            values.append(float(value))
    return tuple(np.quantile(values, [0.025, 0.975]))


@torch.no_grad()
def infer_site(model, full_ds, site: int, device: torch.device, num_workers: int,
               include_labels: bool) -> list[dict]:
    indices = [
        i for i, case in enumerate(full_ds.cases)
        if full_ds.site_map.get(case.replace(".nii.gz", "")) == site
    ]
    loader = DataLoader(
        eer.FilteredDataset(full_ds, indices), batch_size=1, shuffle=False,
        num_workers=num_workers,
    )
    rows: list[dict] = []
    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        output = model(images, perturb_mode="none")
        logits = output["seg_logits"] if isinstance(output, dict) else output
        if logits.shape[2:] != labels.shape[2:]:
            logits = F.interpolate(logits, size=labels.shape[2:], mode="trilinear", align_corners=False)
        entropy = eer.normalized_entropy(logits).squeeze().cpu().numpy()
        pred = logits.argmax(dim=1).squeeze().cpu().numpy()
        target = labels.squeeze().cpu().numpy()
        tumor = pred > 0
        sentinel = not bool(tumor.any())
        neighborhood = eer.tumor_neighborhood(pred, NEIGHBORHOOD_ITERS)
        risk = float(entropy[neighborhood].mean()) if neighborhood.any() else float("nan")
        case_id = str(eer.scalar_from_batch(batch.get("case_id", [f"case_{i}"])))
        row = {
            "case_id": case_id,
            "site": site,
            "risk_score": risk,
            "sentinel_flag": sentinel,
            "pred_tumor_volume": int(tumor.sum()),
        }
        if include_labels:
            metrics = eer.segmentation_metrics(pred, target, 4, compute_hd95=False)
            nested = nested_region_dice(pred, target)
            row.update(metrics)
            row.update(nested)
            row["gt_tumor_volume"] = int((target > 0).sum())
            row["fn_voxels"] = int(np.logical_and(target > 0, pred == 0).sum())
            row["dice_error"] = 1.0 - float(metrics["dice_mean"])
            row["nested_error"] = 1.0 - float(nested["dice_nested_mean"])
        rows.append(row)
        if (i + 1) % 32 == 0:
            print(f"site {site}: {i + 1}/{len(loader)}", flush=True)
    return rows


def endpoint_stats(frame: pd.DataFrame, endpoint: np.ndarray) -> dict:
    flag = frame["review_flag"].to_numpy(bool)
    endpoint = np.asarray(endpoint, dtype=bool)
    tp = int(np.sum(flag & endpoint))
    fp = int(np.sum(flag & ~endpoint))
    fn = int(np.sum(~flag & endpoint))
    tn = int(np.sum(~flag & ~endpoint))
    values = {}
    for key, num, den in (
        ("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp),
        ("ppv", tp, tp + fp), ("npv", tn, tn + fn),
    ):
        lo, hi = exact_ci(num, den)
        values[key] = float(num / den) if den else float("nan")
        values[f"{key}_ci"] = [lo, hi]
    values.update({"tp": tp, "fp": fp, "fn": fn, "tn": tn, "failures": int(endpoint.sum())})
    return values


def summarize(rows: list[dict], source_risks: np.ndarray) -> tuple[pd.DataFrame, dict]:
    frame = pd.DataFrame(rows)
    q33, q66 = np.quantile(source_risks, [1 / 3, 2 / 3])
    frame["risk_group"] = "sentinel"
    scorable = ~frame["sentinel_flag"] & frame["risk_score"].notna()
    frame.loc[scorable & (frame["risk_score"] <= q33), "risk_group"] = "low"
    frame.loc[scorable & (frame["risk_score"] > q33) & (frame["risk_score"] <= q66), "risk_group"] = "medium"
    frame.loc[scorable & (frame["risk_score"] > q66), "risk_group"] = "high"

    budget = int(math.ceil(REVIEW_FRACTION * len(frame)))
    sentinel_idx = list(frame.index[frame["sentinel_flag"]])
    remaining = max(0, budget - len(sentinel_idx))
    ranked_idx = list(frame.loc[scorable].sort_values("risk_score", ascending=False).index[:remaining])
    flagged_idx = set(sentinel_idx + ranked_idx)
    frame["review_flag"] = [idx in flagged_idx for idx in frame.index]
    frame["risk_rank"] = np.nan
    ranked_all = frame.loc[scorable].sort_values("risk_score", ascending=False).index
    frame.loc[ranked_all, "risk_rank"] = np.arange(1, len(ranked_all) + 1)

    threshold20 = float(frame["dice_mean"].quantile(0.20))
    relative_failure = frame["dice_mean"].to_numpy() <= threshold20
    primary = endpoint_stats(frame, relative_failure)
    table = [[primary["tp"], primary["fp"]], [primary["fn"], primary["tn"]]]
    primary["fisher_p"] = float(fisher_exact(table).pvalue)

    scored = frame.loc[scorable]
    x = scored["risk_score"].to_numpy(float)
    y = scored["dice_error"].to_numpy(float)
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    auc = float(roc_auc_score(relative_failure[scorable.to_numpy()], x))
    p_ci = bootstrap_corr(x, y, pearsonr)
    s_ci = bootstrap_corr(x, y, spearmanr)

    endpoints = {
        "lowest_quintile_class_index_dice": primary,
        "nested_dice_below_0.60": endpoint_stats(frame, frame["dice_nested_mean"].to_numpy() < 0.60),
        "tc_dice_below_0.60": endpoint_stats(frame, frame["dice_TC"].to_numpy() < 0.60),
        "et_dice_below_0.60": endpoint_stats(frame, frame["dice_ET"].to_numpy() < 0.60),
        "fn_volume_at_least_5ml": endpoint_stats(frame, frame["fn_voxels"].to_numpy() >= 5000),
    }
    summary = {
        "n": int(len(frame)),
        "n_scorable": int(scorable.sum()),
        "n_sentinel": int(frame["sentinel_flag"].sum()),
        "review_budget": budget,
        "q33": float(q33),
        "q66": float(q66),
        "nested_dice_mean": float(frame["dice_nested_mean"].mean()),
        "nested_dice_sd": float(frame["dice_nested_mean"].std(ddof=1)),
        "class_index_dice_mean": float(frame["dice_mean"].mean()),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "pearson_ci": list(p_ci),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "spearman_ci": list(s_ci),
        "auc_lowest_quintile": auc,
        "endpoints": endpoints,
    }
    return frame, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-site", type=int, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_strict("unet", args.checkpoint_path, device)
    full_ds = eer.FeTSDataset(str(DATA_ROOT))

    source_rows = []
    for site in SOURCE_VALIDATION_SITES:
        source_rows.extend(infer_site(model, full_ds, site, device, args.num_workers, False))
    source_risks = np.asarray([row["risk_score"] for row in source_rows], dtype=float)
    if len(source_risks) != 65 or not np.isfinite(source_risks).all():
        raise RuntimeError(f"Expected 65 finite source-validation risks, got {len(source_risks)}")

    target_rows = infer_site(model, full_ds, args.fold_site, device, args.num_workers, True)
    frame, summary = summarize(target_rows, source_risks)
    frame.to_csv(args.output_dir / "frozen_per_case.csv", index=False)
    payload = {
        "protocol": {
            "target_site": args.fold_site,
            "source_validation_sites": list(SOURCE_VALIDATION_SITES),
            "source_case_count": len(source_risks),
            "risk_definition": "risk_k1 mean normalized softmax entropy in predicted WT neighborhood, dilation=2",
            "sentinel": "predicted WT volume == 0",
            "review_fraction": REVIEW_FRACTION,
            "checkpoint": str(args.checkpoint_path),
            "checkpoint_sha256": sha256(args.checkpoint_path),
            "driver_sha256": sha256(Path(__file__)),
            "torch_version": torch.__version__,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "summary": summary,
    }
    (args.output_dir / "frozen_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()

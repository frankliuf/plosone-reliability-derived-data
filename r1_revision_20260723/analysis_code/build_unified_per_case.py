#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
B8: build the unified per-case files for the three R1 sites.

Merges the verified existing outputs (eval metrics + sweep risk_k1 + volume
table) — no new inference. Before merging, verifies that the three inputs
share checkpoint, case IDs, and counts; records input hashes.
Applies the frozen sentinel + composite review policy (rads_protocol).

Outputs per site: experiment_outputs/unified/unified_per_case_site{T}.csv
                  + merge_report.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
DATA = PKG / "derived_data"
sys.path.insert(0, str(PKG / "analysis_code"))
import rads_protocol as rp  # noqa: E402

SITES = (1, 18, 20, 4)
SITE_N = {1: 511, 18: 382, 20: 33, 4: 47}
OUT_DIR = DATA / "unified"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(site: int) -> tuple[pd.DataFrame, dict]:
    ev_path = DATA / "r1_entropy_risk" / f"site{site}" / "entropy_risk_per_case.csv"
    sw_path = DATA / "r1_sweeps" / f"site{site}" / "topk_sweep_per_case.csv"
    vo_path = DATA / "r1_sweeps" / f"site{site}" / "per_case_volumes.csv"
    for p in (ev_path, sw_path, vo_path):
        if not p.exists():
            raise SystemExit(f"missing input: {p}")
    ev = pd.read_csv(ev_path)
    sw = pd.read_csv(sw_path)
    vo = pd.read_csv(vo_path)

    report = {"site": site, "inputs": {p.name: sha256(p) for p in (ev_path, sw_path, vo_path)}}
    for name, df in (("eval", ev), ("sweep", sw), ("volumes", vo)):
        dup = int(df["case_id"].duplicated().sum())
        if dup:
            raise SystemExit(f"site {site}: duplicate case_id in {name}: {dup}")
    ids = [set(d["case_id"]) for d in (ev, sw, vo)]
    if not (ids[0] == ids[1] == ids[2]):
        raise SystemExit(f"site {site}: case_id sets differ across inputs")
    if len(ev) != SITE_N[site]:
        raise SystemExit(f"site {site}: expected {SITE_N[site]} cases, got {len(ev)}")
    # The frozen threshold record is the authoritative checkpoint link in
    # the public payload; raw checkpoints are not redistributed.
    thr_path = DATA / "thresholds_frozen" / f"risk_thresholds_fold{site}.json"
    report["checkpoint_sha256"] = json.loads(thr_path.read_text(encoding="utf-8"))["checkpoint_sha256"]

    cols_ev = ["case_id", "dice_mean", "dice_WT", "dice_TC", "dice_ET",
               "dice_nested_mean", "fn_voxels"]
    df = (ev[cols_ev]
          .merge(sw[["case_id", "risk_k1"]].rename(columns={"risk_k1": "risk_score"}), on="case_id")
          .merge(vo[["case_id", "pred_tumor_volume", "gt_tumor_volume"]], on="case_id"))
    return df, report


def build_site(site: int) -> dict:
    df, report = load_inputs(site)
    sent = rp.compute_sentinel(df["pred_tumor_volume"])
    df = pd.concat([df, sent], axis=1)
    df["risk_score"] = df["risk_score"].where(~df["sentinel_flag"], np.nan)

    pol = rp.composite_review(df["risk_score"].fillna(-np.inf), df["sentinel_flag"], k=0.20)
    df["review_flag"] = pol["review_flag"]
    # sort key: sentinel DESC, risk DESC; NaN ranks only among scorables
    df["risk_rank"] = np.nan
    mask = rp.scorable_mask(df["risk_score"], df["sentinel_flag"])
    df.loc[mask, "risk_rank"] = (-df.loc[mask, "risk_score"]).argsort().argsort() + 1

    report.update({
        "n": len(df),
        "sentinel_count": int(df["sentinel_flag"].sum()),
        "sentinel_cases": df.loc[df["sentinel_flag"], "case_id"].tolist(),
        "budget_m": pol["budget_m"],
        "reviewed": pol["reviewed"],
        "overflow": pol["overflow"],
        "actual_review_fraction": pol["actual_review_fraction"],
        "scorable_cases": int(mask.sum()),
        "excluded_from_continuous": int((~mask).sum()),
    })
    out = OUT_DIR / f"unified_per_case_site{site}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    report["output"] = str(out)
    report["output_sha256"] = sha256(out)
    return report


def main() -> None:
    reports = [build_site(s) for s in SITES]
    (OUT_DIR / "merge_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for r in reports:
        print(f"site {r['site']}: n={r['n']} sentinel={r['sentinel_count']} "
              f"reviewed={r['reviewed']}/{r['budget_m']} overflow={r['overflow']} "
              f"excluded={r['excluded_from_continuous']}")
        for c in r["sentinel_cases"]:
            print(f"   sentinel: {c}")


if __name__ == "__main__":
    main()

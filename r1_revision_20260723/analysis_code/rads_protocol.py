#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RADS protocol core (frozen rules, single implementation shared by the
evaluation driver, the unified-file builder, and the unit tests).

Frozen rules (MODIFICATION_WORK_SPEC, expert-approved 2026-07-25):
  - TAU = 0: only fully-empty predictions trigger the sentinel.
  - Empty prediction: risk_score = NaN (never a fake score, never the
    whole-volume fallback), sentinel_flag = True.
  - Composite review policy, budget-comparable:
        M = ceil(k * N)
        take all S sentinels first
        if S < M: add the (M - S) highest-risk non-sentinel cases
        if S >= M: review all sentinels; report budget overflow and the
        actual review fraction
    Random-review baseline uses the ACTUAL review fraction.
  - Statistical populations:
        continuous stats (Pearson/Spearman/risk AUC) -> non-sentinel only,
        exclusion count reported;
        policy metrics (coverage/sensitivity/specificity/PPV/NPV) -> all cases.
  - Sort key: sentinel_flag DESC, risk_score DESC.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

TAU = 0  # frozen: only fully-empty predictions trigger the sentinel


def compute_sentinel(pred_tumor_volume: pd.Series, tau: int = TAU) -> pd.DataFrame:
    """Return prediction_empty (volume == 0) and sentinel_flag (volume <= tau)."""
    vol = pd.to_numeric(pred_tumor_volume, errors="coerce")
    prediction_empty = vol == 0
    sentinel_flag = vol <= tau
    return pd.DataFrame({"prediction_empty": prediction_empty,
                         "sentinel_flag": sentinel_flag})


def composite_review(risk_score: pd.Series, sentinel_flag: pd.Series,
                     k: float = 0.20) -> dict[str, Any]:
    """Frozen sentinel-first, budget-comparable review policy."""
    risk = pd.to_numeric(risk_score, errors="coerce").to_numpy(dtype=float)
    sent = sentinel_flag.astype(bool).to_numpy()
    n = len(risk)
    m = max(1, int(math.ceil(k * n)))
    s = int(sent.sum())

    review = np.zeros(n, dtype=bool)
    review[sent] = True
    overflow = s >= m
    if not overflow:
        candidates = np.flatnonzero(~sent & np.isfinite(risk))
        order = candidates[np.argsort(-risk[candidates], kind="mergesort")]
        review[order[: m - s]] = True
    actual_fraction = float(review.sum() / n) if n else math.nan
    return {
        "review_flag": review,
        "budget_m": m,
        "sentinel_count": s,
        "reviewed": int(review.sum()),
        "overflow": overflow,
        "actual_review_fraction": actual_fraction,
    }


def policy_metrics(review_flag, is_fail, actual_fraction: float) -> dict[str, float]:
    """Sensitivity/specificity/PPV/NPV of the review flag against failures,
    plus enrichment vs the actual random-review fraction."""
    review_flag = np.asarray(review_flag, dtype=bool)
    is_fail = np.asarray(is_fail, dtype=bool)
    tp = int((review_flag & is_fail).sum())
    fp = int((review_flag & ~is_fail).sum())
    fn = int((~review_flag & is_fail).sum())
    tn = int((~review_flag & ~is_fail).sum())
    sens = tp / (tp + fn) if tp + fn else math.nan
    spec = tn / (tn + fp) if tn + fp else math.nan
    ppv = tp / (tp + fp) if tp + fp else math.nan
    npv = tn / (tn + fn) if tn + fn else math.nan
    enrich = sens / actual_fraction if actual_fraction and sens == sens else math.nan
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "enrichment": enrich}


def scorable_mask(risk_score: pd.Series, sentinel_flag: pd.Series) -> np.ndarray:
    """Cases allowed into continuous statistics: non-sentinel with finite risk."""
    risk = pd.to_numeric(risk_score, errors="coerce").to_numpy(dtype=float)
    return (~sentinel_flag.astype(bool).to_numpy()) & np.isfinite(risk)

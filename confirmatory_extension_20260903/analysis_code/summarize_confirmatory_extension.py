#!/usr/bin/env python
"""Create an auditable cross-site summary after frozen extension evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "experiment_outputs" / "confirmatory_extension"
SITES = (13, 6, 5)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if pd.notna(value) else "NA"


def main() -> None:
    rows: list[dict] = []
    endpoint_rows: list[dict] = []
    for site in SITES:
        path = RESULT_ROOT / f"site{site}" / "frozen_summary.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen result for Site {site}: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = payload["summary"]
        row = {
            "site": site,
            "n": summary["n"],
            "n_scorable": summary["n_scorable"],
            "n_sentinel": summary["n_sentinel"],
            "review_budget": summary["review_budget"],
            "nested_dice_mean": summary["nested_dice_mean"],
            "nested_dice_sd": summary["nested_dice_sd"],
            "class_index_dice_mean": summary["class_index_dice_mean"],
            "pearson_r": summary["pearson_r"],
            "pearson_p": summary["pearson_p"],
            "pearson_ci_low": summary["pearson_ci"][0],
            "pearson_ci_high": summary["pearson_ci"][1],
            "spearman_rho": summary["spearman_rho"],
            "spearman_p": summary["spearman_p"],
            "spearman_ci_low": summary["spearman_ci"][0],
            "spearman_ci_high": summary["spearman_ci"][1],
            "auc_lowest_quintile": summary["auc_lowest_quintile"],
            "q33": summary["q33"],
            "q66": summary["q66"],
            "checkpoint_sha256": payload["protocol"]["checkpoint_sha256"],
        }
        rows.append(row)
        for endpoint, values in summary["endpoints"].items():
            endpoint_rows.append({"site": site, "endpoint": endpoint, **values})

    frame = pd.DataFrame(rows)
    endpoint_frame = pd.DataFrame(endpoint_rows)
    frame.to_csv(RESULT_ROOT / "confirmatory_site_summary.csv", index=False)
    endpoint_frame.to_csv(RESULT_ROOT / "confirmatory_endpoint_summary.csv", index=False)

    lines = [
        "# Frozen confirmatory extension summary",
        "",
        "Sites 13, 6, and 5 were selected before outcomes by the frozen eligible-site rule.",
        "This report is generated directly from `frozen_summary.json` for each site.",
        "",
        "## Site-level results",
        "",
        "| Site | n | Sentinel | Nested Dice (mean ± SD) | Pearson r (95% CI) | Spearman rho | AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['site']} | {row['n']} | {row['n_sentinel']} | "
            f"{fmt(row['nested_dice_mean'])} ± {fmt(row['nested_dice_sd'])} | "
            f"{fmt(row['pearson_r'])} ({fmt(row['pearson_ci_low'])}, {fmt(row['pearson_ci_high'])}) | "
            f"{fmt(row['spearman_rho'])} | {fmt(row['auc_lowest_quintile'])} |"
        )
    lines.extend([
        "",
        "## Review-policy endpoints",
        "",
        "| Site | Endpoint | TP/FP/FN/TN | Sensitivity (95% CI) | Specificity | PPV | NPV |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in endpoint_rows:
        lines.append(
            f"| {row['site']} | {row['endpoint']} | "
            f"{row['tp']}/{row['fp']}/{row['fn']}/{row['tn']} | "
            f"{fmt(row['sensitivity'])} ({fmt(row['sensitivity_ci'][0])}, {fmt(row['sensitivity_ci'][1])}) | "
            f"{fmt(row['specificity'])} | {fmt(row['ppv'])} | {fmt(row['npv'])} |"
        )
    (RESULT_ROOT / "confirmatory_extension_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("Wrote confirmatory_site_summary.csv, confirmatory_endpoint_summary.csv, and confirmatory_extension_summary.md")


if __name__ == "__main__":
    main()

# Derived data and analysis code for reliability-aware multi-center brain tumor MRI segmentation

This archive contains de-identified derived data and analysis code supporting the manuscript:

Reliability-aware multi-center brain tumor MRI segmentation with entropy-based review prioritization

> **Update 2026-09-03:** the prospectively frozen confirmatory extension
> to three previously untouched FeTS sites (13, 6, and 5) is released
> under
> [`confirmatory_extension_20260903/`](confirmatory_extension_20260903/README.md),
> including the pre-outcome freeze document, full execution log, run
> protocols, checkpoint hashes, frozen per-case results, and the
> cross-site summary.
>
> **Update 2026-07-23:** the leak-free (R1) results are released under
> [`r1_revision_20260723/`](r1_revision_20260723/README_R1.md). The R1
> release uses source-site checkpoint selection and supersedes the
> archived 2026-06-05 runs for the primary claims; the archived runs
> remain here as historical exploratory evidence with the documented
> checkpoint-selection caveat.

## Dataset source

The original MRI images and segmentation annotations are third-party data from the Federated Tumor Segmentation (FeTS) 2022 dataset. They are not redistributed in this archive. Researchers should obtain the source images and labels through the official FeTS/Synapse data access procedures.

This archive only contains derived tabular outputs, site split metadata used by the study, figure source data, and analysis scripts.

## Contents

- `derived_data/site_splits/`
  - FeTS case-to-site mapping used for leave-one-site-out evaluation.
  - Site-level case counts.

- `derived_data/segmentation_metrics/`
  - Experiment-level segmentation metric summaries.
  - Available per-case surface/region metrics where computed.

- `derived_data/entropy_risk/`
  - Per-case entropy-based risk scores.
  - Risk group assignments.
  - Summary statistics and thresholds for the reported held-out sites.

- `derived_data/figure_source_data/`
  - CSV/JSON source data used for manuscript tables and figures.

- `analysis_code/`
  - Scripts for entropy-risk evaluation, figure generation, qualitative panel generation, FeTS preprocessing references, and model evaluation references.

- `metadata/`
  - File manifest and SHA256 checksums.

## Important exclusions

This archive deliberately excludes:

- original MRI volumes;
- original segmentation label volumes;
- model checkpoints and trained weights;
- voxel-level prediction volumes;
- full qualitative MRI panel images derived from patient scans.

These files were excluded to avoid redistributing third-party medical imaging data or derivatives that may be governed by FeTS data-use terms. The included tabular outputs are intended to provide the minimal data needed to reproduce the reported numerical findings.

## Reproducibility notes

To reproduce the full training and evaluation workflow:

1. Obtain FeTS 2022 source data through the official FeTS/Synapse procedure.
2. Preprocess the data using the referenced preprocessing scripts under `analysis_code/code_shared_minimal/data/`.
3. Use the site split metadata in `derived_data/site_splits/`.
4. Run the evaluation and plotting scripts in `analysis_code/`.

Absolute paths in some scripts reflect the local development environment and should be adapted to the user's local data root.

## License

The derived tabular data in this archive are intended for scholarly reuse under CC BY 4.0. Source code is provided for reproducibility of the reported analyses. If a repository-level license is required during deposition, use CC BY 4.0 for the deposited archive unless the authors choose a separate code license.

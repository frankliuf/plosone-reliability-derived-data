# Excluded files

The archive intentionally excludes original and heavy imaging-derived files:

- FeTS 2022 MRI images;
- FeTS 2022 segmentation labels;
- model checkpoints and trained weights;
- voxel-level prediction masks;
- voxel-level entropy maps;
- qualitative MRI panel images.

Reason: the study used third-party medical imaging data. The authors do not redistribute source imaging data or derivatives that may be subject to FeTS data-use terms. The public package instead provides the minimal de-identified tabular data, metadata, and analysis code needed to reproduce the manuscript's reported numerical results.

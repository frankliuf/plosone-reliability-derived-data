# Zenodo upload instructions

The prepared archive is:

`D:\paper4\public_deposits\plosone_reliability_derived_data_20260605.zip`

## Option A: Web upload

1. Log in to Zenodo.
2. Create a new upload.
3. Upload `plosone_reliability_derived_data_20260605.zip`.
4. Copy the metadata from `metadata/zenodo_metadata_draft.json`.
5. Choose license `Creative Commons Attribution 4.0 International`.
6. Save as draft first.
7. Use the generated DOI or draft/private reviewer link in the PLOS submission.
8. Publish the Zenodo record no later than article acceptance.

## Option B: API upload

Create a Zenodo personal access token with deposit permissions, then run:

```powershell
$env:ZENODO_ACCESS_TOKEN="your_token_here"
python D:\paper4\public_deposits\plosone_reliability_derived_data_20260605\metadata\upload_to_zenodo.py
```

The script creates an unpublished draft deposition and uploads the zip file. It writes the result to:

`metadata/zenodo_upload_result.json`

The script does not publish the record automatically.

## PLOS Data Availability text after upload

Replace `[repository name] via [DOI or URL]` in `DATA_AVAILABILITY_STATEMENT_PLOS.txt` with the final Zenodo DOI or reviewer-access URL.

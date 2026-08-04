# GitHub upload instructions

Prepared local repository:

`D:\paper4\public_deposits\plosone_reliability_derived_data_20260605`

Suggested GitHub repository:

`https://github.com/frankliuf/plosone-reliability-derived-data`

## Recommended method

GitHub no longer accepts account passwords for command-line Git pushes over HTTPS. Use either a browser-created repository plus a Personal Access Token, or GitHub Desktop.

## Create the repository on GitHub

1. Log in as `frankliuf`.
2. Create a new public repository named `plosone-reliability-derived-data`.
3. Do not initialize it with a README, .gitignore, or license because these files already exist locally.

## Push with a Personal Access Token

Create a fine-grained Personal Access Token for the repository with Contents: Read and write. Then run:

```powershell
cd D:\paper4\public_deposits\plosone_reliability_derived_data_20260605
$env:GITHUB_TOKEN="your_token_here"
git remote set-url origin "https://frankliuf:$env:GITHUB_TOKEN@github.com/frankliuf/plosone-reliability-derived-data.git"
git push -u origin main
git remote set-url origin "https://github.com/frankliuf/plosone-reliability-derived-data.git"
Remove-Item Env:\GITHUB_TOKEN
```

The final `remote set-url` command removes the token from the repository configuration after pushing.

## After GitHub upload

For PLOS ONE, a GitHub URL is useful, but a DOI is preferable. After pushing to GitHub, archive the release with Zenodo and use the Zenodo DOI in the Data Availability Statement.

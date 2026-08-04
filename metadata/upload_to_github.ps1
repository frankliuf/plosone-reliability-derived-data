param(
    [string]$RepoName = "plosone-reliability-derived-data",
    [string]$Owner = "frankliuf",
    [string]$Description = "Derived data and analysis code for reliability-aware multi-center brain tumor MRI segmentation"
)

$ErrorActionPreference = "Stop"

$Token = $env:GITHUB_TOKEN
if ([string]::IsNullOrWhiteSpace($Token)) {
    $Token = [Environment]::GetEnvironmentVariable("GITHUB_TOKEN", "User")
}
if ([string]::IsNullOrWhiteSpace($Token)) {
    Write-Error "GITHUB_TOKEN is not set. Create a GitHub Personal Access Token and set it as a process or user environment variable before running."
}

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

$headers = @{
    "Accept" = "application/vnd.github+json"
    "Authorization" = "Bearer $Token"
    "X-GitHub-Api-Version" = "2022-11-28"
}

$body = @{
    name = $RepoName
    description = $Description
    private = $false
    auto_init = $false
} | ConvertTo-Json

try {
    Write-Host "Creating GitHub repository $Owner/$RepoName ..."
    Invoke-RestMethod -Method Post -Uri "https://api.github.com/user/repos" -Headers $headers -Body $body -ContentType "application/json" | Out-Null
} catch {
    $msg = $_.Exception.Message
    if ($msg -match "422") {
        Write-Host "Repository may already exist; continuing."
    } else {
        throw
    }
}

git remote set-url origin "https://github.com/$Owner/$RepoName.git"

Write-Host "Pushing local main branch ..."
git -c http.https://github.com/.extraheader="AUTHORIZATION: bearer $Token" push -u origin main

Write-Host "Done: https://github.com/$Owner/$RepoName"

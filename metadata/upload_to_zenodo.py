"""Upload the prepared derived-data archive to Zenodo.

Usage:
  set ZENODO_ACCESS_TOKEN=your_token_here
  python metadata/upload_to_zenodo.py

By default this creates an unpublished Zenodo draft and uploads the zip file.
It does not publish the record automatically. Review the draft in Zenodo before
pressing Publish.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


API_BASE = os.environ.get("ZENODO_API_BASE", "https://zenodo.org/api")
ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT.with_suffix(".zip")
METADATA_PATH = ROOT / "metadata" / "zenodo_metadata_draft.json"


def request_json(method: str, url: str, token: str, payload: dict | None = None) -> dict:
    sep = "&" if "?" in url else "?"
    url = f"{url}{sep}{urllib.parse.urlencode({'access_token': token})}"
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo API error {exc.code}: {body}") from exc


def upload_file(bucket_url: str, token: str, path: Path) -> dict:
    filename = path.name
    url = f"{bucket_url}/{urllib.parse.quote(filename)}?{urllib.parse.urlencode({'access_token': token})}"
    req = urllib.request.Request(url, data=path.read_bytes(), method="PUT")
    req.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo file upload error {exc.code}: {body}") from exc


def main() -> int:
    token = os.environ.get("ZENODO_ACCESS_TOKEN")
    if not token:
        print("ERROR: ZENODO_ACCESS_TOKEN is not set.", file=sys.stderr)
        return 2
    if not ZIP_PATH.exists():
        print(f"ERROR: zip file not found: {ZIP_PATH}", file=sys.stderr)
        return 2
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    print("Creating Zenodo draft deposition...")
    deposition = request_json("POST", f"{API_BASE}/deposit/depositions", token, {"metadata": metadata})
    bucket = deposition["links"]["bucket"]
    record_id = deposition.get("id")

    print(f"Uploading {ZIP_PATH.name}...")
    upload = upload_file(bucket, token, ZIP_PATH)

    result = {
        "record_id": record_id,
        "conceptdoi": deposition.get("conceptdoi"),
        "doi": deposition.get("metadata", {}).get("prereserve_doi", {}).get("doi"),
        "html": deposition.get("links", {}).get("html"),
        "bucket": bucket,
        "uploaded_file": upload.get("filename", ZIP_PATH.name),
        "status": "draft_uploaded_not_published",
    }
    out_path = ROOT / "metadata" / "zenodo_upload_result.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved upload result to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

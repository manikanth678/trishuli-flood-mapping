"""Download EMSR927 GRA products into data/external/EMSR927/AOIxx/ (public, no login)."""
from __future__ import annotations

import io, re, sys, tempfile, zipfile
from pathlib import Path
import requests

from src.safety import (SafetyError, atomic_write_json, extract_zip_safely,
                        extracted_matches_zip, redact_secrets, validate_zip)

CODE = "EMSR927"
API = f"https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations/?code={CODE}"
OUT = Path("data/external") / CODE
MAX_JSON_BYTES = 5_000_000
MAX_ZIP_BYTES = 1_000_000_000


def find_paths(obj, found):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "downloadPath" and isinstance(v, str):
                found.append(v)
            else:
                find_paths(v, found)
    elif isinstance(obj, list):
        for v in obj:
            find_paths(v, found)


def latest_by_aoi(paths):
    gra = [p for p in paths if "GRA_PRODUCT" in p and p.endswith(".zip")]
    latest = {}
    for p in gra:
        m = re.search(r"/(AOI\d+)/.*_v(\d+)\.zip$", p)
        if not m:
            continue
        aoi, ver = m.group(1), int(m.group(2))
        if aoi not in latest or ver > latest[aoi][0]:
            latest[aoi] = (ver, p)
    return latest


def _bounded_response_bytes(resp, max_bytes, what):
    declared = resp.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes:
        raise SafetyError(f"{what} exceeds size limit ({declared} > {max_bytes} bytes)")
    out = bytearray()
    for chunk in resp.iter_content(chunk_size=1 << 20):
        if not chunk:
            continue
        out.extend(chunk)
        if len(out) > max_bytes:
            raise SafetyError(f"{what} exceeds size limit ({max_bytes} bytes)")
    return bytes(out)


def _download_zip(url, dest_tmp: Path, *, timeout=300, max_bytes=MAX_ZIP_BYTES, session=requests):
    with session.get(url, timeout=timeout, stream=True) as r:
        r.raise_for_status()
        declared = r.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise SafetyError(f"ZIP download exceeds size limit ({declared} > {max_bytes} bytes)")
        total = 0
        with open(dest_tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise SafetyError(f"ZIP download exceeds size limit ({max_bytes} bytes)")
                f.write(chunk)


def safe_extract_archive(zip_path: Path, dest: Path):
    """Validate and extract into *dest*; refuse to overwrite a non-matching existing folder."""
    validate_zip(zip_path, verify_crc=True)
    if dest.exists():
        if extracted_matches_zip(zip_path, dest):
            return
        raise SafetyError(f"destination exists and does not match archive: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    extract_zip_safely(zip_path, dest)


def main():
    try:
        r = requests.get(API, timeout=60, stream=True)
        r.raise_for_status()
        data = _bounded_response_bytes(r, MAX_JSON_BYTES, "EMSR927 API response")
        import json
        payload = json.loads(data)
    except (requests.RequestException, SafetyError, ValueError) as e:
        sys.exit("EMSR927 API request failed: " + redact_secrets(str(e)))
    paths = []
    find_paths(payload, paths)
    gra = [p for p in paths if "GRA_PRODUCT" in p and p.endswith(".zip")]
    print(f"{len(paths)} download paths, {len(gra)} GRA zips")
    if not gra:
        sys.exit("No GRA zips found. Print the API JSON and check the structure.")

    latest = latest_by_aoi(paths)
    for aoi, (ver, url) in sorted(latest.items()):
        print(f"{aoi} v{ver}: {redact_secrets(url)}")
        dest = OUT / aoi
        with tempfile.TemporaryDirectory(prefix=f".{aoi}.download-", dir=str(OUT) if OUT.exists() else None) as td:
            tmp_zip = Path(td) / f"{aoi}_v{ver}.zip"
            try:
                _download_zip(url, tmp_zip)
                safe_extract_archive(tmp_zip, dest)
            except (requests.RequestException, OSError, SafetyError) as e:
                sys.exit(f"{aoi} download/extraction failed: " + redact_secrets(str(e)))
        print("   gpkg:", [f.name for f in dest.rglob("*.gpkg")] or "NONE FOUND")


if __name__ == "__main__":
    main()

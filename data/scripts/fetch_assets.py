"""One-shot downloader for the official public assets used by the platform.

Usage:  python data/scripts/fetch_assets.py [--force]

Downloads
  * City of Seattle Building Energy Benchmarking Data (2015-Present) CSV -> data/raw/
  * 3 official PDFs (BEPS policy guide, BEPS GHGI targets, EPA ENERGY STAR BUM) -> data/docs/
and validates integrity (size, CSV header/row count, PDF magic bytes + page count).
Writes a manifest with SHA-256 hashes to data/raw/assets_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DOC_DIR = ROOT / "data" / "docs"

CSV_URL = "https://cos-data.seattle.gov/api/v3/views/teqw-tu6e/export.csv?accessType=DOWNLOAD"
CSV_NAME = "Building_Energy_Benchmarking_Data__2015-Present.csv"
PDFS = {
    "BEPS-Policy-Guide.pdf": "https://www.seattle.gov/documents/Departments/OSE/Building%20Energy/BEPS-Policy-Guide.pdf",
    "BEPS-GHGI-Targets.pdf": "https://www.seattle.gov/documents/Departments/OSE/Building%20Energy/BEPS-GHGI-Targets.pdf",
    "EPA_BUM.pdf": "https://legacy.wbdg.org/FFC/EPA/ENERGYSTAR/EPA_BUM.pdf",
}
# The current (2015-Present) export renamed PrimaryPropertyType to EPAPropertyType and
# PropertyGFABuilding(s) to PropertyGFABuildings; the live column names are checked below.
REQUIRED_CSV_COLUMNS = [
    "OSEBuildingID", "DataYear", "EPAPropertyType", "PropertyGFABuildings",
    "YearBuilt", "TotalGHGEmissions",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; beps-platform-fetcher/1.0)"}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def download(url: str, dest: Path, force: bool, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.name} already present ({dest.stat().st_size:,} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            print(f"[get ] {url}")
            with httpx.stream("GET", url, headers=HEADERS, follow_redirects=True, timeout=180) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes(1 << 16):
                        f.write(chunk)
            tmp.replace(dest)
            print(f"[ok  ] {dest.name} ({dest.stat().st_size:,} bytes)")
            return
        except Exception as exc:
            print(f"[warn] attempt {attempt} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}")

def validate_csv(path: Path) -> dict:
    import pandas as pd

    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    if len(df) < 1000:
        raise ValueError(f"CSV suspiciously small: {len(df)} rows")
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "data_years": sorted(int(y) for y in df["DataYear"].dropna().unique()),
        "unique_buildings": int(df["OSEBuildingID"].nunique()),
    }

def validate_pdf(path: Path) -> dict:
    import fitz  # pymupdf

    with path.open("rb") as f:
        if f.read(5) != b"%PDF-":
            raise ValueError(f"{path.name} is not a PDF")
    with fitz.open(path) as doc:
        n_chars = sum(len(p.get_text()) for p in doc)
        return {"pages": doc.page_count, "text_chars": n_chars}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "assets": {}}
    csv_path = RAW_DIR / CSV_NAME
    download(CSV_URL, csv_path, args.force)
    manifest["assets"][CSV_NAME] = {"url": CSV_URL, "bytes": csv_path.stat().st_size,
                                    "sha256": sha256(csv_path), **validate_csv(csv_path)}
    for name, url in PDFS.items():
        p = DOC_DIR / name
        download(url, p, args.force)
        manifest["assets"][name] = {"url": url, "bytes": p.stat().st_size,
                                    "sha256": sha256(p), **validate_pdf(p)}
    (RAW_DIR / "assets_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print("All assets fetched and validated.")
    return 0

if __name__ == "__main__":
    sys.exit(main())

"""Download and extract the UCI Diabetes 130-US Hospitals dataset.

Idempotent: if data/raw/diabetic_data.csv already exists, does nothing.
The raw data is intentionally git-ignored; this script makes the project
reproducible without committing ~20 MB of CSV.

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import io
import sys
import zipfile

import requests

# Allow running as a plain script (python scripts/download_data.py).
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))

from ml_project.config import DATA_RAW, RAW_CSV, UCI_ZIP_URL  # noqa: E402

# Name of the CSV inside the UCI zip archive.
_CSV_MEMBER_SUFFIX = "diabetic_data.csv"
_MAPPING_MEMBER_SUFFIX = "IDS_mapping.csv"


def download() -> None:
    """Fetch the zip, extract the two CSVs into data/raw/."""
    if RAW_CSV.exists():
        print(f"[download] {RAW_CSV} already present — skipping.")
        return

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    print(f"[download] GET {UCI_ZIP_URL}")
    resp = requests.get(UCI_ZIP_URL, timeout=120)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        members = zf.namelist()
        for suffix in (_CSV_MEMBER_SUFFIX, _MAPPING_MEMBER_SUFFIX):
            member = next((m for m in members if m.endswith(suffix)), None)
            if member is None:
                if suffix == _CSV_MEMBER_SUFFIX:
                    raise RuntimeError(f"{suffix} not found in archive: {members}")
                continue  # mapping file is optional
            target = DATA_RAW / suffix
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            print(f"[download] extracted -> {target}")

    print(f"[download] done. Raw CSV at {RAW_CSV}")


if __name__ == "__main__":
    download()

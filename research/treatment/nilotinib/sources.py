"""Read public aggregate sources and the processed deposit. No person rows written."""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7383852.1/"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE279nnn/GSE279869/"
FILES = {
    "trial.xml": (
        PMC + "PMC7383852.1.xml",
        "4628ed175a7c188294afa56bf45bfb858d840b3b2bd6eb097c6372c8badc2fda",
    ),
    "appendix": (
        PMC + "ANA-88-183-s001.docx",
        "f6fffbbd75b5b01881610151ba93bb94228627412ff6f9e9aea130cd5fcc4115",
    ),
    "paper.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC10186647.1/PMC10186647.1.xml",
        "6a45e0625ac73d754037cfa6bee06c2743c74e9573fe062a4290c93f77bb8026",
    ),
    "matrix.xlsx": (
        GEO
        + "suppl/GSE279869_mirNA-Moussa-raw_Filter_features_DESeq-normalized-counts.xlsx",
        "93be34388ddb552da9dc6879f5112a6c0f1994cab13869db4b4f2d427a815786",
    ),
    "meta.txt.gz": (
        GEO + "matrix/GSE279869_series_matrix.txt.gz",
        "7ccd93471cc0df1159a02fcae1005f36588891b1ad70fda26fb201fdff28a822",
    ),
}


def source(directory: Path, name: str) -> Path:
    url, digest = FILES[name]
    path = directory / name
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Source changed. Inspect {url} before comparing.")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Check {path.name} against {url}")
    return path


def save(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)

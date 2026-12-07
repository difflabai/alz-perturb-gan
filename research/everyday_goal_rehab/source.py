"""Extract the two original practitioner histograms and the paired patient summary."""

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
STUDIES = ("great", "practice")
LEVELS = [0, 25, 50, 75, 100]
SOURCES = {
    "great": (
        "https://njl-admin.nihr.ac.uk/document/download/2028673",
        "976052ac63bb9ab506dafb77d72aaf70d92b46a84f3e3977a8f5c64ed72f3be4",
    ),
    "practice": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9925212.1/PMC9925212.1.xml",
        "ee32d306bb100cff463b6af51aa9bc0b1466350147d08a3c2416f7d06986399f",
    ),
}


def record(path, value, write):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Replay differs from {path.name}")


def extract_trial(raw):
    page = subprocess.run(
        ["pdftotext", "-f", "88", "-l", "88", "-layout", "-", "-"],
        input=raw,
        capture_output=True,
        check=True,
    ).stdout.decode()
    data = []
    for level in LEVELS:
        line = next(
            line
            for line in page.splitlines()
            if line.strip().startswith(f"{level}% achieved")
        )
        counts = [int(n) for n in re.findall(r"(\d+)\s*\([\d.]+\)", line)]
        if len(counts) != 4 or counts[0] != sum(counts[1:]):
            raise ValueError("NIHR Table 17 order or total changed")
        data.append(counts[1:3])
    return data


def extract_practice(raw):
    tables = ET.fromstring(raw).findall(".//table-wrap")
    table = next(t for t in tables if t.findtext("label") == "Table 2")
    rows = [
        [
            " ".join("".join(cell.itertext()).split())
            for cell in row
            if cell.tag in ("td", "th")
        ]
        for row in table.findall(".//tr")
    ]
    data = []
    for level in LEVELS:
        cells = next(row for row in rows if row[0] == f"{level}%")
        data.append([int(cell.split()[0]) for cell in cells[2:]])
    totals = next(row for row in rows if row[0] == "Level of goal attainment")
    if [sum(col) for col in zip(*data)] != [int(x.split()[-1]) for x in totals[2:]]:
        raise ValueError("Implementation outcome totals changed")
    patient = next(
        row
        for row in rows
        if row[:2] == ["BGSI-S Change in Attainment", "Person with dementia"]
    )
    mean, sd = map(float, re.fullmatch(r"([\d.]+) \(([\d.]+)\)", patient[3]).groups())
    lo, hi = map(float, patient[4].replace("−", "-").split("–"))
    return data, {"n": int(patient[2]), "mean": mean, "sd": sd, "range": [lo, hi]}


def extract(study, path, write):
    url, digest = SOURCES[study]
    raw = path.read_bytes() if path else urlopen(url, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected {study} source file")
    if study == "great":
        data = extract_trial(raw)
    else:
        data, summary = extract_practice(raw)
        record(ROOT / "patient_change.json", summary, write)
    record(
        ROOT / "sources" / f"{study}.json",
        {
            "study": study,
            "source_sha256": digest,
            "levels": LEVELS,
            "counts_by_goal": [list(c) for c in zip(*data)],
        },
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial-pdf", type=Path)
    p.add_argument("--practice-xml", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    extract("great", args.trial_pdf, args.write)
    extract("practice", args.practice_xml, args.write)

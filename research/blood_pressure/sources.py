"""Replay the original SPRINT table and the CRHCP authors' subgroup workbook."""

import argparse
import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
SPRINT = "https://pmc-oa-opendata.s3.amazonaws.com/PMC6439590.2/PMC6439590.2.xml"
CRHCP = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/"
    "MediaObjects/41591_2025_3616_MOESM4_ESM.xlsx"
)
GROUPS = {
    "DEMENTIA": "overall",
    "age>=69": "age_high",
    "age<69": "age_low",
    "SBP_V0>=157.2": "sbp_high",
    "SBP_V0<157.2": "sbp_low",
}


def download(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def check_sprint(payload):
    source = json.loads((ROOT / "development.json").read_text())
    for row in ET.fromstring(payload).findall(".//table//tr"):
        cells = ["".join(cell.itertext()).strip() for cell in row]
        if cells[:1] == ["Probable dementia"] and "/" in cells[1]:
            for i, arm in [(1, "intensive"), (3, "standard")]:
                observed = [int(n.replace(" ", "")) for n in cells[i].split("/")]
                assert observed == [source[arm]["cases"], source[arm]["person_years"]]
            assert float(cells[5].split()[0]) == source["hazard_ratio"]
            return
    raise ValueError("Could not locate the published SPRINT probable dementia row")


def extract(payload):
    wb = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "group",
            "cases_program",
            "assessed_program",
            "cases_usual",
            "assessed_usual",
            "rr",
            "lower",
            "upper",
            "interaction_p",
        ]
    )
    found = []
    for row in wb.active.values:
        label = str(row[1]).strip()
        if label not in GROUPS or (row[0] and not row[0].startswith("DEMENTIA")):
            continue
        counts = [int(n) for cell in [row[4], row[6]] for n in cell.split("/")]
        rr, lower, upper = re.findall(r"\d+\.\d+", row[9])
        writer.writerow([GROUPS[label], *counts, rr, lower, upper, row[13]])
        found.append(label)
    wb.close()
    if sorted(found) != sorted(GROUPS):
        raise ValueError("Missing or duplicate subgroup rows")
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    check_sprint(download(SPRINT))
    extracted = extract(download(CRHCP))
    path = ROOT / "crhcp.csv"
    if args.write:
        path.write_text(extracted)
    elif path.read_text() != extracted:
        raise ValueError("CRHCP reference differs from the authors' current workbook")
    print("Verified the SPRINT table and five CRHCP dementia rows")

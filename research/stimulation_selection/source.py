"""Extract paired published measurements and corroborate the person-level join."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from xml.etree import ElementTree
from urllib.request import urlopen

import openpyxl

ROOT = Path(__file__).resolve().parent
WORKBOOK = "https://zenodo.org/api/records/17047614/files/Reproducibility_Data_SI_Modified.xlsx/content"
PAPER = "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0332372&type=manuscript"
SHA = "975c794480da42a267c3e8e95b5bb6520c04ae16fb9b99a30844d99201507ec0"
CUTOFF = 988.15


def extract(book, paper):
    if hashlib.sha256(book).hexdigest() != SHA:
        raise ValueError("Workbook differs from the frozen source")
    table = ElementTree.fromstring(paper).find(".//table-wrap")
    demographics = {}
    for tr in table.iter("tr"):
        fields = ["".join(td.itertext()).strip() for td in tr]
        if fields and fields[0].isdigit():
            demographics[int(fields[0])] = (fields[1], float(fields[-1]))
    sheet = openpyxl.load_workbook(io.BytesIO(book), read_only=True, data_only=True)[
        "Sheet1"
    ]
    rows = sheet.values
    headers = next(rows)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["id", "diagnosis", "published_slow", *headers[2:]])
    ids = []
    for row in rows:
        if type(row[0]) is not int:
            continue
        participant, severity, *values = row
        if any(type(v) not in (int, float) for v in values):
            raise ValueError(
                f"Invalid or missing measurement for participant {participant}"
            )
        if min(values[:18]) <= 0 or not all(
            0 <= v <= 30 and v == int(v) for v in values[18:]
        ):
            raise ValueError(
                f"Reaction time or MMSE outside its domain for {participant}"
            )
        diagnosis, table_mean = demographics[participant]
        six_mean = sum(values[:18:3]) / 6
        if (
            abs(six_mean - table_mean) > 0.0051
            or int(six_mean > CUTOFF) != severity - 1
        ):
            raise ValueError(f"Workbook and clinical table disagree for {participant}")
        ids.append(participant)
        writer.writerow([participant, diagnosis, severity - 1, *values])
    if ids != list(range(1, 25)) or set(ids) != set(demographics):
        raise ValueError("Person-level linkage failed")
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    def read(path, url):
        if path:
            return path.read_bytes()
        with urlopen(url, timeout=60) as response:
            return response.read()

    content = extract(read(args.workbook, WORKBOOK), read(args.paper, PAPER))
    target = ROOT / "pairs.csv"
    if args.write:
        target.write_text(content)
    elif target.read_text() != content:
        raise ValueError("Extracted rows differ from pairs.csv")
    print("Verified 24 unique paired records against Table 1 and the release workbook")

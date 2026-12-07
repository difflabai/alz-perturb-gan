"""Read the published supplement and prepare the external drug panel."""

import argparse
import hashlib
import sys
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compounds import describe

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12196727.1/toxics-13-00439-s001.zip"
DIGEST = "b164e281a581eb98f62a7c187461ee97a54e63a83a8eda71e83a59d4ddff692e"
REFERENCES = {
    "Blanchette et al., 2019 [29]": "cardiomyocyte_medium",
    "Huchthausen et al., 2020 (ARE) [24]": "ARE",
    "Huchthausen et al., 2020 (PPAR) [24]": "PPAR",
    "Nicol et al., 2024 (HepG2) [27]": "HepG2",
    "Nicol et al., 2024 (HepRG) [27]": "HepRG",
    "Nicol et al., 2024 (MCF7) [27]": "MCF7",
}


def read_book(archive):
    if archive.exists():
        raw = archive.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected supplementary archive")
    if not archive.exists():
        archive.write_bytes(raw)
    with ZipFile(BytesIO(raw)) as zipped:
        (book,) = [name for name in zipped.namelist() if name.endswith(".xlsx")]
        return load_workbook(BytesIO(zipped.read(book)), data_only=True, read_only=True)


def structures(book, panel):
    names = set(panel.drug)
    rows = [
        {"drug": row[2], **describe(row[4])}
        for row in list(book["Table S2"].values)[3:]
        if row[2] in names
    ]
    cases = pd.read_csv(HERE.parent / "case_structures.csv")
    for row in cases.itertuples():
        rows.append({"drug": row.drug, **describe(row.smiles)})
    query = pd.DataFrame(rows).drop_duplicates().sort_values("drug")
    if len(query) != len(names) + 3 or query.parent.duplicated().any():
        raise ValueError("External structure panel incomplete or duplicated")
    return query


def outcomes(book, panel):
    records = []
    for sheet_row, r in enumerate(list(book["Table S4"].values)[3:], start=4):
        if r[0] == "Ratios of free to nominal concentration" and r[1] in REFERENCES:
            records.append(
                {
                    "drug": r[2],
                    "medium": REFERENCES[r[1]],
                    "table_row": sheet_row,
                    "observed": r[3],
                    "armitage": r[6],
                }
            )
    measured = panel.merge(
        pd.DataFrame(records), on=["drug", "medium"], validate="one_to_one", how="left"
    )
    if measured.observed.isna().any():
        raise ValueError("Missing frozen medium observation")
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--outcomes", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    book = read_book(args.archive or args.work / "transfer.zip")
    panel = pd.read_csv(HERE / "panel.csv")
    if args.outcomes:
        outcomes(book, panel).to_csv(args.work / "outcomes.csv", index=False)
    else:
        structures(book, panel).to_csv(args.work / "queries.csv", index=False)
    book.close()


if __name__ == "__main__":
    main()

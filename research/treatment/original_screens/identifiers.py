"""Obtain only the PubChem identifiers and structure fields before viewing results."""

import argparse
import csv
import gzip
from pathlib import Path

from obtain import PANEL, STUDY


def ids(folder, aid):
    with gzip.open(folder / f"{aid}.csv.gz", "rt", encoding="utf8", newline="") as f:
        rows = csv.reader(f)
        h = next(rows)
        if h[:4] != [
            "PUBCHEM_RESULT_TAG",
            "PUBCHEM_SID",
            "PUBCHEM_CID",
            "PUBCHEM_EXT_DATASOURCE_SMILES",
        ]:
            raise ValueError("identity fields")
        for row in rows:
            if row and row[0].isdigit():
                yield row[:4]


def run(folder, cache, aids):
    cache.mkdir(parents=True, exist_ok=True)
    cids = set()
    for aid in aids:
        tmp = cache / f"{aid}.tsv"
        with tmp.open("w", encoding="utf8", newline="") as f:
            out = csv.writer(f, delimiter="\t", lineterminator="\n")
            out.writerow(("row", "sid", "cid", "smiles"))
            for row in ids(folder, aid):
                if row[2]:
                    cids.add(int(row[2]))
                out.writerow(row)
    if not cids:
        raise ValueError("Empty library")
    (cache / "cids").write_text(
        "".join(f"{cid}\n" for cid in sorted(cids)), encoding="ascii"
    )
    print(len(cids), "compounds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    run(
        a.folder,
        a.cache,
        [i for v in PANEL.values() for i in v] if a.all else PANEL[STUDY],
    )

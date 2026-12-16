"""Compare actual human plasma and experimental media on identical chemical parents."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
from rdkit import rdBase

from limits import HERE, save

sys.path.insert(0, str(Path(os.environ["LUNG"]) / "research/treatment/lincs"))
import catalogue

CHECK = "e2689c190e69a97b150c722160bc3b1d0688d9357404cc6791be5acd46d68d4d"


def extract(book):
    if hashlib.sha256(book.read_bytes()).hexdigest() != CHECK:
        raise ValueError("Check the post-review workbook")
    plasma = pd.read_excel(book, sheet_name="Plasma")
    plasma["source_row"] = plasma.index + 2
    plasma = plasma[
        plasma.species.eq("human")
        & plasma.smiles.notna()
        & plasma["fu mean"].between(0, 1, inclusive="right")
    ].copy()
    with rdBase.BlockLogs():
        plasma["inchikey"] = plasma.smiles.map(catalogue.parent_key)
    if plasma["inchikey"].eq("").any():
        plasma = plasma[plasma.inchikey.ne("")]
    return plasma


def run(book, check):
    plasma = extract(book)
    obs = pd.read_csv(HERE / "matrices.csv", keep_default_na=False)
    eligible = obs[["inchikey", "key", "name"]].drop_duplicates()
    match = plasma.merge(eligible, on="inchikey", validate="m:1").sort_values(
        "source_row"
    )
    keep = {
        "source_row": "plasma_row",
        "key": "key",
        "name": "name",
        "inchikey": "inchikey",
        "Compound": "compound",
        "method": "method",
        "fu mean": "free_human",
        "fu range": "range",
        "REF": "reference",
    }
    data = match[list(keep)].rename(columns=keep).fillna("").to_dict("records")
    save("human.csv", data, check)
    print(
        len(data),
        "human plasma records for",
        match.key.nunique(),
        "of",
        len(eligible),
        "medicines",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.file, args.check)

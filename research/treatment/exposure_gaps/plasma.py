"""Check the published human plasma binding measurements with RDKit and openpyxl."""

import argparse
import hashlib
from pathlib import Path

from exposure import HERE, index, lab

DIGEST = "e2689c190e69a97b150c722160bc3b1d0688d9357404cc6791be5acd46d68d4d"


def extract(file):
    import openpyxl
    from rdkit import Chem

    if hashlib.sha256(file.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Wrong workbook")
    members = {t["name"]: t for t in index(HERE / "binding.csv").values()}
    x = openpyxl.load_workbook(file, read_only=True, data_only=True)
    rows = x["Plasma"].values
    header = next(rows)
    for n, t in enumerate(rows, 2):
        r = dict(zip(header, t))
        name = str(r["Compound"]).lower()
        if r["species"] != "human" or name not in members:
            continue
        d = members[name]
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"]))
        match = d["inchikey"] == key
        if match and not (
            float(d["free_low"]) <= r["fu mean"] <= float(d["free_high"])
        ):
            raise ValueError(f"Fraction outside envelope {n}")
        yield {
            "key": d["key"],
            "name": name,
            "sheet_row": n,
            "fraction_free": r["fu mean"],
            "source_structure": key,
            "exact": int(match),
            "source": "https://doi.org/" + r["REF"],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    output = HERE / "plasma.csv"
    content = lab.dump(list(extract(args.file)))
    if args.check:
        if content != output.read_text():
            raise ValueError(output.name)
    else:
        output.write_text(content)

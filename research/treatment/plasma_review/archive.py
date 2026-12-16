"""Optional independent checks against the original human binding and molecule files."""

import argparse
import hashlib
from pathlib import Path

from cohort import lab, save
from evaluate import check_fraction, validate


def archive(drugs, workbook, source):
    import openpyxl
    import pyarrow.parquet as pq
    from rdkit import Chem

    for path, digest in [
        (workbook, "e2689c190e69a97b150c722160bc3b1d0688d9357404cc6791be5acd46d68d4d"),
        (source, "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong release")
    raw = pq.read_table(
        source,
        columns=["id", "canonicalSmiles", "inchiKey"],
        filters=[("id", "in", list(drugs))],
    )
    records = lab.index(raw.to_pylist(), "id")
    for k, d in drugs.items():
        m = records[k]
        if (
            m["inchiKey"] != d["inchikey"]
            or m["canonicalSmiles"] != d["canonicalSmiles"]
        ):
            raise ValueError("Structure")
    by_name = lab.index(list(drugs.values()), "name")
    wb = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
    rows = wb["Plasma"].values
    fields = next(rows)
    for n, values in enumerate(rows, 2):
        r = dict(zip(fields, values, strict=True))
        name = str(r["Compound"]).lower()
        if name not in by_name or r["species"] != "human":
            continue
        d = by_name[name]
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"]))
        exact = key == d["inchikey"]
        reason = ""
        if not exact:
            reason = "different structure"
        elif not isinstance(r["fu mean"], (int, float)):
            reason = "missing measurement"
        elif d["basis"] == "ceiling":
            reason = "requires review"
        else:
            check_fraction(d, r["fu mean"])
        yield {
            "name": name,
            "key": d["key"],
            "row": n,
            "source_structure": key,
            "exact": int(exact),
            "fraction_free": r["fu mean"],
            "exclude": reason,
            "url": "https://doi.org/" + r["REF"],
        }
    wb.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binding", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    save(
        "human.csv", list(archive(validate(True)[0], a.binding, a.source)), not a.write
    )

"""Verify the NCATS archive and match the measured analyte to the study roster.

This produces source leads, never an accepted human measurement.
"""

import argparse
import csv
import hashlib
import io
import re
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from common import before, lab, old, save

DIGEST = "647b80d9cdac4a0517ce649570517dc1aff40545bdc84617ec9f1a56405f9c7a"
URL = "https://drugs.ncats.io/downloads-public/frdb-v2024-12-30.zip"
ALIAS = {
    "ORAL TRANSMUCOSAL": "BUCCAL",
    "RESPIRATORY": "INHALATION",
    "OCULAR": "OPHTHALMIC",
}


def read_archive(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Changed NCATS source")
    with zipfile.ZipFile(path) as z:

        def table(name):
            with z.open(f"frdb/frdb-{name}.tsv") as src:
                t = csv.DictReader(
                    io.TextIOWrapper(src, encoding="utf-8", newline=""), delimiter="\t"
                )
                return [{k.removeprefix("pk_"): v for k, v in r.items()} for r in t]

        drugs = lab.index(table("drugs"), "compound_id")
        rows = table("pk")
        if len(lab.index(rows, "id")) != 13455 or {r["species"] for r in rows} != {
            "Homo sapiens"
        }:
            raise ValueError("Unexpected table")
        for r in rows:
            yield r | {"compound": drugs[r["compound_id"]]["compound_name"]}


@lru_cache(None)
def identify(smiles):
    """Never choose between multiple components or drop stereochemistry."""
    if not smiles:
        return "", None
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors

    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "", None
        key = Chem.MolToInchiKey(mol)
        return key, Descriptors.MolWt(mol)


def candidates(path):
    roster = old.enrolled()
    by_ik = lab.index(roster.values(), "inchikey")
    current = before()
    routes = defaultdict(set)
    for p in lab.read("extended/products.csv"):
        routes[p["key"]].update(p["route"].split("|"))
    names = {r["name"].lower(): k for k, r in current.items() if r["gap"] == "blood"}
    terms = (
        re.compile(
            r"\b(?:"
            + "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
            + r")\b"
        )
        if names
        else None
    )
    seen = set()
    for r in read_archive(path):
        ik, mass = identify(r["analyte_smiles"])
        klist = set()
        if ik in by_ik:
            klist.add(by_ik[ik]["key"])
        if terms:
            for field in ("compound", "analyte_pt"):
                klist.update(names[t] for t in terms.findall(r[field].lower()))
        for k in sorted(klist):
            if (r["id"], k) in seen:
                raise ValueError("Duplicate row")
            seen.add((r["id"], k))
            a = roster[k]
            route = ALIAS.get(r["routes"].upper(), r["routes"].upper())
            yield {
                "name": a["name"],
                "key": k,
                "gap": current[k]["gap"],
                "id": r["id"],
                "compound": r["compound"],
                "analyte": r["analyte_pt"],
                "analyte_key": ik,
                "exact": int(a["inchikey"] == ik),
                "mass": round(mass, 6) if mass else "",
                "matrix": r["analyte_tissue"],
                "age": r["age_group"],
                "route": r["routes"],
                "listed_route": int(route in routes[k]),
                "value": r["cmax_value"],
                "units": r["cmax_units"],
                "free_pct": r["funbound_value"],
                "url": r["source_uri"],
            }


def run(path, check):
    hits = sorted(candidates(path), key=lambda r: (r["name"], int(r["id"])))
    print(
        "Records",
        len(hits),
        "structures",
        len({r["key"] for r in hits if r["exact"]}),
        "blood gaps with leads",
        len({r["key"] for r in hits if r["gap"] == "blood"}),
    )
    save("leads.csv", hits, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.file, not a.write)

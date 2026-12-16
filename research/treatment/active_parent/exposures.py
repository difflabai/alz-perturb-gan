"""Check human measurements against the exact parent. Keep non-comparable observations."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

BASE = Path(__file__).resolve().parent
LOCK = {
    "studies.csv": "e987654fd5b6d6f8d24506b488577f2320a78099c55c1b68689ef8f555e2fbd4",
    "parents.csv": "6978f2ced7a16cf45343d27091d66a82e44514a65254b648f55ad1a77f2e9228",
}
TARGETS = "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"
MISSING = {
    "no peak",
    "other matrix",
    "different form",
    "timed only",
    "undetected",
    "mixed ages",
    "above therapeutic",
    "normalized",
}
USABLE = {"group", "measured free"}


def read(path):
    path = BASE / path
    if (
        path.name in LOCK
        and hashlib.sha256(path.read_bytes()).hexdigest() != LOCK[path.name]
    ):
        raise ValueError("frozen sources changed")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify(path, parents):
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.Descriptors import MolWt

    if hashlib.sha256(path.read_bytes()).hexdigest() != TARGETS:
        raise ValueError("Open Targets release changed")
    table = pd.read_parquet(
        path, columns=["id", "canonicalSmiles", "inchiKey"]
    ).set_index("id", verify_integrity=True)
    for item in parents:
        key = item["key"]
        row = table.loc[key]
        mol = Chem.MolFromSmiles(row.canonicalSmiles)
        if (
            mol is None
            or row.inchiKey != item["inchikey"]
            or Chem.MolToInchiKey(mol) != item["inchikey"]
            or round(MolWt(mol), 5) != float(item["mass"])
        ):
            raise ValueError(key)
    print("Verified structures and mass for", len(parents), "parents")


def concentrations(x, mass):
    e = x["evidence"]
    if e in MISSING:
        return e, None, None, None, None
    if (
        e not in USABLE
        or x["matrix"] not in {"serum", "plasma"}
        or not x["peak_source"]
        or not x["context"]
    ):
        raise ValueError(x)
    p = float(x["peak"])
    if not (p > 0 and mass > 0):
        raise ValueError(x)
    if x["units"] == "uM":
        lo = hi = p
    else:
        mass_value = p * {"ug/mL": 1000, "ng/mL": 1, "ug/L": 1}[x["units"]]
        extra = {"parent": 0, "parent or HCl": 36.461}[x["mass_basis"]]
        lo = mass_value / (mass + extra)
        hi = mass_value / mass
    if e == "measured free":
        if x["low_free_pct"] or x["high_free_pct"]:
            raise ValueError("already free")
        return e, None, None, lo, hi
    if not x["low_free_pct"] and not x["high_free_pct"]:
        return "total only", lo, hi, None, None
    a, b = [float(x[v + "_free_pct"]) for v in ("low", "high")]
    if not 0 <= a <= b <= 100 or not x["binding_source"]:
        raise ValueError("binding evidence")
    return "estimated free", lo, hi, lo * a / 100, hi * b / 100


def review():
    parents = {x["key"]: x for x in read("parents.csv")}
    keys = {v["name"]: k for k, v in parents.items()}
    sources = read("studies.csv")
    if (
        len(parents) != 48
        or len(keys) != 48
        or {x["name"] for x in sources} != keys.keys()
        or len({x["code"] for x in sources}) != len(sources)
    ):
        raise ValueError("incomplete ledger")
    groups = defaultdict(list)
    for x in sources:
        for field in ("peak_source", "binding_source"):
            url = urlparse(x[field])
            if (x[field] or field == "peak_source") and (
                url.scheme != "https" or not url.hostname or url.username
            ):
                raise ValueError("source link")
        k = keys[x["name"]]
        e, lo, hi, f, g = concentrations(x, float(parents[k]["mass"]))
        groups[k].append(
            {
                "name": x["name"],
                "key": k,
                "code": x["code"],
                "kind": e,
                "total_min_uM": lo,
                "total_max_uM": hi,
                "free_min_uM": f,
                "free_max_uM": g,
            }
        )
    return parents, groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "file", type=Path, help="Open Targets 26.09 drug_molecule/00000000.parquet"
    )
    verify(ap.parse_args().file, review()[0].values())

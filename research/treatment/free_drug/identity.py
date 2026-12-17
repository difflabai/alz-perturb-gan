"""Verify complete structures before using human fraction unbound estimates."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "outside_growth"))
import registries

EXPECTED = "3d2aac8a9743811bd268fdaa0895f32b2d649c57107b5138063a396d241f9b07"


def run(folder, check):
    path = folder / "human-fractions.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Check extract.py output and dependencies")
    with path.open(newline="") as f:
        tab = {r["DTXSID"]: r for r in csv.DictReader(f)}
    if len(tab) != 2165:
        raise ValueError("Not unique")
    source = {i: r["chem_id"] for i, r in tab.items()}
    wanted = registries.products()
    if len(wanted) != 593:
        raise ValueError("Changed products")
    rows, audit = registries.identities(wanted, source)
    if (
        len(rows) != 304
        or len({r["key"] for r in rows}) != 292
        or sum(audit.values()) != len(tab)
    ):
        raise ValueError("Changed registry")
    out = []
    for r in rows:
        item = tab[r["dtxsid"]]
        if r.pop("chid") != item["chem_id"]:
            raise ValueError("Row mismatch")
        out.append({**r, **{key: v for key, v in item.items() if key != "DTXSID"}})
    for name, records in [
        ("binding.csv", out),
        (
            "identities.csv",
            [{"match": key, "records": audit[key]} for key in sorted(audit)],
        ),
    ]:
        registries.emit(str(HERE / name), records, check)
    print("Matched", len(rows), "of", len(tab), "human records", dict(audit))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)

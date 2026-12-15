"""Extract a second plasma reference. The report itself needs no chemistry library."""

import argparse
import csv
import hashlib
import math
import zipfile
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

FILES = {
    "e-Drug3D_2118.zip": "b7e2f358a7fb5d7c73e74ef8f75f681fe0e6e5aa75ba5d73556fb283d892e45b",
    "e-Drug3D_2118_PK.csv": "a66c67d8f4cceb63f8d3fbb2af9cba6aebab5a41cc20c1096668e2158ec4c45d",
}
UNITS = {"MICROMOLAR": 1, "MILLIMOLAR": 1000, "NANOMOLAR": 0.001, "PICOMOLAR": 0.000001}
HERE = Path(__file__).resolve().parent


def number(value):
    try:
        v = float(value)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def extract(folder):
    for f, h in FILES.items():
        if hashlib.sha256((folder / f).read_bytes()).hexdigest() != h:
            raise ValueError(f)
    db = {}
    with (folder / "e-Drug3D_2118_PK.csv").open(encoding="latin-1") as f:
        reader = csv.reader(f, delimiter=";", quoting=csv.QUOTE_NONE)
        fields = [v.strip() for v in next(reader)]
        for raw in reader:
            row = dict(zip(fields, [v.strip() for v in raw], strict=True))
            code = row["#ID"]
            if code in db:
                raise ValueError(code)
            db[code] = row
    index = defaultdict(list)
    with (
        zipfile.ZipFile(folder / "e-Drug3D_2118.zip") as z,
        z.open("e-Drug3D_2118.sdf") as f,
        rdBase.BlockLogs(),
    ):
        for m in Chem.ForwardSDMolSupplier(f):
            if m is None:
                continue
            row = db[m.GetProp("ID").strip()]
            if row["Year"] == "0" or row["Name"].startswith("M "):
                continue
            try:
                parent = rdMolStandardize.FragmentParent(m)
                parent = rdMolStandardize.Uncharger().uncharge(parent)
                Chem.SanitizeMol(parent)
                key = Chem.MolToInchiKey(parent)
            except (ValueError, RuntimeError):
                continue
            if len(key) == 27:
                index[key].append(row)
    return index


def matched(root, index):
    with (root.parent / "repurpose/assays.csv").open() as f:
        drugs = [r for r in csv.DictReader(f) if r["role"] == "listed"]
    for r in drugs:
        matches = index[r["inchikey"]]
        if len(matches) != 1:
            continue
        row = matches[0]
        peak = number(row["Cmax"])
        scale = UNITS.get(row["Cmax_unit"])
        if peak is None or peak <= 0 or not scale:
            continue
        ppb = number(row["PPB(percentage)"])
        total = peak * scale
        free = total * (100 - ppb) / 100 if ppb is not None and 0 <= ppb < 100 else None
        yield [
            r["key"],
            r["name"],
            r["inchikey"],
            row["#ID"],
            row["Name"],
            row["Route"],
            row["Cmax"],
            row["Cmax_unit"],
            row["PPB(percentage)"],
            format(total, ".12g"),
            format(free, ".12g") if free else "",
        ]


def write(root, index):
    rows = list(matched(root, index))
    with (root / "reference.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "key",
                "name",
                "full_key",
                "edrug_id",
                "reference_name",
                "routes",
                "peak",
                "unit",
                "binding_pct",
                "total_uM",
                "free_uM",
            ]
        )
        out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    write(HERE, extract(args.directory))

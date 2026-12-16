"""Small, strict helpers for the frozen, human medicine rosters."""

import csv
import gzip
import io
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]


def read(file):
    p = ROOT / file
    with (gzip.open if p.suffix == ".gz" else open)(
        p, "rt", encoding="utf-8", newline=""
    ) as src:
        return list(csv.DictReader(src))


def save(file, rows, check, cols=None):
    target = HERE / file
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=cols or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    blob = out.getvalue().encode()
    if check:
        existing = target.read_bytes()
        if target.suffix == ".gz":
            existing = gzip.decompress(existing)
        if blob != existing:
            raise ValueError(f"Changed results {file}")
    else:
        target.write_bytes(
            gzip.compress(blob, mtime=0) if target.suffix == ".gz" else blob
        )


def index(rows, *cols):
    res = {}
    for r in rows:
        key = tuple(r[c] for c in (cols or ("key",)))
        k = key if len(key) > 1 else key[0]
        if k in res:
            raise ValueError(f"Duplicate {key}")
        res[k] = r
    return res


def grouped(rows, col="key"):
    g = defaultdict(list)
    for row in rows:
        g[row[col]].append(row)
    return g


def ordered(xs):
    return "|".join(sorted(set(filter(None, xs))))


def cohort():
    current = index(read("exposure_gaps/current.csv"))
    archive = index(read("extended/enrolled.csv"))
    if set(current) != {
        k for k, x in archive.items() if x["group"] in {"original", "added"}
    }:
        raise ValueError("Changed study population")
    if len({r["inchikey"] for r in archive.values()}) != len(archive):
        raise ValueError("Not unique by structure")
    for key, v in current.items():
        if v["name"] != archive[key]["name"]:
            raise ValueError(key)
    return current, archive


def positive(v):
    x = float(v)
    if x <= 0 or not math.isfinite(x):
        raise ValueError(v)
    return x

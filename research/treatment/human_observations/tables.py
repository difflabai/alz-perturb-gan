"""Shared table integrity checks and original drug identities."""

import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "what_changes"))
import replay as old

STUDY = old.STUDY


def rows(name):
    with (gzip.open if str(name).endswith(".gz") else open)(
        HERE / name, "rt", encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def save(name, records, check, fields=None):
    if name.endswith(".json"):
        data = (
            json.dumps(
                records, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
            + "\n"
        ).encode()
    else:
        z = io.StringIO(newline="")
        writer = csv.DictWriter(
            z, fieldnames=fields or list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
        data = z.getvalue().encode()
    path = HERE / name
    if check:
        actual = path.read_bytes()
        if (gzip.decompress(actual) if name.endswith(".gz") else actual) != data:
            raise ValueError(name)
    else:
        path.write_bytes(gzip.compress(data, mtime=0) if name.endswith(".gz") else data)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def roster():
    out = rows("roster.csv")
    if len(out) != len({r["key"] for r in out}) or len(out) != len(
        {r["name"] for r in out}
    ):
        raise ValueError("roster")
    return {r["key"]: r["name"] for r in out}


def projects(base):
    return {
        s: Path(p) / "research" / "treatment"
        for s, p in zip(("copd", "osteo", "alz"), base, strict=True)
    }


def cross(base):
    cohort = {}
    queries = {}
    for site, path in projects(base).items():
        r = rows(path / "parent_levels/current.csv")
        z = rows(path / "active_parent/plans.csv")
        m = {
            t["key"]: t
            for t in rows(path / "cell_functions/identities.csv.gz")
            if t["panel"] in {"original", "added"}
        }
        signed = {t["key"] for t in z if t["kept"] == "True"}
        if set(m) != {t["key"] for t in r} or not signed <= set(m):
            raise ValueError(site)
        for v in r:
            k = v["key"]
            hit = m[k]
            value = (v["name"], hit["inchikey"], hit["forms"])
            if cohort.setdefault(k, value) != value or v["name"] != hit["name"]:
                raise ValueError(k)
            if k in signed or v["gap"] in {"blood", "uncertain"}:
                queries[k] = v["name"]
    if queries != roster():
        raise ValueError("search completeness")
    return cohort

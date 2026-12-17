"""Reconstruct parent identity, prior free fraction and minimum required concentration."""

import csv
import gzip
import io
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAMP = "2026-12-16T10:00:05"
REGISTER = "human_observations/"
START = "parent_levels/"
SELECTION = "what_changes/"


def read(path):
    p = HERE / path
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def export(file, rr, write=False, fields=None):
    if not fields:
        fields = list(rr[0])
    buf = io.StringIO()
    w = csv.DictWriter(
        buf, fieldnames=fields, lineterminator="\n", extrasaction="raise"
    )
    w.writeheader()
    w.writerows(rr)
    s = buf.getvalue().encode("utf-8")
    p = HERE / file
    compressed = p.suffix == ".gz"
    if write:
        p.write_bytes(gzip.compress(s, mtime=0) if compressed else s)
    elif (gzip.decompress(p.read_bytes()) if compressed else p.read_bytes()) != s:
        raise ValueError(f"Stale output {file}")


def index(rr, field="key"):
    out = {r[field]: r for r in rr}
    if len(out) != len(rr):
        raise ValueError("duplicate " + field)
    return out


def number(x):
    if x in (None, "", "NA", "NaN"):
        return None
    try:
        y = float(x)
    except ValueError:
        return None
    return y if math.isfinite(y) else None


def group(rr, field="key"):
    d = defaultdict(list)
    for r in rr:
        d[r[field]].append(r)
    return d


def inputs():
    gaps = index(read(ROOT / SELECTION / "gaps.csv"))
    leads = [
        r
        for r in read(ROOT / REGISTER / "extended_terms.csv.gz")
        if r["key"] in gaps and r["peak_term"] == "True" and r["reviewed"] == "False"
    ]
    index([{**r, "pk": (r["key"], r["trial"], r["outcome"])} for r in leads], "pk")
    return gaps, leads


def properties(db, keys):
    with sqlite3.connect(
        f"{Path(db).resolve().as_uri()}?mode=ro&immutable=1", uri=True
    ) as c:
        out = c.execute(
            """SELECT d.chembl_id,s.standard_inchi_key,p.mw_freebase,p.full_mwt FROM molecule_dictionary d JOIN compound_structures s USING(molregno) JOIN compound_properties p USING(molregno) WHERE d.chembl_id IN ("""
            + ",".join("?" * len(keys))
            + ") ORDER BY d.chembl_id",
            sorted(keys),
        ).fetchall()
    res = []
    for k, inchikey, mass, full in out:
        if not inchikey or mass != full or not mass > 0:
            raise ValueError(k)
        res.append({"key": k, "inchikey": inchikey, "mass": mass})
    if set(index(res)) != set(keys):
        raise ValueError("missing compound")
    return res


def fractions(key, ref, studies):
    pick = []

    def add(tag, lo, hi):
        if not 0 <= lo <= hi <= 1:
            raise ValueError((key, tag, lo, hi))
        pick.append((tag, lo, hi))

    u = studies["enrolled"][key][0]
    for i, source in enumerate(["first reference", "second reference"], 1):
        if u[f"peak_{i}"] and u[f"total_{i}"]:
            f = float(u[f"peak_{i}"]) / float(u[f"total_{i}"])
            add(source, f, f)
    for r in studies["identity"][key]:
        if r["accept"] == "True":
            add("full identity", 1 - float(r["ppb"]) / 100, 1 - float(r["ppb"]) / 100)
    for r in studies["products"][key]:
        if r["status"] == "accept":
            add(
                "product table",
                1 - float(r["binding_upper"]),
                1 - float(r["binding_lower"]),
            )
    for r in studies["clinical"][key]:
        if r["active"] == "True":
            add(
                "clinical review",
                (100 - float(r["ppb_upper_pct"])) / 100,
                (100 - float(r["ppb_lower_pct"])) / 100,
            )
    for t, source in [
        ("clinical_levels", "clinical study"),
        ("exposure_gaps", "adult study"),
        ("plasma_review", "adult study"),
        ("parent_levels", "adult study"),
    ]:
        for r in studies[t][key]:
            if r["free_high"] and (
                float(r["free_low"]) > 0 or float(r["free_high"]) < 1
            ):
                add(source, float(r["free_low"]), float(r["free_high"]))
    # Never let the presence of a number in a superseded source override an unresolved drug.
    if ref in ("none", "total upper bound"):
        return 0.0, 1.0, ""
    active = [p for p in pick if p[0] == ref]
    if not active:
        raise ValueError((key, ref, pick))
    return (
        min(p[1] for p in active),
        max(p[2] for p in active),
        "|".join(sorted({f"{tag} {x:.9g} to {y:.9g}" for tag, x, y in pick})),
    )


def study_inputs():
    sources = {
        "identity": "bounds/identity.csv",
        "clinical": "bounds/clinical.csv",
        "products": "bounds/products.csv",
        "clinical_levels": "clinical_levels/sources.csv",
        "enrolled": "extended/enrolled.csv",
    }
    sources.update(
        {
            x: x + "/binding.csv"
            for x in ("parent_levels", "plasma_review", "exposure_gaps")
        }
    )
    return {tag: group(read(ROOT / f)) for tag, f in sources.items()}


def roster(write=False, db=None):
    gaps, leads = inputs()
    keys = set(group(leads))
    if db:
        export("parents.csv", properties(db, keys), write)
    mass = index(read("parents.csv"))
    if set(mass) != keys:
        raise ValueError("roster")
    products = group(read(ROOT / "extended/products.csv"))
    form = index(read(ROOT / "active_forms/medicines.csv"))
    prior = index(read(ROOT / START / "inventory.csv"))
    studies = study_inputs()
    rr = []
    for k in sorted(keys):
        g = gaps[k]
        a = mass[k]
        u = studies["enrolled"][k][0]
        p = prior[k]
        routes = sorted({v for x in products[k] for v in x["route"].split("|")})
        if not (
            a["inchikey"] == u["inchikey"]
            and float(a["mass"]) > 0
            and u["listing"]
            and routes
            and p["name"] == u["name"] == g["name"] == form[k]["name"]
            and g["gap"] != "material"
        ):
            raise ValueError(k)
        lo, hi, sources = fractions(k, g["reference"], studies)
        rr.append(
            dict(
                name=g["name"],
                **a,
                reference=g["reference"],
                gap=g["gap"],
                first=p["first_reading_uM"],
                pair=p["first_pair_uM"],
                earlier_low=g["free_peak_min_uM"],
                earlier_high=g["free_peak_max_uM"],
                free_low=lo,
                free_high=hi,
                prior_fractions=sources,
                routes="|".join(routes),
                form=form[k]["review"],
                hold=form[k]["main_hold"],
                top_tens=g["top_tens"],
            )
        )
    export("targets.csv", rr, write)
    return index(rr), leads


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--database", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    r, l = roster(args.write, args.database)
    print(len(r), "medicines", len(l), "outcome matches")

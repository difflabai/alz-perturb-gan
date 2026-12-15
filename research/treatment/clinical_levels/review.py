"""Test the original, locked lab rule against newly identified human exposures."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "bounds"
sys.path.insert(0, str(OLD))
import opportunities
import resolve
from resolve import audit

BLANK = resolve.UNKNOWN
ESTIMATE = "clinical study"
CEILING = "total upper bound"


def verify():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, file = line.split()
        if hashlib.sha256((HERE / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input {file}")


def exposure(r):
    peak = float(r["peak"])
    mw = float(r["mw"])
    lo, hi = float(r["free_low"]), float(r["free_high"])
    if not (
        math.isfinite(mw)
        and mw > 0
        and math.isfinite(peak)
        and peak > 0
        and 0 <= lo <= hi <= 1
    ):
        raise ValueError("Invalid measurement")
    kind = {"estimate": ESTIMATE, "ceiling": CEILING}[r["basis"]]
    if not r["peak_source"].startswith("https://"):
        raise ValueError("Missing source")
    if kind == CEILING:
        if (lo, hi) != (0, 1) or r["binding_source"]:
            raise ValueError("An uncorrected total can only be a ceiling")
    elif not r["binding_source"].startswith("https://"):
        raise ValueError("Missing binding source")
    total = (
        peak
        * {"uM": 1, "mg/L": 1000 / mw, "ug/mL": 1000 / mw, "ng/mL": 1 / mw}[r["units"]]
    )
    return kind, r["source_id"], total * lo, total * hi, True


def records(chemistry=False):
    cohort, _, _ = resolve.inputs()
    previous = {r["key"]: r for r in audit.read(OLD / "decisions.csv")}
    routes = {
        (r["key"], r["ingredient"], route)
        for r in audit.read(resolve.BEFORE / "products.csv")
        if r["country"] == "US"
        for route in r["route"].split("|")
    }
    groups = defaultdict(list)
    ids = set()
    for r in audit.read(HERE / "sources.csv"):
        k = r["key"]
        if previous[k]["source"] != "none" or previous[k]["result"] != BLANK:
            raise ValueError("Would replace earlier evidence")
        if (k, r["ingredient"], r["route"]) not in routes or not r[
            "ingredient"
        ].startswith(r["name"].upper()):
            raise ValueError("Changed formulation")
        if not all(r[field] == cohort[k][field] for field in ("name", "inchikey")):
            raise ValueError("Changed identity")
        if chemistry:
            from rdkit import Chem
            from rdkit.Chem import Descriptors

            m = Chem.MolFromSmiles(r["canonicalSmiles"])
            if (
                Chem.MolToInchiKey(m) != r["inchikey"]
                or abs(Descriptors.MolWt(m) - float(r["mw"])) > 0.001
            ):
                raise ValueError("Review parent mass or structure")
        ref = exposure(r)
        if ref[1] in ids or (groups[k] and groups[k][0][0] != ref[0]):
            raise ValueError("Review repeated or inconsistent record")
        ids.add(ref[1])
        groups[k].append(ref)
    return previous, groups


def trials(data, ident, refs):
    steps = audit.windows(data)
    pg = {
        d: call
        for d, _, _, call in audit.windows([dict(x, outcome=x["pg"]) for x in data])
    }
    primary = []
    stress = []
    for ref in refs:
        primary.extend(resolve.include(steps, pg, ident, ref))
        kind, key, lo, hi, _ = ref
        stress.extend(
            resolve.include(steps, pg, ident, (kind, key, lo / 2, hi * 2, False))
        )
    return steps, primary, stress


def join(calls):
    return " | ".join(sorted(set(calls)))


def apply(row, data, refs):
    ident = {"name": row["name"], "key": row["key"]}
    steps, primary, stress = trials(data, ident, refs)
    calls = {entry["result"] for entry in primary}
    kind = refs[0][0]
    lo = min(r[2] for r in refs)
    hi = max(r[3] for r in refs)
    nlow = sum(r["dose"] <= lo for r in data)
    nhigh = sum(r["dose"] <= hi for r in data)
    result = BLANK
    if calls <= resolve.FAIL and kind == ESTIMATE:
        result = resolve.MISS
        priority = "assessed"
    elif calls <= {audit.NO, audit.ONE}:
        if lo == hi:
            priority = resolve.missing(steps, lo)
        elif nhigh == 0:
            priority = "all readings above range"
        elif nlow == nhigh == 1:
            priority = "one reading throughout range"
        else:
            priority = "no pair within range"
    else:
        raise ValueError(f"Review new result {ident} {calls}")
    fields = {
        "key": row["key"],
        "name": row["name"],
        "result": result,
        "source": kind,
        "peak_min": lo,
        "peak_max": hi,
        "levels_in_range": nlow if lo == hi else "",
        "possible_results": join(calls),
        "pg_possible_results": join(r["pg_result"] for r in primary),
        "priority": priority,
        "lowest": row["lowest"],
        "first_possible_pair": row["first_possible_pair"],
        "levels_at_min": nlow,
        "levels_at_max": nhigh,
        "stress_results": join(r["result"] for r in stress),
        "stress_pg": join(r["pg_result"] for r in stress),
        "sources": "|".join(r[1] for r in refs),
    }
    return fields, primary + stress


def growth_table(groups, archive):
    entries = audit.read(HERE / "growth.csv")
    if archive:
        if hashlib.sha256(archive.read_bytes()).hexdigest() != opportunities.SOURCE:
            raise ValueError("Wrong growth archive")
        with gzip.open(archive, "rt") as f:
            selected = [
                {k: v for k, v in r.items() if k != "THP1"}
                for r in csv.DictReader(f)
                if r["key"] in groups
            ]
        if selected != entries:
            raise ValueError("Growth extract changed")
    growth = defaultdict(list)
    for r in entries:
        if r["key"] not in groups:
            raise ValueError("Outside review")
        growth[r["key"]].append(r)
    return growth


def build(chemistry=False, archive=None):
    verify()
    previous, groups = records(chemistry)
    signals = resolve.profiles()
    growth = growth_table(groups, archive)
    lung = json.loads((resolve.BEFORE / "summary.json").read_text())["study"] == "copd"
    updated = []
    scenarios = []
    plans = []
    for k, refs in sorted(groups.items()):
        record, results = apply(previous[k], signals[k], refs)
        updated.append(record)
        scenarios.extend(results)
        if record["result"] == BLANK and record["levels_in_range"] != "":
            plans.append(opportunities.plan(record, signals[k], growth[k], lung))
    template = audit.read(OLD / "opportunities.csv")[0]
    return {
        "updates.csv": audit.dump(updated),
        "ranges.csv": audit.dump(scenarios),
        "opportunities.csv": audit.dump(plans, list(template)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--chemistry", action="store_true")
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    for name, source in build(args.chemistry, args.archive).items():
        path = HERE / name
        if args.check:
            if path.read_text() != source:
                raise ValueError(name)
        else:
            path.write_text(source)
    rows = audit.read(HERE / "updates.csv")
    print("New records", len(rows), Counter(r["priority"] for r in rows))
    print("Stress", Counter(r["stress_results"] for r in rows))

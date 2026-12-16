"""Select the same lab tests for every method without reading the RNA scores."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT.parent / "rounds/2026-12-15-products"
ROUND = ROOT.parent / "rounds/2026-12-16-repeat"
BOOK = ROOT / "repurpose"
MAIN = "10 µM"
JOINT = "10 and near 1 µM"
BLOOD = "Two in range"
SINGLE = "Two in range, one plate allowed"
QUESTIONS = [MAIN, JOINT, BLOOD, SINGLE]
BUDGET = 10
PG = ("ParticleGAN", "ParticleGAN repeat")
FREEZE = json.loads((BOOK / "freeze.json").read_text())
STUDY = FREEZE["study"]
LABEL = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}[STUDY]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path, keep=None):
    path = ROOT / path
    with (gzip.open if path.suffix == ".gz" else open)(
        path, mode="rt", encoding="utf-8", newline=""
    ) as f:
        rdr = csv.DictReader(f)
        if keep is None:
            return list(rdr)
        return [{col: r[col] for col in keep} for r in rdr]


def index(records, fields=("key",)):
    out = {}
    for r in records:
        k = tuple(r[f] for f in fields)
        if len(k) == 1:
            k = k[0]
        if k in out:
            raise ValueError("duplicate " + str(k))
        out[k] = r
    return out


def number(x):
    v = float(x)
    if not isfinite(v):
        raise ValueError(x)
    return v


def flag(x):
    if x is None:
        return ""
    return int(x)


def checkarg():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Rebuild the generated tables"
    )
    return not parser.parse_args().write


def store(path, data, check):
    path = HERE / path
    if check:
        if path.read_bytes() != data:
            raise ValueError("Changed file " + str(path))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)


def save(path, records, check, fields=None):
    s = io.StringIO()
    writer = csv.DictWriter(
        s, fieldnames=fields or list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
    store(path, s.getvalue().encode(), check)


def public(path, obj, check):
    store(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode(), check)


def ordered(ranks, method, pool):
    return sorted(pool, key=lambda k: (-number(ranks[k][method]), k))


def pick(ranks, methods, pool):
    if len(pool) < BUDGET:
        return {}
    return {m: ordered(ranks, m, pool)[:BUDGET] for m in methods}


def inputs():
    if FREEZE["release"] != "0.18.1" or FREEZE["picks_sha256"] != digest(
        PRIOR / "picks.json"
    ):
        raise ValueError("Changed source")
    for f, h in FREEZE["hashes"].items():
        if digest(BOOK / f) != h:
            raise ValueError(f)
    ranks = index(r for r in rows(BOOK / "rankings.csv") if r["role"] == "listed")
    universe = index(rows(BOOK / "universe.csv"))
    wider = index(rows("growth_transfer/families.csv"))
    original = json.loads((PRIOR / "picks.json").read_text())
    methods = list(original)
    if (
        len(methods) != 33
        or set(methods) != set(list(next(iter(ranks.values())))[4:])
        or original != pick(ranks, methods, ranks)
    ):
        raise ValueError("Changed ranking")
    if set(ranks) != {k for k, r in universe.items() if r["role"] == "listed"}:
        raise ValueError("Different test universe")
    for family in (universe, wider):
        if {family[k]["family"] for k in ranks} & {
            family[k]["family"] for k, r in universe.items() if r["role"] == "fit"
        }:
            raise ValueError("Family crosses split")
    for k, r in ranks.items():
        if (
            r["family"] != universe[k]["family"]
            or wider[k]["role"] != "listed"
            or not wider[k]["family"]
            or universe[k]["inchikey"] != wider[k]["inchikey"]
        ):
            raise ValueError("Changed test identity " + k)
    return ranks, wider, original


def inventory(ranks, wider):
    current = index(
        rows(
            "plasma_review/current.csv",
            ["key", "name", "free_peak_min_uM", "free_peak_max_uM", "gap"],
        )
    )
    material = index(rows("available_peaks/material.csv"), ("key", "pert_id"))
    allplates = defaultdict(set)
    held = set()
    for r in rows("quality/wells.csv.gz"):
        k = r["key"]
        if k not in ranks or r["qc_pass"] != "1":
            continue
        dose = number(r["pert_dose"])
        if not 0 < dose <= 10 or not r["rna_plate"]:
            raise ValueError("Missing level")
        key = k, dose
        mat = material[k, r["pert_id"]]
        if mat["expected"] != wider[k]["inchikey"]:
            raise ValueError("Different material " + k)
        if mat["decision"] not in ("consistent", "supported by earlier structure"):
            held.add(key)
        allplates[key].add(r["rna_plate"])
    usable = defaultdict(dict)
    for (k, d), s in allplates.items():
        if (k, d) not in held and current[k]["gap"] != "material":
            usable[k][d] = len(s)
    return current, allplates, held, usable


def in_range(counts, limit):
    if not limit or number(limit) <= 0:
        return ()
    high = max((v for v in counts if v <= number(limit)), default=None)
    if high is None:
        return ()
    low = max((v for v in counts if 2 * v <= high), default=None)
    return (high, low) if low is not None else ()


def choices(counts, limit):
    high = (10.0,) if counts.get(10, 0) >= 2 else ()
    lower = min(
        (v for v, n in counts.items() if n >= 2 and 0.8 <= v <= 1.25),
        key=lambda d: (max(d, 1 / d), d),
        default=None,
    )
    pair = in_range(counts, limit)
    return {
        MAIN: high,
        JOINT: (10.0, lower) if high and lower else (),
        BLOOD: pair if all(counts[v] >= 2 for v in pair) else (),
        SINGLE: pair,
    }


def lock(check):
    ranks, wider, original = inputs()
    current, allplates, held, usable = inventory(ranks, wider)
    summaries = []
    pools = {q: {} for q in QUESTIONS}
    for k, r in sorted(ranks.items()):
        m = current[k]
        counts = usable[k]
        n = len(allplates[k, 10])
        if r["name"] != m["name"] or not n:
            raise ValueError("Missing 10 µM or drug " + k)
        reason = (
            "material"
            if m["gap"] == "material" or (k, 10) in held
            else ("one plate" if n == 1 else "")
        )
        levels = choices(counts, m["free_peak_min_uM"])
        if bool(reason) == bool(levels[MAIN]):
            raise ValueError(k)
        record = {
            "key": k,
            "name": r["name"],
            "family": wider[k]["family"],
            "old_family": r["family"],
            "plates_at_10": n,
            "excluded_at_10": reason,
            "available_levels": len(counts),
            "free_min_uM": m["free_peak_min_uM"],
            "free_max_uM": m["free_peak_max_uM"],
        }
        for q, ds in levels.items():
            if ds:
                pools[q][k] = ds
            record[q] = "|".join(
                format(x, "g") if float(format(x, "g")) == x else str(x) for x in ds
            )
        summaries.append(record)
    save("eligible.csv", summaries, check)
    lists = {q: pick(ranks, original, a) for q, a in pools.items()}
    public("lists.json", lists, check)
    public(ROUND / "picks.json", lists[MAIN], check)
    public(
        ROUND / "round.json",
        {
            "title": f"{LABEL} · did the gene response repeat?",
            "endpoint": f"At 10 µM in {FREEZE['target_line']} after 24 hours, the first plate and the remaining plates together must each clear the gene threshold.",
            "design": f"Retrospective comparison of {len(pools[MAIN])} medicines with at least two usable plates. Frozen scores from the listed-drug search. Repeats in the same lab do not establish benefit in people.",
            "source": "research/treatment/shared_tests/PLAN.md",
        },
        check,
    )
    print(STUDY, {q: len(u) for q, u in pools.items()})
    return ranks, wider, original, pools, lists


if __name__ == "__main__":
    lock(checkarg())

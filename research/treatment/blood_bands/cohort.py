"""Map exact observations to their own exposure limits. No outcome scores here."""

import argparse
import hashlib
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT / "close_calls"))
import selective
from catalog import STUDY, inventory, read

FULL = ["Primary", "Exact", "Any fraction", "Upper half", "Highest", "Stable"]
BOTH = ["Primary", "New"]
SCOPES = [
    *FULL,
    "New",
    "Four plates",
    "Positions changed",
    "Projects changed",
    "Matched",
    "New matched",
]


def local(file):
    return read("blood_bands/" + file)


def save(file, t, check=False):
    selective.save(HERE / file, t, check)


def digest(f):
    return hashlib.sha256((HERE / f).read_bytes()).hexdigest()


def source():
    cur = read(
        "parent_levels/current.csv",
        ["key", "name", "free_peak_min_uM", "free_peak_max_uM", "result"],
    )
    b = read(
        "growth_transfer/families.csv", ["key", "family", "inchikey", "role"]
    ).merge(cur, on="key", validate="1:1")
    if len(b) != len(cur) or b.inchikey.duplicated().any() or b.family.eq("").any():
        raise ValueError("Panel changed")
    b["fold"] = -1
    m = inventory(b, False)
    anchors = read("individual_wells/levels.csv.gz", ["key", "pert_dose", "anchor"])
    x = m[m.clear & m.fit & m.controls.ge(4)].merge(
        anchors, on=["key", "pert_dose"], validate="m:1"
    )
    for k, w in [("peak", "free_peak_min_uM"), ("max_peak", "free_peak_max_uM")]:
        x[k] = x.key.map(b.set_index("key")[w]).astype(float)
    x["fraction"] = x.pert_dose / x.peak
    x["min_fraction"] = x.pert_dose / x.max_peak
    if (
        not (
            x.fraction.gt(0)
            & x.fraction.le(1)
            & x.min_fraction.gt(0)
            & x.min_fraction.le(x.fraction)
        ).all()
        or x.anchor.eq("").any()
    ):
        raise ValueError("Peaks")
    return (
        b,
        m,
        x.sort_values(
            ["key", "cell", "pert_dose", "rank", "rna_plate"], ignore_index=True
        ),
    )


def shape(b, m, x):
    rows = []
    for (key, cell, d), z in x.groupby(["key", "cell", "pert_dose"]):
        r = z.iloc[0]
        if z.positions.str.contains("[|]").any():
            raise ValueError("Expected one position")
        rows.append(
            {
                "key": key,
                "name": b.loc[b.key.eq(key), "name"].item(),
                "cell": cell,
                "dose": d,
                "family": r.family,
                "growth_level": float(r.anchor),
                "peak": r.peak,
                "max_peak": r.max_peak,
                "fraction": r.fraction,
                "min_fraction": r.min_fraction,
                "plates": len(z),
                "projects": z.project.nunique(),
                "positions": z.positions.nunique(),
                "sources": "|".join(z.rna_plate),
                "places": "|".join(z.positions),
                "groups": "|".join(z.project),
            }
        )
    units = pd.DataFrame(rows)
    units.insert(0, "uid", units.index)
    return units


def in_band(a, b, low):
    return min(a, b) >= low and max(a, b) <= 2 * min(a, b)


def choices(a, b):
    x = a.fraction
    y = b.fraction
    tags = ["Highest"]
    if a.dose == b.dose:
        tags.append("Exact")
    if in_band(x, y, 0):
        tags.append("Any fraction")
        if in_band(x, y, 0.25):
            tags.append("Primary")
            if in_band(a.min_fraction, b.min_fraction, 0.25):
                tags.append("Stable")
            if in_band(x, y, 0.5):
                tags.append("Upper half")
    return tags


def first(a, b):
    aa = a.sources.split("|")
    bb = b.sources.split("|")
    # First distinct pair within a drug, then the next combination if crossed.
    # Never move a repeat reading to the source side to rescue eligibility.
    for (i, j), (k, l) in product(
        combinations(range(len(aa)), 2), combinations(range(len(bb)), 2)
    ):
        if not {aa[i], bb[k]} & {aa[j], bb[l]}:
            return i, j, k, l
    return None


def pair(a, b, ix, variant=0):
    i, j, k, l = ix
    if variant & 1:
        i, j = j, i
    if variant & 2:
        k, l = l, k
    out = {
        "left": a.key,
        "right": b.key,
        "left_family": a.family,
        "right_family": b.family,
        "cell": a.cell,
        "uid1": a.uid,
        "uid2": b.uid,
        "d1": a.dose,
        "d2": b.dose,
        "f1": a.fraction,
        "f2": b.fraction,
        "swap": variant,
    }
    moved = True
    diff = True
    for n, (u, z, v) in enumerate([(a, i, j), (b, k, l)], 1):
        src = u.sources.split("|")
        pos = u.places.split("|")
        pr = u.groups.split("|")
        moved &= pos[z] != pos[v]
        diff &= pr[z] != pr[v]
        out[f"s{n}"] = src[z]
        out[f"t{n}"] = src[v]
        out[f"move{n}"] = pos[z] != pos[v]
    if {out["s1"], out["s2"]} & {out["t1"], out["t2"]}:
        return None
    out.update(
        moved=moved,
        different=diff,
        four=out["s1"] != out["s2"] and out["t1"] != out["t2"],
    )
    return out


def comparisons(units):
    eligible = units[units.plates.ge(2)]
    by = {k: list(t.itertuples()) for k, t in eligible.groupby("key")}
    out = []
    count = Counter()
    for key, other in combinations(sorted(by), 2):
        count["possible"] += 1
        if by[key][0].family == by[other][0].family:
            count["same family"] += 1
            continue
        best = {}
        shared = False
        for a, b in product(by[key], by[other]):
            if a.cell != b.cell:
                continue
            shared = True
            tags = choices(a, b)
            score = (
                -min(a.fraction, b.fraction),
                max(a.fraction, b.fraction) / min(a.fraction, b.fraction),
                a.cell,
                -a.dose,
                -b.dose,
            )
            if all(tag in best and best[tag][0] <= score for tag in tags):
                continue
            ix = first(a, b)
            if ix is None:
                continue
            for tag in tags:
                if tag not in best or best[tag][0] > score:
                    best[tag] = (score, a, b, ix)
        if not shared:
            count["no same cells"] += 1
        elif not best:
            count["plate conflict"] += 1
        for label in FULL:
            if label not in best:
                continue
            count[label] += 1
            _, a, b, ix = best[label]
            for mode in range(4) if label == "Primary" else [0]:
                c = pair(a, b, ix, mode)
                if c is None:
                    continue
                out.append(dict(set=label, new="Exact" not in best, **c))
    return pd.DataFrame(out), count


def book(b, m, x, u, cmp):
    checked = cmp[cmp.swap.eq(0)]
    info = b[["key", "name", "family", "role", "result"]].copy()
    counts = {
        "any usable well": m,
        "within blood": m[m.fit],
        "also growth": m[m.fit & m.clear],
        "also controls": x,
        "also repeats": u[u.plates.ge(2)],
        "in upper band": u[u.plates.ge(2) & u.fraction.ge(0.25)],
    }
    for col, t in counts.items():
        info[col] = info.key.isin(t.key)
    for label in FULL + ["New"]:
        t = (
            checked[checked.set.eq(label)]
            if label != "New"
            else checked[checked.set.eq("Primary") & checked.new]
        )
        info[label] = info.key.isin(set(t.left) | set(t.right))
    return info


def prepare(check=False):
    b, m, x = source()
    u = shape(b, m, x)
    p, n = comparisons(u)
    f = book(b, m, x, u, p)
    save("coverage.csv", f, check)
    save("measurements.csv", u, check)
    save("pairs.csv.gz", p, check)
    save("counts.json", dict(n), check)
    print(STUDY, n, dict(f.iloc[:, 5:].sum().astype(int)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    prepare(parser.parse_args().check)

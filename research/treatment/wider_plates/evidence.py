"""Join frozen thresholds, measurements and blood limits without imputing outcomes."""

import csv
import gzip
import hashlib
import io
import math
import sys
from collections import Counter, defaultdict

from selection import HERE, ROOT, e

sys.path.insert(0, str(ROOT / "other_exposures"))
import windows as previous
from eligibility import flag, index, number

__all__ = ["CELL", "audit", "dataset", "previous", "read", "save"]

OLD = "both"
NEW = "left_only"
NO = "right_only"
CELL = e.STUDY


def read(name, fields=None):
    return e.rows(HERE / name, fields)


def save(name, items, check, columns=None):
    stream = io.StringIO()
    tab = csv.DictWriter(
        stream, fieldnames=columns or list(items[0]), lineterminator="\n"
    )
    tab.writeheader()
    for row in items:
        tab.writerow({k: flag(v) if isinstance(v, bool) else v for k, v in row.items()})
    raw = stream.getvalue().encode()
    file = HERE / name
    if check:
        loaded = file.read_bytes()
        if file.suffix == ".gz":
            loaded = gzip.decompress(loaded)
        if loaded != raw:
            raise ValueError(file)
    else:
        file.write_bytes(gzip.compress(raw, mtime=0) if file.suffix == ".gz" else raw)


def dataset():
    src = index(
        r for r in e.rows("extended/enrolled.csv") if r["group"] in {"history", "other"}
    )
    if len(src) != {"copd": 4034, "osteo": 930, "alz": 1390}[CELL] or len(
        {r["inchikey"] for r in src.values()}
    ) != len(src):
        raise ValueError("Roster")
    for k, row in src.items():
        if (
            row["peak"] != (row["peak_1"] or row["peak_2"])
            or row["listing"]
            or (row["group"] == "history") != (row["stage"] == "APPROVAL")
        ):
            raise ValueError(k)
    calibrate = index(
        x
        for x in e.rows("individual_wells/levels.csv.gz")
        if x["role"] == "development"
    )
    if not calibrate.keys() <= src.keys():
        raise ValueError("calibration")
    cut = {
        r["view"]: number(r["cutoff"]) for r in e.rows("individual_wells/cutoffs.csv")
    }
    return src, calibrate, cut


def optional(x):
    return number(x) if x != "" else None


def integer(x):
    v = number(x)
    if v < 0 or int(v) != v:
        raise ValueError(x)
    return int(v)


def fold(x, y):
    return max(x / y, y / x)


def grow(k, d, panel):
    anchors = panel.get(k, {})
    eligible = [a for a in anchors if fold(d, a) <= 2]
    if not eligible:
        return None, "unknown"
    a = min(eligible, key=lambda value: (fold(value, d), value))
    x = anchors[a]
    if not x["panel"] and integer(x["lines"]) < 100 and not x["A549"]:
        return a, "unknown"
    if integer(x["lines"]) < 100:
        raise ValueError("Panel too small")
    vals = [number(x["panel"])]
    if CELL == "copd":
        vals.append(optional(x["A549"]))
    result = (
        "warning"
        if any(v is not None and v < 0.8 for v in vals)
        else "unknown"
        if None in vals
        else "clear"
    )
    return a, result


def matches(a, b):
    if None in (a, b):
        return a == b
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-13)


def directions(x):
    if CELL == "alz":
        return None
    if CELL == "copd":
        yes = integer(x["positive"]) >= 5 and number(x["median"]) > 0.05
    else:
        yes = number(x["external"]) > 0.05
    if str(yes) != x["consistent"]:
        raise ValueError("Second direction")
    return yes


def audit():
    src, calibrate, cuts = dataset()
    materials = index(read("materials.csv.gz"), ("key", "pert_id"))
    hold = set()
    qc = Counter()
    distinct = defaultdict(set)
    sizes = Counter()
    plates = defaultdict(list)
    for r in read(
        "wells.csv.gz",
        ["key", "pert_id", "qc_pass", "pert_dose", "rna_plate", "rna_well"],
    ):
        k = r["key"]
        card = materials[k, r["pert_id"]]
        if card["original"] != src[k]["inchikey"]:
            raise ValueError("Identity")
        val = k, number(r["pert_dose"])
        sizes[val] += 1
        if r["qc_pass"] != "1":
            continue
        if card["decision"] not in {"consistent", "supported by earlier structure"}:
            hold.add(val)
        id = (*val, r["rna_plate"])
        qc[id] += 1
        distinct[id].add(r["rna_well"])
    for r in read("plates.csv.gz"):
        k, d, p = r["key"], number(r["pert_dose"]), r["rna_plate"]
        if integer(r["detections"]) != qc.pop((k, d, p)) or integer(r["wells"]) != len(
            distinct[k, d, p]
        ):
            raise ValueError("N")
        if (
            r["rank"]
            != hashlib.sha256(("well-review-20261216|" + p).encode()).hexdigest()
        ):
            raise ValueError("Plate order")
        plates[k, d].append(r)
    if qc:
        raise ValueError("Missing measurements")
    anchors = defaultdict(dict)
    for x in read("growth.csv.gz"):
        key = x["key"]
        a = number(x["anchor"])
        if (
            a in anchors[key]
            or x["identity"] != "full"
            or x["screen"] != "PRISM secondary"
        ):
            raise ValueError("Growth")
        anchors[key][a] = x
    levels = defaultdict(dict)
    held = Counter()
    old = Counter()
    extra = Counter()
    for r in read("levels.csv.gz"):
        k = r["key"]
        d = number(r["pert_dose"])
        point = k, d
        if k not in src or not 0 < d <= 10 or point not in sizes:
            raise ValueError("Dose")
        if r["availability"] in {OLD, NO}:
            old[k] += 1
        if r["availability"] == NO:
            if point in plates:
                raise ValueError("Missing")
            continue
        if r["availability"] not in {OLD, NEW} or (r["availability"] == NEW) != (
            r["score"] == ""
        ):
            raise ValueError("availability")
        if (integer(r["held"]) == 1) != (point in hold):
            raise ValueError("Material")
        ps = sorted(plates.pop(point), key=lambda r: r["rank"])
        n = len(ps)
        if integer(r["plates"]) != n or integer(r["wells"]) != sum(
            integer(p["wells"]) for p in ps
        ):
            raise ValueError("plate count")
        a, g = grow(k, d, anchors)
        if not matches(a, optional(r["anchor"])) or r["growth"] != g:
            raise ValueError(("Growth match", k, d, a, r["anchor"]))
        if point in hold:
            held[k] += 1
            continue
        if r["availability"] == NEW:
            extra[k] += 1
        if (
            d == 10
            and k in calibrate
            and any(
                not matches(number(r[t]), number(calibrate[k][t]))
                for t in [
                    "direct",
                    "separate",
                    "first",
                    "first_pg",
                    "later_direct",
                    "later_separate",
                ]
                if r[t] != ""
            )
        ):
            raise ValueError("original score drift " + k)
        rec = {
            "n": n,
            "dose": d,
            "added": r["availability"] == NEW,
            "growth": g,
            "anchor": a,
            "panel": optional(r["panel"]),
            "lung": optional(r["A549"]),
            "second": directions(r),
            "old": None if r["score"] == "" else number(r["score"]) > cuts["score"],
        }
        for col, prefix, suffix in [("direct", "", ""), ("separate", "pg_", "_pg")]:
            c = cuts[col]
            m = number(r[col])
            required = min(number(p[col]) for p in ps)
            f = number(ps[0][col])
            y = optional(r["later_" + col])
            adjusted = [optional(p["adjusted_" + col]) for p in ps]
            if not matches(required, number(r["min_" + col])) or not matches(
                f, number(r["first" + suffix])
            ):
                raise ValueError("First plate")
            if (n == 1) != (y is None) or (
                n == 2 and not matches(y, number(ps[-1][col]))
            ):
                raise ValueError("Other plates")
            if (None in adjusted) != (r["min_adjusted" + suffix] == "") or (
                None in adjusted
            ) != (r["adjusted_" + col] == ""):
                raise ValueError("Solvent")
            adj = (
                None
                if None in adjusted
                else min(adjusted + [number(r["adjusted_" + col])]) > c
            )
            rec.update(
                {
                    prefix + "score": m,
                    prefix + "weakest": required,
                    prefix + "first": f > c,
                    prefix + "others": None if y is None else y > c,
                    prefix + "average": m > c,
                    prefix + "split": None if n == 1 else min(f, y) > c,
                    prefix + "repeat": None if n == 1 else min(required, m) > c,
                    prefix + "adjusted": adj if n >= 2 else None,
                    prefix + "plates_passing": sum(number(p[col]) > c for p in ps),
                }
            )
        if d in levels[k]:
            raise ValueError("duplicate level")
        levels[k][d] = rec
    if plates or any(old[k] != int(src[k]["levels"]) for k in src):
        raise ValueError("coverage")
    return src, calibrate, cuts, levels, held, extra

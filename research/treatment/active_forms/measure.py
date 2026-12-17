"""Compare the circulating product only with measurements for that same chemical."""

import argparse
import json
import math
from bisect import bisect_right
from collections import defaultdict

from forms import HERE, read, save

UNITS = {"ug/mL": 1000, "ng/mL": 1, "pg/mL": 0.001, "mg/L": 1000, "ug/L": 1}
VALID = {"consistent", "supported by earlier structure"}
GAP = "Too little data"


def amount(row, value):
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError("invalid measurement")
    u = row["unit"]
    if u == "uM":
        return v
    if u == "nM":
        return v / 1000
    return v * UNITS[u] / float(row["mass"])


def scale(row):
    if row["method"] == "missing":
        return {
            "total_min": "",
            "total_max": "",
            "free_min": "",
            "free_max": "",
            "usable": 0,
        }
    lo = amount(row, row["low"])
    hi = amount(row, row["high"])
    if not 0 < lo <= hi:
        raise ValueError(row["code"])
    a = b = ""
    if row["free_min_pct"] != "":
        a = lo * float(row["free_min_pct"]) / 100
        b = hi * float(row["free_max_pct"]) / 100
        if not 0 <= a <= b <= hi * (1 + 1e-14):
            raise ValueError("binding")
    return {
        "total_min": lo,
        "total_max": hi,
        "free_min": a,
        "free_max": b,
        "usable": int(row["method"] == "peak" and a != "" and a > 0),
    }


def products():
    meds = {r["key"]: r for r in read("../parent_levels/current.csv")}
    src = defaultdict(list)
    for r in read("sources.csv"):
        src[r["name"]].append(r)
    pairs = {}
    for link in read("links.csv"):
        if link["match"] != "exact":
            continue
        k = link["key"]
        if k in pairs and link["lab_key"] != pairs[k]["lab_key"]:
            raise ValueError("multiple distinct products")
        pairs[k] = link
        if link["name"] != meds[k]["name"] or link["lab_key"] == k:
            raise ValueError(k)
    eligible = defaultdict(list)
    for r in read("../available_peaks/material.csv") + read(
        "../wider_plates/materials.csv.gz"
    ):
        eligible[r["key"]].append(r["decision"])
    out = []
    for k, z in pairs.items():
        g = src[z["name"]]
        m = eligible[z["lab_key"]]
        if len({(v["product"], v["mass"]) for v in g}) != 1 or not m or set(m) - VALID:
            raise ValueError(k)
        for r in g:
            out.append(
                dict(
                    code=r["code"],
                    key=k,
                    name=z["name"],
                    lab_key=z["lab_key"],
                    product=r["product"],
                    listed=int(z["listed"]),
                    identity="|".join(sorted(set(m))),
                    old=meds[k]["result"],
                    method=r["method"],
                    **scale(r),
                )
            )
    return meds, out


def readings(keys):
    cuts = {
        r["view"]: float(r["cutoff"]) for r in read("../individual_wells/cutoffs.csv")
    }
    if (
        cuts["score"]
        != json.loads((HERE / "../extended/summary.json").read_text())["threshold"]
    ):
        raise ValueError("threshold")
    data = defaultdict(dict)

    def samples(path):
        return [r for r in read("../" + path + ".csv.gz") if r["key"] in keys]

    def unit(x):
        return x["key"], float(x["pert_dose"])

    physical = {}
    for group in ("individual_wells", "wider_plates"):
        for z in samples(group + "/plates"):
            k = (*unit(z), z["rna_plate"])
            if k in physical:
                raise ValueError(k)
            physical[k] = z
    by_level = defaultdict(list)
    for (k, v, _), row in physical.items():
        by_level[k, v].append(row)
    levels = []
    for group in ("individual_wells", "wider_plates"):
        levels.extend(samples(group + "/levels"))
    concentrations = {unit(r): r for r in samples("extended/concentrations")}

    def record(z, view, ma, mb, growth, plates):
        k, d = unit(z)
        key = (k, view)
        x = float(z["direct"])
        y = float(z["separate"])
        if (
            d in data[key]
            or not 0 < d <= 10
            or not all(math.isfinite(t) for t in (x, y, ma, mb))
        ):
            raise ValueError(k)
        a = [float(t["direct"]) for t in plates]
        b = [float(t["separate"]) for t in plates]
        if growth not in {"clear", "warning", "unknown"}:
            raise ValueError((k, d, growth))
        data[key][d] = {
            "lab_key": k,
            "view": view,
            "dose": d,
            "growth": growth,
            "direct": x,
            "particle": y,
            "threshold": ma,
            "pg_threshold": mb,
            "hit": int(x > ma),
            "pg_hit": int(y > mb),
            "plates": len(plates) if view == "plates" else "",
            "min_direct": min(a, default=""),
            "max_direct": max(a, default=""),
            "min_pg": min(b, default=""),
            "max_pg": max(b, default=""),
        }

    for z in samples("extended/signals"):
        q = concentrations.pop(unit(z))
        if float(q["score"]) != float(z["direct"]) or (
            float(q["score"]) > cuts["score"]
        ) != (q["outcome"] == "pass"):
            raise ValueError(unit(z))
        record(z, "profile", cuts["score"], cuts["score"], q["growth"], [])
    for z in levels:
        ps = by_level.pop(unit(z))
        if len(ps) != int(z["plates"]) or not ps:
            raise ValueError(unit(z))
        record(z, "plates", cuts["direct"], cuts["separate"], z["growth"], ps)
    if by_level or concentrations:
        raise ValueError("unmatched levels")
    return data


def pair(levels, peak):
    x = sorted(levels)
    i = bisect_right(x, peak) - 1
    if i < 0:
        return ("", "")
    high = x[i]
    j = bisect_right(x, high / 2) - 1
    return (high, x[j] if j >= 0 else "")


def menu(levels, lower, upper):
    if upper < lower:
        raise ValueError((lower, upper))
    pts = [lower, *sorted(t for t in levels if lower < t <= upper)]
    return [(v, pair(levels, v)) for v in pts]


def assessment(levels, selected):
    hi, lo = selected
    base = {
        "high": hi,
        "low": lo,
        "growth": "",
        "gene": "",
        "particle": "",
        "repeat": "",
        "repeat_pg": "",
    }
    if lo == "":
        return base
    p = [levels[hi], levels[lo]]

    def held(k, c, suffix):
        if any(z["plates"] == "" or z["plates"] < 2 for z in p):
            return ""
        if all(z[k] > z[c] and z["min_" + suffix] > z[c] for z in p):
            return "signal"
        if any(z[k] <= z[c] and z["max_" + suffix] <= z[c] for z in p):
            return "miss"
        return "split"

    g = {z["growth"] for z in p}
    return {
        "high": hi,
        "low": lo,
        "growth": "warning"
        if "warning" in g
        else "unknown"
        if "unknown" in g
        else "clear",
        "gene": int(all(z["hit"] for z in p)),
        "particle": int(all(z["pg_hit"] for z in p)),
        "repeat": held("direct", "threshold", "direct"),
        "repeat_pg": held("particle", "pg_threshold", "pg"),
    }


def run(verify):
    meds, entries = products()
    keys = {r["lab_key"] for r in entries}
    data = readings(keys)
    save(
        "levels.csv",
        [r for _, q in sorted(data.items()) for _, r in sorted(q.items())],
        verify,
    )
    counts = []
    details = []
    windows = []
    for (k, view), levels in sorted(data.items()):
        for v, sel in menu(levels, 0, 10):
            windows.append(
                dict(lab_key=k, view=view, from_uM=v, **assessment(levels, sel))
            )
    for r in entries:
        a = dict(r)
        for view in ("profile", "plates"):
            levels = data[r["lab_key"], view]
            if not levels:
                raise ValueError((r["lab_key"], view))
            spans = []
            for src in ("free", "total"):
                if r[src + "_min"] == "":
                    continue
                for v, sel in menu(levels, r[src + "_min"], r[src + "_max"]):
                    t = assessment(levels, sel)
                    details.append(
                        dict(
                            code=r["code"],
                            key=r["key"],
                            name=r["name"],
                            product=r["product"],
                            lab_key=r["lab_key"],
                            view=view,
                            kind=src,
                            from_uM=v,
                            **t,
                        )
                    )
                    if src == "free" and r["usable"]:
                        spans.append(t)
            done = bool(spans) and all(x["low"] != "" for x in spans)
            full = done and all(x["repeat"] != "" for x in spans)
            for col, value in {
                "lowest": min(levels),
                "levels": len(levels),
                "pairs": sum(t["low"] != "" for t in spans),
                "choices": len(spans),
                "complete": int(done),
                "any_gene": int(any(t["gene"] == 1 for t in spans)),
                "any_pg": int(any(t["particle"] == 1 for t in spans)),
                "strict": int(full),
                "miss": int(done and all(x["gene"] == 0 for x in spans)),
                "pg_miss": int(done and all(x["particle"] == 0 for x in spans)),
                "repeat_miss": int(full and all(x["repeat"] == "miss" for x in spans)),
                "repeat_pg_miss": int(
                    full and all(x["repeat_pg"] == "miss" for x in spans)
                ),
            }.items():
                a[view + "_" + col] = value
        counts.append(a)
    save("windows.csv", windows, verify)
    save("samples.csv", counts, verify)
    save("selected.csv", details, verify)
    print(
        len(keys),
        "unique products",
        len(entries),
        "source groups",
        len(details),
        "selections",
    )
    return meds, counts, details, windows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

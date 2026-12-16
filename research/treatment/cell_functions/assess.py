"""Recheck the original classifications, concentrations, and growth observations."""

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations, pairwise

from catalogue import BASE, emit, read
from design import e


def limits_of_comparison(a, b, labels):
    from models import bounds

    return bounds(a, b, labels)


YES = "warning"
NO = "no warning"
UNK = "unknown"
LABEL = "Submitted call"
ONE = "Near 1 µM"
TEN = "Near 10 µM"
PAIR = "Adjacent levels"
ALL = "Any level"
IN = "Adjacent in range"
METHODS = [LABEL, ONE, TEN, ALL, PAIR, IN]


def num(x):
    return float(x) if x != "" and x is not None else None


def yn(v):
    return UNK if v is None else YES if v else NO


def limits():
    now = e.index(read("../parent_levels/current.csv"))
    revised = e.index(read("../active_parent/decisions.csv"))
    out = {}
    for k, r in now.items():
        if k in revised:
            q = revised[k]
            out[k] = (num(q["min_free"]), num(q["max_free"]), "reviewed")
        else:
            out[k] = (num(r["free_peak_min_uM"]), num(r["free_peak_max_uM"]), "earlier")
    return now, out


def ratio(a, b):
    return max(a / b, b / a)


def health(row, blanks=False):
    if row is None or row["excluded"] == "1" or (not blanks and row["excluded"] == ""):
        return UNK
    return yn(float(row["percent"]) < 80)


def nearby(seq, target, fold=1.25):
    if target is None or target <= 0:
        return None
    p = min(
        seq,
        key=lambda r: (ratio(float(r["level_uM"]), target), float(r["level_uM"])),
        default=None,
    )
    return p if p and ratio(float(p["level_uM"]), target) <= fold else None


def merge(calls):
    vals = set(calls)
    return vals.pop() if len(vals) == 1 else UNK


def any_low(seq, limit=math.inf, pair=False, blank=False):
    if not limit or limit <= 0:
        return UNK
    ok = [r for r in seq if float(r["level_uM"]) <= limit]
    if pair:
        values = []
        for a, b in pairwise(ok):
            if float(b["level_uM"]) < 2 * float(a["level_uM"]):
                continue
            tests = (health(a, blank), health(b, blank))
            values.append(NO if NO in tests else UNK if UNK in tests else YES)
    else:
        values = [health(p, blank) for p in ok]
    if YES in values:
        return YES
    if not values or UNK in values:
        return UNK
    return NO


def calls(row, seq, lo, hi):
    def near(u):
        return health(nearby(seq, u))

    return {
        LABEL: {"Inactive": NO, "Active": YES}.get(row["call"], UNK),
        ONE: near(1),
        TEN: near(10),
        ALL: any_low(seq),
        PAIR: any_low(seq, pair=True),
        IN: any_low(seq, lo, True),
        "Any in range": any_low(seq, lo),
        "Permissive pair": any_low(seq, hi, True),
        "Blank flags allowed": any_low(seq, pair=True, blank=True),
    }


def grouped(rows, field):
    d = defaultdict(list)
    for r in rows:
        d[r[field]].append(r)
    return d


def with_dose(row):
    typ = row["endpoint"]
    value = num(row["value"])
    u = num(row["level_uM"])
    origin = "test concentration" if u else ""
    if not u and value is not None and typ in ("IC50", "IC20", "EC50"):
        if row["units"] == "nM":
            u = value / 1000
            origin = "response concentration"
        elif (
            row["units"] in ("ug ml-1", "ug.mL-1")
            and row["material"] == row["parent"]
            and num(row["parent_mass"])
        ):
            u = value * 1000 / num(row["parent_mass"])
            origin = "mass as parent"
    return u, origin


def assessment(r, exposure):
    u, origin = with_dose(r)
    small, big, src = exposure.get(r["key"], (None, None, ""))
    status = "no comparison"
    if r["hold"] == "1":
        status = "identity unresolved"
    elif u and big is not None:
        if r["relation"] in ("<", "<=") and origin != "test concentration":
            status = "upper bound"
        elif u > big:
            status = "above estimates"
        elif r["relation"] in (">", ">=") and origin != "test concentration":
            status = "lower bound"
        elif small is not None and u <= small:
            status = "within estimates"
        else:
            status = "some estimates"
    return dict(
        **r,
        comparison_uM=u,
        kind=origin,
        peak_source=src,
        minimum_free=small,
        maximum_free=big,
        exposure_check=status,
    )


def samples():
    now, exposure = limits()
    meta = e.index(read("submissions.csv"), ("sid",))
    m = e.index(read("materials.csv"), ("sid",))
    doses = grouped(read("series.csv.gz"), "sid")
    if len(meta) != 461 or set(meta) != set(doses) or not set(m) <= set(meta):
        raise ValueError("coverage mismatch")
    data = []
    for sid, s in meta.items():
        seq = doses[sid]
        if list(range(1, 12)) != [int(r["index"]) for r in seq] or any(
            float(a["level_uM"]) >= float(b["level_uM"]) for a, b in pairwise(seq)
        ):
            raise ValueError("order")
        lo, hi, source = exposure.get(s["key"], (None, None, ""))
        valid = [float(x["percent"]) for x in seq if health(x) != UNK]
        data.append(
            dict(
                sid=sid,
                archive=s["archive"],
                key=s["key"],
                name=m[sid]["name"] if sid in m else "",
                status=s["status"],
                listed=int(s["key"] in now),
                ranked=m[sid]["ranked"] if sid in m else 0,
                missing=int(
                    s["key"] in now and now[s["key"]]["result"] == "Too little data"
                ),
                peak_source=source,
                low_peak=lo,
                high_peak=hi,
                reported=s["call"],
                usable=len(valid),
                minimum=min(valid, default=None),
                **calls(s, seq, lo, hi),
            )
        )
    return now, exposure, data, doses


def consensus(data, allowed):
    valid = [x for x in data if x["status"] in allowed]
    out = []
    for key, rows in sorted(grouped(valid, "key").items()):
        first = rows[0]
        info = {
            x: first[x]
            for x in (
                "key",
                "name",
                "listed",
                "ranked",
                "missing",
                "peak_source",
                "low_peak",
                "high_peak",
            )
        }
        out.append(
            dict(
                **info,
                substances=len(rows),
                ids="|".join(r["sid"] for r in rows),
                absent=int(all(r["archive"] == "missing" for r in rows)),
                no_verified_copy=int(all(r["archive"] != "same" for r in rows)),
                **{
                    k: merge(r[k] for r in rows)
                    for k in [
                        *METHODS,
                        "Any in range",
                        "Permissive pair",
                        "Blank flags allowed",
                    ]
                },
            )
        )
    return out


def compare_predictions(summary, frozen):
    method = []
    paired = []
    for pool, lists in frozen.items():
        keys = lists["pool"]
        choices = lists["lists"]
        medicines = e.index(
            [r for r in summary if r["pool"] == pool and int(r["ranked"])]
        )
        if (
            sorted(medicines) != keys
            or {k for lst in choices.values() for k in lst} - set(keys)
            or len(choices) != (33 if len(keys) >= 20 else 0)
        ):
            raise ValueError("different test drugs")
        for label in METHODS:
            known = {
                k: int(r[label] == YES) for k, r in medicines.items() if r[label] != UNK
            }
            for name, arm in choices.items():
                if len(set(arm)) != 10:
                    raise ValueError("wrong budget")
                y = sum(known.get(k, 0) for k in arm)
                missing = sum(k not in known for k in arm)
                method.append(
                    {
                        "pool": pool,
                        "outcome": label,
                        "model": name,
                        "n": len(keys),
                        "known": len(known),
                        "observed": sum(known.values()),
                        "chosen": 10,
                        "warnings": y,
                        "no_warning": 10 - y - missing,
                        "unknown": missing,
                        "max_warnings": y + missing,
                        "names": "|".join(
                            medicines[k]["name"] for k in arm if known.get(k, 0)
                        ),
                    }
                )
            for a, b in combinations(choices, 2):
                aa, bb = choices[a], choices[b]
                low, high = limits_of_comparison(aa, bb, known)
                paired.append(
                    {
                        "pool": pool,
                        "outcome": label,
                        "first": a,
                        "second": b,
                        "shared": len(set(aa) & set(bb)),
                        "min_difference": low,
                        "max_difference": high,
                    }
                )
    return method, paired


def checks(data, doses):
    plans = e.index(read("../active_parent/plans.csv"))
    links = grouped(read("../growth_panels/prism.csv"), "key")
    pairs = []
    proposed = []
    for r in data:
        if r["status"] != "exact" or not r["listed"]:
            continue
        key = r["key"]
        seq = doses[r["sid"]]
        meta = {
            k: r[k]
            for k in (
                "key",
                "name",
                "sid",
                "archive",
                "missing",
                "low_peak",
                "high_peak",
            )
        }
        if key in plans:
            s = plans[key]
            retained = s["after"] in ("unchanged", "change pair")
            for label in ("low", "high"):
                target = (
                    num(s["new_" + label]) if retained else num(s["fixed_" + label])
                )
                hit = nearby(seq, target)
                proposed.append(
                    dict(
                        **meta,
                        after=s["after"],
                        retained=int(retained),
                        side=label,
                        target=target,
                        matched=hit["level_uM"] if hit else "",
                        percent=hit["percent"] if hit else "",
                        excluded=hit["excluded"] if hit else "",
                        result=health(hit),
                    )
                )
        for a in links[key]:
            median = num(a["panel"])
            if median is None:
                continue
            for fold in (1.25, 2):
                target = float(a["anchor"])
                high = float(a["high"])
                hit = nearby(seq, target, fold)
                shared = float(hit["level_uM"]) if hit else None
                pairs.append(
                    dict(
                        **meta,
                        max_ratio=fold,
                        prism_anchor=target,
                        actual_min=a["low"],
                        actual_max=high,
                        lines=a["lines"],
                        prism_percent=median * 100,
                        prism=yn(median < 0.8),
                        matched=shared,
                        index=hit["index"] if hit else "",
                        percent=hit["percent"] if hit else "",
                        excluded=hit["excluded"] if hit else "",
                        cell=health(hit),
                        within=int(
                            shared is not None
                            and r["low_peak"] is not None
                            and max(target, high, shared) <= r["low_peak"]
                        ),
                    )
                )
    return proposed, pairs


def run(check):
    plan = json.loads((BASE / "frozen.json").read_text())
    for path, item in (
        ("materials.csv", "materials"),
        ("selected.csv", "selected"),
        ("DECISIONS.md", "plan"),
    ):
        if e.digest(BASE / path) != plan[item]:
            raise ValueError("freeze")
    _now, exposure, data, doses = samples()
    screened = [assessment(r, exposure) for r in read("assay_results.csv")]
    emit("comparisons.csv", screened, check)
    emit("substance_checks.csv", data, check)
    rows = [
        dict(pool=pool, **r)
        for pool, allowed in (("exact", ("exact",)), ("with salts", ("exact", "salt")))
        for r in consensus(data, allowed)
    ]
    emit("medicines.csv", rows, check)
    method, paired = compare_predictions(rows, plan["pools"])
    emit("methods.csv", method, check)
    emit("paired.csv.gz", paired, check)
    proposed, pairs = checks(data, doses)
    emit("plans.csv", proposed, check)
    emit("growth.csv", pairs, check)
    print(e.STUDY, len(rows), len(proposed), len(pairs), len(method), len(paired))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

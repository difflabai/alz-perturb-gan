"""Project original cell measurements onto the registered structural matches."""

import argparse
import hashlib
from collections import defaultdict
from math import isclose
from pathlib import Path

from register import AD, HERE, STUDY, e

PCL_SHA = "5af0b1a07ccc12df5507c071bb1b0b1ee1c8106402d749ba28ff14336136afad"


def truth(x):
    if x == "":
        return None
    if x not in ("True", "False"):
        raise ValueError(x)
    return x == "True"


def f(x):
    return e.number(x) if x != "" else None


def call(x):
    return "unknown" if x is None else "pass" if x else "fail"


def pcl(file, check):
    from openpyxl import load_workbook

    if hashlib.sha256(file.read_bytes()).hexdigest() != PCL_SHA:
        raise ValueError("workbook")
    book = load_workbook(file, read_only=True, data_only=True)
    data = defaultdict(dict)
    try:
        rows = book["PCL"].iter_rows(values_only=True)
        if tuple(next(rows)) != (
            "Library",
            "Name",
            "Donor",
            "Concentration (µM)",
            "Mean Z Score",
        ):
            raise ValueError("source")
        for n, (_, name, dose_id, dose, z) in enumerate(rows, 2):
            donor = {1: "donor1", "2a": "donor2a"}[dose_id]
            if donor in data[name] or dose != 5:
                raise ValueError(name)
            data[name][donor] = e.number(z)
            data[name][donor + "_row"] = n
    finally:
        book.close()
    if len(data) != 1277 or any(len(v) != 4 for v in data.values()):
        raise ValueError("missing growth record")
    rows = [{"entry": name, **x} for name, x in sorted(data.items())]
    e.save(HERE / "donors.csv", rows, check)


def lung(r):
    z = e.index(e.rows(HERE / "donors.csv"), ("entry",))
    rep = e.index(e.rows("growth/observed.csv"), ("entry",))
    for name, v in rep.items():
        for t in ("donor1", "donor2a"):
            if not isclose(
                e.number(v[t]), e.number(z[name][t]), rel_tol=1e-8, abs_tol=1e-9
            ):
                raise ValueError("repurchase")
    reg = e.index(e.rows("airway/registry.csv"), ("entry",))
    enzo = {(a["name"], e.number(a["um"])): a for a in e.rows("airway/complete.csv")}
    if len(enzo) != 230:
        raise ValueError("library size")
    for a in r:
        name = a["row"]
        b = a["panel"] == "Prestwick"
        if b:
            s = z[name]
            x, y = map(e.number, [s["donor1"], s["donor2a"]])
            ok = min(x, y) > 1.96
            warning = min(x, y) < -1.96
            med = (x + y) / 2
        else:
            s = reg[name]
            if s["inchikey"] != a["inchikey"]:
                raise ValueError("ENZO")
            v = enzo[s["name"], e.number(a["dose_uM"])]
            x = med = e.number(v["z"])
            y = None
            ok = x > 1.96
            warning = x < -1.96
            if (ok, warning) != (truth(v["hit"]), truth(v["suppressed"])):
                raise ValueError(v)
        info = rep.get(name, {}) if b else {}
        yield (
            a,
            {
                "outcome": call(ok),
                "warning": e.flag(warning),
                "donor1": x,
                "donor2a": y,
                "growth_mean": med,
                "above_on_mean": e.flag(med > 1.96),
                "repurchase": e.flag(
                    truth(info.get("repurchase_increased_growth", ""))
                ),
                "sphere_area": e.flag(
                    truth(info.get("increased_bronchosphere_area", ""))
                ),
                "colonies": e.flag(truth(info.get("increased_colony_formation", ""))),
            },
        )


def formation(alp, initial, end):
    low = any(v is not None and v < 0.8 for v in (initial, end))
    if low or alp is not None and alp < 1:
        return False
    return True if None not in (alp, initial, end) else None


def bone(r):
    raw = e.index(e.rows("morphology/responses.csv"), ("number",))
    training = e.index(e.rows("morphology/training.csv"), ("number",))
    old = e.index(e.rows("cell_state/observed.csv"))
    grouped = defaultdict(list)
    for a in r:
        grouped[(a["panel"], a["key"])].append(a)
    for (which, k), group in grouped.items():
        a = group[0].copy()
        ep = which == "Epigenetic"
        src = raw if ep else training
        t = src[a["row"]]
        if any(src[u["row"]]["name"] != u["source_name"] for u in group):
            raise ValueError("bone ID")
        a["row"] = "|".join(q["row"] for q in group)
        a["source_name"] = " | ".join(q["source_name"] for q in group)
        a["source_parent"] = group[0]["source_parent"]
        if ep:
            if len(group) != 1:
                raise ValueError("epigenetic duplicate")
            lo, hi, center = [
                {c: f(t[c + suffix]) for c in ("alp", "mts0", "mts14")}
                for suffix in ("_low_both", "_high_both", "")
            ]
            oc = old[a["inchikey"]]
            if (
                oc["number"] != a["row"]
                or f(oc["seen_alp"]) != center["alp"]
                or any(f(oc[v]) != center[v] for v in ("mts0", "mts14"))
            ):
                raise ValueError(k)
            if any(
                center[w] is not None and not lo[w] <= center[w] <= hi[w]
                for w in center
            ):
                raise ValueError("bound")
            x, y = center["mts0"], center["mts14"]
            val = formation(center["alp"], x, y)
            warning = None if x is None or y is None else min(x, y) < 0.8
            yield (
                a,
                dict(
                    outcome=call(val),
                    warning=e.flag(warning),
                    **center,
                    possible_low=call(formation(lo["alp"], lo["mts0"], lo["mts14"])),
                    possible_high=call(formation(hi["alp"], hi["mts0"], hi["mts14"])),
                    marker_low=lo["alp"],
                    marker_high=hi["alp"],
                    mts0_low=lo["mts0"],
                    mts0_high=hi["mts0"],
                    mts14_low=lo["mts14"],
                    mts14_high=hi["mts14"],
                    marker_only_warning=e.flag(
                        None if center["alp"] is None else center["alp"] <= 0.7
                    ),
                    obscured=None,
                ),
            )
        else:
            alp = min(e.number(src[u["row"]]["alp"]) for u in group)
            hidden = any(truth(src[u["row"]]["obscured"]) for u in group)
            yield (
                a,
                {
                    "outcome": "unknown",
                    "warning": e.flag(alp <= 0.7),
                    "alp": alp,
                    "mts0": None,
                    "mts14": None,
                    "possible_low": "",
                    "possible_high": "",
                    "marker_low": None,
                    "marker_high": None,
                    "mts0_low": None,
                    "mts0_high": None,
                    "mts14_low": None,
                    "mts14_high": None,
                    "marker_only_warning": e.flag(alp <= 0.7),
                    "obscured": e.flag(hidden),
                },
            )


def neural(r):
    tau = e.rows(AD / "results/held_out_predictions.csv")
    amy = e.rows(AD / "amyloid_model/held_out.csv")
    key = e.index(e.rows("feedback/within/membership.csv"), ("id",))
    identity = e.index(key.values(), ("inchi",))
    glia = e.index(e.rows("glia/confirmation.csv"), ("code",))
    individual = defaultdict(list)
    for v in e.rows(AD / "amyloid/sample_results.csv"):
        if v["parent"]:
            individual[v["parent"]].append(v)
    for a in r:
        p = a["panel"]
        results = {}
        if p == "Glia":
            a = a.copy()
            a["row"] = identity[a["inchikey"]]["id"]
            t = glia[a["row"]]
            if key[t["code"]]["inchi"] != a["inchikey"]:
                raise ValueError("glia id")
            n, h = int(t["available"]), int(t["n_pass"])
            if not 0 <= h <= n <= 3 or truth(t["confirmed"]) != (h >= 2):
                raise ValueError("glia count")
            yes = True if h >= 2 else False if h + 3 - n < 2 else None
            warning = truth(t["neurons"]) and not yes if yes is not None else None
            results = {
                "available": n,
                "confirmed_runs": h,
                "neuron_count_pass": e.flag(truth(t["neurons"])),
                "loss_prevented": f(t["median_rescue"]),
                "earlier_tau": key[t["code"]]["tau"],
            }
        elif p == "Tau":
            t = tau[int(a["row"]) - 2]
            if t["name"] != a["source_name"] or t["parent"] != a["source_parent"]:
                raise ValueError("tau id")
            score, atp = map(e.number, (t["worst_tau"], t["worst_viability"]))
            warning = atp < -1
            yes = score < -2 and not warning
            if truth(t["hit"]) != yes:
                raise ValueError("tau definition")
            results = {
                "tau_z_worst": score,
                "atp_z_worst": atp,
                "original_rows": t["source_rows"],
            }
        else:
            t = amy[int(a["row"]) - 2]
            if (
                t["assay_names"] != a["source_name"]
                or t["parent"] != a["source_parent"]
            ):
                raise ValueError("amyloid id")
            ab, ratio, survival = [
                e.number(t[k]) for k in ("ab42", "ratio", "survival")
            ]
            yes = ab <= 0.8 and ratio <= 1 and survival >= 0.9
            warning = survival < 0.9
            if yes != truth(t["joint"]):
                raise ValueError("amyloid definition")
            indiv = individual[t["parent"]]
            later = [x for x in indiv if x["retest_source_row"]]
            if len(indiv) != int(t["n_source_rows"]) or any(
                x["screen_name"] not in t["assay_names"].split(" | ") for x in indiv
            ):
                raise ValueError(("amyloid rows", a["name"]))
            if not all(
                isclose(fn(e.number(x[col]) for x in indiv), val)
                for col, val, fn in (
                    ("ab42", ab, max),
                    ("ratio", ratio, max),
                    ("survival", survival, min),
                )
            ):
                raise ValueError("primary")
            if any(
                truth(x["retest_pass"])
                != (
                    e.number(x["retest_ab42"]) <= 0.9
                    and e.number(x["retest_ratio"]) <= 1
                )
                for x in later
            ):
                raise ValueError("secondary")
            retest = (
                all(truth(x["retest_pass"]) for x in later)
                if len(later) == len(indiv)
                else None
            )
            results = {
                "amyloid": ab,
                "ratio": ratio,
                "retained": survival,
                "original_rows": len(indiv),
                "retests": len(later),
                "retest_1uM": e.flag(retest),
            }
        fields = [
            "tau_z_worst",
            "atp_z_worst",
            "original_rows",
            "amyloid",
            "ratio",
            "retained",
            "retests",
            "retest_1uM",
            "available",
            "confirmed_runs",
            "neuron_count_pass",
            "loss_prevented",
            "earlier_tau",
        ]
        yield (
            a,
            dict(
                outcome=call(yes),
                warning=e.flag(warning),
                **{k: results.get(k) for k in fields},
            ),
        )


def run(check):
    matches = [r for r in e.rows(HERE / "mapping.csv") if r["status"] == "matched"]
    records = []
    used = set()
    for a, x in {"copd": lung, "osteo": bone, "alz": neural}[STUDY](matches):
        ident = a["key"], a["panel"], a["dose_uM"]
        if ident in used:
            raise ValueError("duplicates")
        used.add(ident)
        records.append(
            {
                v: a[v]
                for v in (
                    "key",
                    "name",
                    "inchikey",
                    "group",
                    "role",
                    "panel",
                    "row",
                    "source_name",
                    "dose_uM",
                )
            }
            | x
        )
    e.save(HERE / "cells.csv", records, check)
    print(
        STUDY,
        len(records),
        len({r["key"] for r in records}),
        sum(r["outcome"] == "pass" for r in records),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pcl", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.pcl:
        if STUDY != "copd":
            raise ValueError("Prestwick only")
        pcl(args.pcl, not args.write)
    run(not args.write)

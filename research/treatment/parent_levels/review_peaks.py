"""Accept documented parent studies only. Reuse the old decisions, wells and thresholds."""

import argparse
import math
from collections import Counter

from common import before, evaluate, lab, load, old, save, states
from screen import convert, screening


def validate(chemistry):
    compounds = lab.index(load("binding.csv"))
    rows = load("literature.csv")
    lab.index(rows, "source_id")
    subjects = lab.grouped(rows)
    if compounds.keys() != subjects.keys():
        raise ValueError("study coverage")
    for k, r in compounds.items():
        if chemistry:
            from catalogue import identify

            key, m = identify(r["canonicalSmiles"])
            if key != r["inchikey"] or not old.close(m, r["mw"]):
                raise ValueError("recheck molecule")
        if r["action"] not in {"new", "context"} or not r["note"]:
            raise ValueError("review missing")
        for a in subjects[k]:
            if a["action"] != r["action"] or not a["context"]:
                raise ValueError("review missing")
            old.exposure.convert(a, r)
            if (
                r["action"] == "new"
                and r["basis"] == "estimate"
                and (
                    float(r["free_low"]) <= 0
                    or not r["binding_source"].startswith("https://")
                    or not r["second_binding_source"].startswith("https://")
                )
            ):
                raise ValueError("unverified binding")
    return compounds, subjects


def normalized(r, d):
    # Preserve pg/mL in the extraction. The older replay accepts ng/mL.
    if r["units"] != "pg/mL":
        return r
    out = dict(r, peak=str(lab.positive(r["peak"]) / 1000), units="ng/mL")
    if not old.close(old.exposure.convert(r, d)[0], evaluate.converted(out, d)[0]):
        raise ValueError("pg conversion")
    return out


def usable(d, forms):
    return any(
        a["expected"] == d["inchikey"] == a["parent"] and a["decision"] == "consistent"
        for a in forms
    )


def run(check, chemistry):
    compounds, groups = validate(chemistry)
    roster = old.enrolled()
    prior = before()
    gaps = lab.index(old.read("gaps.csv"))
    levels = lab.load()[2]
    profiles = old.exposure.resolve.profiles()
    leads = lab.index(load("leads.csv"), "key", "id")
    products = lab.grouped(lab.read("extended/products.csv"))
    forms = lab.grouped(lab.read("available_peaks/material.csv"))
    results = []
    changes = []
    detail = []
    bounds = []
    singles = []
    for k, r in prior.items():
        if k not in compounds:
            continue
        d = compounds[k]
        use = d["action"] == "new"
        lead = leads[k, d["anchor"]]
        if (
            r["name"] != d["name"]
            or roster[k]["inchikey"] != d["inchikey"]
            or r["gap"] != "blood"
            or r["reference"] != "none"
            or r["result"] != "Too little data"
            or d["inchikey"] != lead["analyte_key"]
            or screening(lead) != "read source"
            or not old.close(lead["mass"], d["mw"])
        ):
            raise ValueError("match " + k)
        if use and not usable(d, forms[k]):
            raise ValueError("material " + k)
        ident = {"name": r["name"], "key": k}
        by = {mode: levels[mode, k] for mode in ("profile", "wells")}
        if set(by["profile"]) != {z["dose"] for z in profiles[k]}:
            raise ValueError("lost concentrations")
        arms = [normalized(a, d) for a in groups[k]]
        totals = []
        for a in arms:
            entry = evaluate.coverage(
                a, d, evaluate.product(a, products[k]), by["profile"]
            )
            totals.append(entry["total_uM"])
            bounds.append(entry)
        if use and not any(
            math.isclose(convert(lead), n, rel_tol=1e-8) for n in totals
        ):
            raise ValueError("study and table disagree " + k)
        bundle = evaluate.checks(arms, d, by, ident)
        summary = bundle[1]
        for mode, data in by.items():
            for field, scale in [
                ("half_lower", 0.5 * summary["lower_uM"]),
                ("total", summary["total_max_uM"]),
            ]:
                row = next(states(data, scale, scale))
                for v in ("direct", "particle"):
                    summary[f"{mode}_{field}_{v}"] = row[v]
        results.append(summary)
        detail.extend(bundle[2])
        if not use:
            continue
        change = evaluate.update(k, bundle, by, profiles[k], ident)
        changes.append(change)
        if change["result"] == "Too little data":
            if change["peak_min"] > 0:
                raise ValueError("check available growth before registering a new pair")
            gaps[k] = evaluate.new_gaps(k, gaps[k], change, by, None)
            if gaps[k]["gap"] == "single":
                singles.append(
                    {**ident, **old.nominal(by["profile"], change["peak_min"])}
                )
        elif change["result"] == "Fell short":
            del gaps[k]
        else:
            raise ValueError("unexpected action")
    save("bounds.csv", bounds, check)
    save("results.csv", results, check)
    save("windows.csv.gz", detail, check)
    save("updates.csv", changes, check)
    save("gaps.csv", list(gaps.values()), check)
    save("partial.csv", singles, check, ["name", "key", *old.nominal({}, 0)])
    print(
        "Reviewed",
        len(results),
        "changes",
        len(changes),
        Counter(x["priority"] for x in changes),
        "still missing",
        len(gaps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chemistry", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(not a.write, a.chemistry)

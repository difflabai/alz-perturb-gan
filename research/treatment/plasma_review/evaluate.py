"""Screen only observed ranges. Store decisions separately from sensitivity checks."""

import argparse
from collections import Counter

from cohort import (
    close,
    cost,
    enrolled,
    exposure,
    lab,
    menu,
    nominal,
    read,
    save,
    scope,
    span,
    states,
    windows,
)

UPDATE = {"new", "binding"}
ACTIONS = UPDATE | {"mixture", "outlier", "preliminary", "samples"}
NAMES = {
    windows.FAIL: "RNA miss",
    windows.WARN: "growth warning",
    windows.GAP: "growth missing",
    windows.CLEAR: "both clear",
    "one level": "one level",
    "no level": "no level",
}


def converted(r, d):
    # Preserve the original display units including the two different mass conventions.
    obs = dict(r)
    obs["units"] = {"ug/L": "ng/mL", "mg/L": "ug/mL"}.get(r["units"], r["units"])
    total, ref = exposure.convert(obs, d)
    n = lab.positive(r["peak"])
    f = lab.positive(d["mw"])
    independent = {
        "ng/mL": n / f,
        "ug/mL": n * 1000 / f,
        "ug/L": n / f,
        "mg/L": n * 1000 / f,
        "uM": n,
    }
    if not close(total, independent[r["units"]]):
        raise ValueError("Units")
    return total, ref


def validate(chemistry=False):
    compounds = lab.index(read("binding.csv"))
    sources = read("literature.csv")
    lab.index(sources, "source_id")
    if {v["key"] for v in sources} != compounds.keys():
        raise ValueError("Coverage")
    grid = lab.index(read("scope.csv"))
    db = lab.index(read("database.csv"))
    search = lab.index(read("search.csv"))
    activities = lab.index(read("activities.csv"), "activity_id")
    counts = Counter(r["key"] for r in activities.values())
    if (
        search.keys() != grid.keys()
        or any(int(r["selected"]) != counts[k] for k, r in search.items())
        or sum(int(r["adme"]) for r in search.values()) != 7820
    ):
        raise ValueError("Search records")
    for k, d in compounds.items():
        if d["action"] not in ACTIONS or not d["note"]:
            raise ValueError("Needs review")
        source = db[k] if d["action"] == "outlier" else grid[k]
        if any(source[f] != d[f] for f in ("name", "inchikey")):
            raise ValueError("Identity " + k)
        if chemistry:
            from rdkit import Chem
            from rdkit.Chem import Descriptors

            mol = Chem.MolFromSmiles(d["canonicalSmiles"])
            if Chem.MolToInchiKey(mol) != d["inchikey"] or not close(
                Descriptors.MolWt(mol), d["mw"]
            ):
                raise ValueError("Chemistry " + k)
        for field in ("binding_source", "second_binding_source"):
            if d[field] and not d[field].startswith("https://"):
                raise ValueError("Missing citation")
        if d["action"] == "outlier":
            entry = db[k]
            for field in ("bound_1", "bound_2"):
                if entry[field]:
                    check_fraction(d, 1 - lab.numeric(entry[field]) / 100)
    for r in activities.values():
        if r["review"] != "check against study or binding":
            continue
        d = compounds[r["key"]]
        if r["standard_type"] == "Cmax":
            (hit,) = [
                t
                for t in sources
                if t["key"] == r["key"] and t["action"] == "supplement"
            ]
            if r["standard_units"] != "nM" or not close(
                float(r["standard_value"]) * 0.001, converted(hit, d)[0]
            ):
                raise ValueError("Cmax mismatch")
        else:
            value = lab.numeric(r["standard_value"])
            check_fraction(d, 1 - value / 100 if r["standard_type"] == "PPB" else value)
    for r in sources:
        d = compounds[r["key"]]
        converted(r, d)
        if not r["context"] or r["action"] not in {d["action"], "supplement"}:
            raise ValueError("Action")
    return compounds, sources


def check_fraction(d, x):
    if not float(d["free_low"]) - 1e-12 <= x <= float(d["free_high"]) + 1e-12:
        raise ValueError("Binding " + d["name"])


def product(row, items):
    matches = [
        p
        for p in items
        if row["route"] in p["route"].split("|")
        and p["country"] in {"US", "CA"}
        and (
            p["ingredient"] == row["name"].upper()
            or p["ingredient"].startswith(row["name"].upper() + " ")
        )
    ]
    if not matches:
        raise ValueError("Route or ingredient " + row["name"])
    return min(
        matches, key=lambda p: (len(p["ingredient"]), p["country"], p["example_id"])
    )


def first_pair(levels):
    return min((h.dose for h, l in windows.points(levels)), default=None)


def table(rows):
    return {view: span(rows, view) for view in windows.VIEWS}


def coverage(row, d, p, levels):
    total, ref = converted(row, d)
    first = min(levels)
    pair = first_pair(levels)
    return {
        "name": row["name"],
        "key": row["key"],
        "source_id": row["source_id"],
        "action": row["action"],
        "basis": d["basis"],
        "route": row["route"],
        "ingredient": p["ingredient"],
        "country": p["country"],
        "product_example": p["example_id"],
        "total_uM": total,
        "free_lower_uM": ref[2],
        "free_upper_uM": ref[3],
        "first_level_uM": first,
        "first_pair_uM": pair or "",
        "fraction_needed_for_one": first / total,
        "fraction_needed_for_pair": pair / total if pair else "",
        "pair_above_total": int(pair > total) if pair else "",
        "url": row["url"],
    }


def checks(obs_list, d, samples, ident):
    all_totals = [converted(r, d) for r in obs_list]
    totals, refs = zip(
        *[
            v
            for r, v in zip(obs_list, all_totals, strict=True)
            if r["action"] != "supplement"
        ],
        strict=True,
    )
    lo = min(r[2] for r in refs)
    hi = max(r[3] for r in refs)
    # No new trials are inferred by joining disjoint exposures. Intervals are a robustness check.
    spans = [
        ("continuous", "", lo, hi),
        ("half to double", "", lo / 2, 2 * hi),
        ("half to total", "", lo / 2, max(totals)),
    ]
    for row, (total, (_, label, left, right, _)) in zip(
        obs_list, all_totals, strict=True
    ):
        spans.append(
            (
                "supplement" if row["action"] == "supplement" else "study",
                label,
                left,
                right,
            )
        )
        spans.append(("total only", label, total, total))
    details = []
    by = {}
    for assay, all_levels in samples.items():
        for mode, levels in (
            ("all", all_levels),
            ("two plates", {v: x for v, x in all_levels.items() if x.plates >= 2}),
        ):
            for kind, code, start, end in spans:
                key = assay, mode, kind, code
                stream = list(states(levels, start, end))
                if key in by:
                    raise ValueError("Duplicate scenario")
                by[key] = stream
                details.extend(
                    {
                        **ident,
                        "action": d["action"],
                        "assay": assay,
                        "repeats": mode,
                        "scenario": kind,
                        "source_id": code,
                        **x,
                    }
                    for x in stream
                )
    summary = {
        **ident,
        "action": d["action"],
        "used": int(d["action"] in UPDATE),
        "basis": d["basis"],
        "records": len(refs),
        "lower_uM": lo,
        "upper_uM": hi,
        "total_min_uM": min(totals),
        "total_max_uM": max(totals),
    }
    for assay in samples:
        label = "" if assay == "profile" else "wells_"
        for mode, kind, prefix in [
            ("all", "continuous", ""),
            ("two plates", "continuous", "two_plates_"),
            ("all", "half to double", "stress_"),
            ("all", "half to total", "to_total_"),
        ]:
            cases = by[assay, mode, kind, ""]
            for view in ("direct", "particle"):
                summary[label + prefix + view] = span(cases, view)
    return refs, summary, details


def update(k, rows, levels, profile, ident):
    d = levels["profile"]
    ref_set, summary, _details = rows
    up, _ = exposure.check(profile, ident, ref_set, {v: x.plates for v, x in d.items()})
    for field, view in [
        ("possible_results", "direct"),
        ("pg_possible_results", "particle"),
        ("stress_results", "stress_direct"),
        ("stress_pg", "stress_particle"),
        ("repeat_result", "two_plates_direct"),
    ]:
        if set(up[field].split(" | ")) != {
            NAMES[v] for v in summary[view].split(" | ")
        }:
            raise ValueError(
                "Independent result mismatch " + ident["name"] + " " + field
            )
    if up["result"] == exposure.resolve.MISS and (
        summary["basis"] != "estimate"
        or not summary["lower_uM"]
        or summary["direct"] != windows.FAIL
    ):
        raise ValueError("A ceiling cannot supply a pass or miss")
    if up["priority"] == "assessed" and summary["wells_direct"] != windows.FAIL:
        raise ValueError("Investigate individual samples")
    return up


def new_gaps(k, r, up, levels, growth):
    out = dict(r)
    lo, hi = up["peak_min"], up["peak_max"]
    gap = (
        "lower"
        if up["lowest"] > hi
        else "single"
        if up["levels_in_range"] == 1
        else "uncertain"
    )
    out.update(gap=gap, free_min=lo, free_max=hi, source=up["source"])
    if out["growth_plan"] or r["need_pair"]:
        raise ValueError("Check earlier plan")
    if not lo:
        out["question"] = "no positive lower estimate"
        return out
    refs = [{"free_min_uM": lo, "free_max_uM": hi}]
    main, individual = (
        cost.minimum(levels[mode], refs) for mode in ("profile", "wells")
    )
    out.update(
        question=cost.explain(main),
        need_pair=main["some"],
        need_gene_match=main["joint"],
        with_checks=main["robust"],
        higher_miss=main["high_failed"],
        match_variable=main["joint_variable"],
        without_cap=main["joint_no_cap"],
        any_pair_wells=individual["some"],
        match_wells=individual["joint"],
        with_checks_wells=individual["robust"],
    )
    options = list(menu.menu(growth[k], list(levels.values()), lo, hi, []))
    if menu.best(options):
        raise ValueError("New growth pair requires review")
    return out


def run(check=True, chemistry=False):
    bound, sources = validate(chemistry)
    cohort, refs, data = lab.load()
    active = scope(cohort, read("scope.csv"))
    prior = lab.index(lab.read("missing_levels/gaps.csv"))
    en = enrolled()
    profiles = exposure.resolve.profiles()
    growth = menu.panels.load()[1]
    products = lab.grouped(lab.read("extended/products.csv"))
    forms = lab.grouped(lab.read("available_peaks/material.csv"))
    available = lab.grouped(sources)
    calls = []
    detail = []
    limits = []
    updates = []
    subset = []
    for k, old in cohort.items():
        if k not in bound:
            continue
        d = bound[k]
        ident = {c: old[c] for c in ("name", "key")}
        use = d["action"] in UPDATE
        if (
            d["name"] != old["name"]
            or en[k]["inchikey"] != d["inchikey"]
            or old["gap"] == "material"
        ):
            raise ValueError("Compound not verified " + k)
        if use and (
            k not in active
            or old["result"] != "Too little data"
            or old["reference"] not in ("none", "total upper bound")
        ):
            raise ValueError("Attempt to replace an existing estimate")
        if use and not any(
            r["decision"] == "consistent"
            and r["expected"] == d["inchikey"] == r["parent"]
            for r in forms[k]
        ):
            raise ValueError("No matching samples " + k)
        levels = {mode: data[mode, k] for mode in ("profile", "wells")}
        if {r["dose"] for r in profiles[k]} != set(levels["profile"]):
            raise ValueError("Missing profile")
        group = available[k]
        for r in group:
            entry = coverage(r, d, product(r, products[k]), levels["profile"])
            if d["action"] == "binding" and (
                len(group) != len(refs[k])
                or not any(close(t["total_max_uM"], entry["total_uM"]) for t in refs[k])
            ):
                raise ValueError("Not the same arms")
            limits.append(entry)
        bundle = checks(group, d, levels, ident)
        summary = bundle[1]
        summary.update(previous=old["result"], previous_range=old["reference"])
        calls.append(summary)
        detail.extend(bundle[2])
        if not use:
            continue
        up = update(k, bundle, levels, profiles[k], ident)
        updates.append(up)
        if up["result"] == exposure.resolve.UNKNOWN:
            prior[k] = new_gaps(k, prior[k], up, levels, growth)
            if prior[k]["gap"] == "single":
                x = nominal(levels["profile"], up["peak_min"])
                subset.append({**ident, **x})
        else:
            del prior[k]
    save("bounds.csv", limits, check)
    save("results.csv", calls, check)
    save("windows.csv.gz", detail, check)
    save("updates.csv", updates, check)
    save("gaps.csv", list(prior.values()), check)
    save("partial.csv", subset, check, ["name", "key", *nominal({}, 0)])
    print(
        "New limits",
        len(updates),
        Counter(r["result"] for r in updates),
        "Remaining",
        len(prior),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--chemistry", action="store_true")
    a = p.parse_args()
    run(not a.write, a.chemistry)
